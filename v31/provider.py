"""Module 3: Provider with config-hash + sample_idx cache, RL bypass, and error isolation."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from v31 import PROJECT_ROOT
from v31.types import LLMRequest, LLMResponse

DEFAULT_CACHE_DIR = PROJECT_ROOT / "edit_pilot" / "v3_clean" / "provider_cache"
DEFAULT_ERROR_LOG = PROJECT_ROOT / "edit_pilot" / "v3_clean" / "provider_errors.jsonl"


def load_deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DEEPSEEK_API_KEY not found in environment or .env")


def compute_cache_key(req: LLMRequest) -> str:
    """B4-compliant cache key: includes full config + sample_idx to prevent diversity collapse."""
    payload = {
        "model": req.model,
        "thinking": bool(req.thinking),
        "max_tokens": int(req.max_tokens),
        "temperature": round(float(req.temperature), 6),
        "top_p": round(float(req.top_p), 6),
        "risk_suffix_enabled": bool(req.risk_suffix_enabled),
        "sample_idx": int(req.sample_idx),
        "system_prompt": req.system_prompt,
        "user_prompt": req.user_prompt,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ProviderError(RuntimeError):
    """Raised when an LLM backend fails after retries; NEVER cached as model output."""

    def __init__(self, message: str, status_code: int | None = None, retry_tokens: int = 0):
        super().__init__(message)
        self.status_code = status_code
        self.retry_tokens = retry_tokens


class Provider:
    """Unified LLM gateway enforcing R-01, R-02, and R-04 (layer 4 cache isolation)."""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        error_log_path: Path = DEFAULT_ERROR_LOG,
        backend_fn: Callable[[LLMRequest], LLMResponse] | None = None,
        max_retries: int = 4,
        base_backoff_s: float = 1.5,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.error_log_path = Path(error_log_path)
        self.error_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.backend_fn = backend_fn or self._call_deepseek_http
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _log_error(self, req: LLMRequest, key: str, attempt: int, err: Exception) -> None:
        rec = {
            "ts": time.time(),
            "cache_key": key,
            "model": req.model,
            "thinking": req.thinking,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "sample_idx": req.sample_idx,
            "attempt": attempt,
            "error_type": type(err).__name__,
            "error": str(err)[:500],
        }
        with self.error_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def generate(self, req: LLMRequest) -> LLMResponse:
        key = compute_cache_key(req)
        cpath = self._cache_path(key)

        # B4: bypass_cache=True skips BOTH cache read and cache write (mandatory for RL on-policy)
        if not req.bypass_cache and cpath.exists():
            data = json.loads(cpath.read_text(encoding="utf-8"))
            return LLMResponse(
                text=data["text"],
                reasoning_text=data.get("reasoning_text", ""),
                finish_reason=data["finish_reason"],
                input_tokens=int(data.get("input_tokens", 0)),
                input_truncated=bool(data.get("input_truncated", False)),
                completion_tokens=int(data.get("completion_tokens", 0)),
                reasoning_tokens=int(data.get("reasoning_tokens", 0)),
                total_tokens=int(data.get("total_tokens", 0)),
                retry_tokens=int(data.get("retry_tokens", 0)),
                attempt_count=int(data.get("attempt_count", 1)),
                latency_s=float(data.get("latency_s", 0.0)),
                cache_hit=True,
                cache_key=key,
                model=data.get("model", req.model),
                thinking=bool(data.get("thinking", req.thinking)),
            )

        retry_tokens = 0
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                resp = self.backend_fn(req)
                resp.latency_s = time.time() - t0
                resp.attempt_count = attempt
                resp.retry_tokens += retry_tokens
                resp.total_tokens = (
                    resp.input_tokens + resp.completion_tokens + resp.retry_tokens
                )
                resp.cache_hit = False
                resp.cache_key = key
                resp.model = req.model
                resp.thinking = req.thinking

                if not req.bypass_cache:
                    # R-04 Layer 4: Cache stores ONLY raw request config + raw output + token metadata;
                    # NEVER stores any public or hidden evaluation grade.
                    cache_obj = {
                        "cache_key": key,
                        "model": req.model,
                        "thinking": req.thinking,
                        "max_tokens": req.max_tokens,
                        "temperature": req.temperature,
                        "top_p": req.top_p,
                        "sample_idx": req.sample_idx,
                        "risk_suffix_enabled": req.risk_suffix_enabled,
                        "text": resp.text,
                        "reasoning_text": resp.reasoning_text,
                        "finish_reason": resp.finish_reason,
                        "input_tokens": resp.input_tokens,
                        "input_truncated": resp.input_truncated,
                        "completion_tokens": resp.completion_tokens,
                        "reasoning_tokens": resp.reasoning_tokens,
                        "total_tokens": resp.total_tokens,
                        "retry_tokens": resp.retry_tokens,
                        "attempt_count": resp.attempt_count,
                        "latency_s": resp.latency_s,
                    }
                    cpath.write_text(json.dumps(cache_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                return resp
            except ProviderError as e:
                last_err = e
                retry_tokens += e.retry_tokens
                self._log_error(req, key, attempt, e)
                # HTTP 402 Payment Required -> fail fast without burning retries or caching
                if e.status_code == 402:
                    raise
            except Exception as e:
                last_err = e
                self._log_error(req, key, attempt, e)

            if attempt < self.max_retries:
                time.sleep(self.base_backoff_s * (2 ** (attempt - 1)))

        raise ProviderError(
            f"Provider failed after {self.max_retries} attempts: {last_err}",
            retry_tokens=retry_tokens,
        )

    def _call_deepseek_http(self, req: LLMRequest) -> LLMResponse:
        api_key = load_deepseek_api_key()
        api_model = "deepseek-reasoner" if req.thinking else "deepseek-chat"
        body: dict[str, Any] = {
            "model": api_model,
            "messages": [
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.user_prompt},
            ],
            "max_tokens": int(req.max_tokens),
            "temperature": float(req.temperature),
            "top_p": float(req.top_p),
        }
        http_req = urllib.request.Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_req, timeout=180) as r:
                raw = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            raise ProviderError(f"HTTP {e.code}: {detail}", status_code=e.code) from e
        except Exception as e:
            raise ProviderError(f"Network/API error: {e}") from e

        choice = raw["choices"][0]
        msg = choice["message"]
        usage = raw.get("usage", {})
        comp_details = usage.get("completion_tokens_details", {}) or {}
        return LLMResponse(
            text=msg.get("content") or "",
            reasoning_text=msg.get("reasoning_content") or "",
            finish_reason=str(choice.get("finish_reason") or "unknown"),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            input_truncated=False,
            completion_tokens=int(usage.get("completion_tokens", 0)),
            reasoning_tokens=int(comp_details.get("reasoning_tokens", 0)),
            total_tokens=int(usage.get("total_tokens", 0)),
        )
