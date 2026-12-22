"""Strict typed data contracts and 4-layer leakage guard types for V3.1."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

EnvName = Literal["code", "math", "qa", "editbench"]
SplitName = Literal["train", "val", "test"]
DashboardMode = Literal["numeric", "compact", "extended", "full"]
CostRegime = Literal["accuracy_first", "balanced", "frugal"]

FORBIDDEN_PUBLIC_KEYS = frozenset({
    "hidden_tests",
    "hidden_score",
    "hidden_grade",
    "hidden_passed",
    "gold",
    "gold_answer",
    "answer",
    "answer_aliases",
    "aliases",
    "is_supporting",
    "question_decomposition",
    "answer_paragraph_idx",
    "oracle_score",
    "oracle_action",
    "oracle_grade",
})


class LeakageViolationError(RuntimeError):
    """Raised immediately if any hidden/oracle field enters a public state or observation."""


def assert_no_forbidden_keys(obj: Any, path: str = "$") -> None:
    """Recursively assert that no forbidden hidden/oracle keys appear in a public structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            if (
                ks in FORBIDDEN_PUBLIC_KEYS
                or ks.startswith("hidden_")
                or ks.startswith("oracle_")
            ):
                raise LeakageViolationError(f"Forbidden key '{k}' detected at {path}.{k}")
            assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            assert_no_forbidden_keys(item, f"{path}[{i}]")


@dataclass(slots=True, frozen=True)
class CostPreference:
    regime: CostRegime = "accuracy_first"
    lambda_cost: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        return {"regime": self.regime, "lambda_cost": self.lambda_cost}


@dataclass(slots=True, frozen=True)
class RuntimeFlags:
    enable_parallel_ops: bool = True
    enable_quarantine: bool = True
    enable_risk_signal: bool = True
    enable_consensus_signals: bool = True
    dashboard_mode: DashboardMode = "compact"

    def to_dict(self) -> dict[str, Any]:
        return {
            "enable_parallel_ops": self.enable_parallel_ops,
            "enable_quarantine": self.enable_quarantine,
            "enable_risk_signal": self.enable_risk_signal,
            "enable_consensus_signals": self.enable_consensus_signals,
            "dashboard_mode": self.dashboard_mode,
        }


@dataclass(slots=True)
class TaskRecord:
    """Full task record (held only by Dataset, Collector, Trainer reward end, Analyzer)."""
    id: str
    env: EnvName
    split: SplitName
    source: str
    prompt_text: str
    public_tests: list[dict[str, Any]] = field(default_factory=list)
    hidden_tests: list[dict[str, Any]] = field(default_factory=list)
    starter_code: str = ""
    func_name: str = ""
    testtype: str = ""
    difficulty: Any = None
    domain: str = ""
    answer: str = ""
    answer_aliases: list[str] = field(default_factory=list)
    paragraphs: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class PublicTaskView:
    """Sanitized public-only task view passed into Runtime. Physically has NO hidden fields."""
    id: str
    env: EnvName
    split: SplitName
    source: str
    prompt_text: str
    public_tests: tuple[dict[str, Any], ...] = ()
    starter_code: str = ""
    func_name: str = ""
    testtype: str = ""
    paragraphs: tuple[dict[str, Any], ...] = ()


@dataclass(slots=True)
class LLMRequest:
    model: str
    system_prompt: str
    user_prompt: str
    thinking: bool = False
    max_tokens: int = 2048
    temperature: float = 0.2
    top_p: float = 1.0
    sample_idx: int = 0
    bypass_cache: bool = False
    risk_suffix_enabled: bool = True
    max_input_tokens: int | None = None
    hard_assert_input_len: bool = False


@dataclass(slots=True)
class LLMResponse:
    text: str
    reasoning_text: str = ""
    finish_reason: str = "stop"
    input_tokens: int = 0
    input_truncated: bool = False
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    retry_tokens: int = 0
    attempt_count: int = 1
    latency_s: float = 0.0
    cache_hit: bool = False
    cache_key: str = ""
    model: str = ""
    thinking: bool = False


@dataclass(slots=True)
class PublicObservation:
    ok: bool
    pub_pass_rate: float = 0.0
    pub_passed: int = 0
    pub_total: int = 0
    ast_valid: bool = True
    parse_status: str = "ok"
    extracted_key: str = ""
    error_summary: str = ""
    risk_text: str = ""
    probe_verified: bool = False


@dataclass(slots=True)
class HiddenGrade:
    passed: bool
    partial_score: float
    status: str  # "pass" / "equiv_ok" / "wrong_answer" / "parse_fail" / "tle" / "re" / "syntax_error"
    detail: dict[str, Any] = field(default_factory=dict)
    evaluator_version: str = ""


@dataclass(slots=True)
class Candidate:
    cid: str
    raw_text: str
    extracted_key: str
    source_op: str
    parent_refs: list[str]
    pub_obs: PublicObservation
    finish_reason: str
    tokens: int
    thinking: bool = False


@dataclass(slots=True)
class Artifact:
    aid: str
    title: str
    content: str
    source_op: str
    parent_refs: list[str]
    tokens: int


@dataclass(slots=True)
class Evidence:
    eid: str
    type: str
    source_refs: list[str]
    scope: str
    observation: str
    verification_status: str
    spec_status: str
    tokens: int


@dataclass(slots=True)
class ControllerDecision:
    op: str  # Fork | Decompose | CrossVerify | Merge | Escalate | Commit
    args: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    valid: bool = True
    error: str = ""


@dataclass(slots=True, frozen=True)
class PublicStepEvent:
    """Read-only event emitted by Runtime callbacks; cannot mutate EpisodeState."""
    task_id: str
    step_idx: int
    op: str
    valid: bool
    num_candidates: int
    num_artifacts: int
    num_evidences: int
    done: bool
    committed_cid: str | None


@dataclass(slots=True)
class EpisodeState:
    """Public-only mutable state of a Runtime episode. Physically has NO hidden fields."""
    task: PublicTaskView
    flags: RuntimeFlags
    cost_pref: CostPreference
    step_idx: int = 0
    max_steps: int = 6
    done: bool = False
    committed_cid: str | None = None
    candidates: list[Candidate] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    evidences: list[Evidence] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    stagnation_steps: int = 0
    invalid_count: int = 0
    init_tokens: int = 0
    add_tokens: int = 0
    controller_tokens: int = 0
    retry_tokens: int = 0
    last_best_pub: float = 0.0
    delta_pub_latest: float = 0.0
