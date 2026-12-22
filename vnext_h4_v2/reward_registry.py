"""P3: Explicit Versioned Reward Registry (Fail-Closed).
Eliminates any ambiguity between:
  - `pure_pass_v1`              : r = float(passed)
  - `legacy_r0`                 : v31/rl_math.py unconditional cost R0
  - `legacy_r5_success_gated`   : v31/rl_math.py success-conditioned R5
  - `h4_unconditional_cost_v1`  : the simplified formula previously mislabeled as R5 in vnext_h4 v1
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from v31.rl_math import compute_terminal_reward


@dataclass(frozen=True)
class RewardSpec:
    reward_id: str
    version: str
    math_formula: str
    parameters: dict[str, Any]
    applicable_envs: tuple[str, ...]
    implementation_ref: str
    fn: Callable[..., float]

    @property
    def spec_sha256(self) -> str:
        payload = {
            "reward_id": self.reward_id,
            "version": self.version,
            "math_formula": self.math_formula,
            "parameters": self.parameters,
            "applicable_envs": list(self.applicable_envs),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "reward_id": self.reward_id,
            "version": self.version,
            "spec_sha256": self.spec_sha256,
            "math_formula": self.math_formula,
            "parameters": self.parameters,
            "applicable_envs": list(self.applicable_envs),
            "implementation_ref": self.implementation_ref,
        }


def _pure_pass_v1(*, final_passed: bool, **_: Any) -> float:
    return 1.0 if bool(final_passed) else 0.0


def _legacy_r0(
    *,
    final_passed: bool,
    final_partial: float = 0.0,
    c0_passed: bool = False,
    steps_taken: int = 1,
    add_tokens: int = 0,
    b_norm: float = 10000.0,
    lambda_cost: float = 0.01,
    invalid_count: int = 0,
    **_: Any,
) -> float:
    return float(
        compute_terminal_reward(
            final_passed=bool(final_passed),
            final_partial=float(final_partial),
            c0_passed=bool(c0_passed),
            steps_taken=int(steps_taken),
            add_tokens=int(add_tokens),
            b_norm=float(b_norm),
            lambda_cost=float(lambda_cost),
            invalid_count=int(invalid_count),
            success_conditioned_cost=False,
        )
    )


def _legacy_r5_success_gated(
    *,
    final_passed: bool,
    final_partial: float = 0.0,
    c0_passed: bool = False,
    steps_taken: int = 1,
    add_tokens: int = 0,
    b_norm: float = 10000.0,
    lambda_cost: float = 0.01,
    invalid_count: int = 0,
    **_: Any,
) -> float:
    return float(
        compute_terminal_reward(
            final_passed=bool(final_passed),
            final_partial=float(final_partial),
            c0_passed=bool(c0_passed),
            steps_taken=int(steps_taken),
            add_tokens=int(add_tokens),
            b_norm=float(b_norm),
            lambda_cost=float(lambda_cost),
            invalid_count=int(invalid_count),
            success_conditioned_cost=True,
        )
    )


def _h4_unconditional_cost_v1(*, final_passed: bool, add_tokens: int = 0, **_: Any) -> float:
    """Explicitly renamed from the mislabeled 'r5' in vnext_h4 v1. NEVER call this R5."""
    return (1.0 if bool(final_passed) else 0.0) - 0.01 * (float(add_tokens) / 10000.0)


REWARD_REGISTRY: dict[str, RewardSpec] = {
    "pure_pass_v1": RewardSpec(
        reward_id="pure_pass_v1",
        version="1.0.0",
        math_formula="r = s  (where s in {0, 1})",
        parameters={},
        applicable_envs=("code", "math", "qa", "logic", "planning"),
        implementation_ref="vnext_h4_v2/reward_registry.py::_pure_pass_v1",
        fn=_pure_pass_v1,
    ),
    "legacy_r0": RewardSpec(
        reward_id="legacy_r0",
        version="3.1.2",
        math_formula="r = s + 0.4*p + 0.2*I_rescue - (0.01*T + lambda*C_add/B_norm) - 0.5*N_invalid",
        parameters={"w_s": 1.0, "w_p": 0.4, "w_rescue": 0.2, "w_step": 0.01, "w_invalid": 0.5, "success_conditioned_cost": False},
        applicable_envs=("code", "math", "qa", "logic", "planning"),
        implementation_ref="v31/rl_math.py::compute_terminal_reward(success_conditioned_cost=False)",
        fn=_legacy_r0,
    ),
    "legacy_r5_success_gated": RewardSpec(
        reward_id="legacy_r5_success_gated",
        version="3.1.2",
        math_formula="r = s + 0.4*p + 0.2*I_rescue - s*(0.01*T + lambda*C_add/B_norm) - 0.5*N_invalid",
        parameters={"w_s": 1.0, "w_p": 0.4, "w_rescue": 0.2, "w_step": 0.01, "w_invalid": 0.5, "success_conditioned_cost": True},
        applicable_envs=("code", "math", "qa", "logic", "planning"),
        implementation_ref="v31/rl_math.py::compute_terminal_reward(success_conditioned_cost=True)",
        fn=_legacy_r5_success_gated,
    ),
    "h4_unconditional_cost_v1": RewardSpec(
        reward_id="h4_unconditional_cost_v1",
        version="1.0.0-deprecated-mislabeled-as-r5",
        math_formula="r = s - 0.01 * (C_add / 10000)",
        parameters={"cost_coef": 0.01, "b_norm": 10000.0, "success_conditioned_cost": False},
        applicable_envs=("code", "math", "qa", "logic"),
        implementation_ref="vnext_h4_v2/reward_registry.py::_h4_unconditional_cost_v1",
        fn=_h4_unconditional_cost_v1,
    ),
}


def compute_registered_reward(reward_id: str, **kwargs: Any) -> float:
    """Fail-closed reward lookup: unknown or ambiguous reward names (like bare 'r5') raise KeyError."""
    if reward_id not in REWARD_REGISTRY:
        raise KeyError(
            f"Unregistered or ambiguous reward_id='{reward_id}'. "
            f"Must be one of {sorted(REWARD_REGISTRY.keys())}."
        )
    return float(REWARD_REGISTRY[reward_id].fn(**kwargs))
