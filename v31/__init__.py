"""CodeX on CodeX — V3.1 Clean-Slate Modular Package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = PROJECT_ROOT / "protocol_v3.1.2_mve.json"
PROTOCOL_SHA_PATH = PROJECT_ROOT / "protocol_v3.1.2_mve.sha256"
CALIBRATION_PATH = PROJECT_ROOT / "calibration_v3.1.json"


def load_protocol(verify_sha256: bool = True) -> tuple[dict[str, Any], str]:
    """Load frozen protocol_v3.1.json and verify its SHA256 checksum."""
    raw = PROTOCOL_PATH.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if verify_sha256 and PROTOCOL_SHA_PATH.exists():
        expected = PROTOCOL_SHA_PATH.read_text(encoding="utf-8").strip().split()[0]
        if actual_sha != expected:
            raise RuntimeError(
                f"Protocol SHA256 mismatch: expected {expected}, got {actual_sha}"
            )
    return json.loads(raw.decode("utf-8")), actual_sha
