"""
DriveGuard — Normalised alert severity score (G8).

`risk_score` (telemetry, local SQLite alerts, Neon `riskScore`) is NOT a computed risk
probability. DriveGuard's decisions are rule-based (DecisionEngine); there is no
probabilistic risk model. The field carries the alert severity level mapped to [0, 1]:

    NORMAL 0.00 · ATTENTION 0.33 · WARNING 0.67 · CRITICAL 1.00

The field name is kept for API / database compatibility. Mirrored in
`frontend/lib/ai/severity.ts`.
"""

from __future__ import annotations

SEVERITY_SCORE_NORMAL: float = 0.0
SEVERITY_SCORE_ATTENTION: float = 0.33
SEVERITY_SCORE_WARNING: float = 0.67
SEVERITY_SCORE_CRITICAL: float = 1.0

_BY_NAME = {
    "NORMAL": SEVERITY_SCORE_NORMAL,
    "ATTENTION": SEVERITY_SCORE_ATTENTION,
    "WARNING": SEVERITY_SCORE_WARNING,
    "DROWSINESS_WARNING": SEVERITY_SCORE_WARNING,
    "CRITICAL": SEVERITY_SCORE_CRITICAL,
    "CRITICAL_WARNING": SEVERITY_SCORE_CRITICAL,
}


def severity_score_for_state(state: object) -> float:
    """Normalised severity score for an alert / drowsiness state (enum or name)."""
    name = str(getattr(state, "value", state) or "").upper()
    return _BY_NAME.get(name, SEVERITY_SCORE_NORMAL)
