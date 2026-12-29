"""
DriveGuard — Calibration fit check.

Early in each monitoring run, compares how open the driver's eyes usually are today with the saved
calibration, so a profile that no longer fits can be reported.

Advisory only: it never changes a threshold, an alert or the operational state. It cannot tell a
tired driver from a badly fitting profile, so the message asks the driver to recalibrate when alert.

Mirrored by ``frontend/lib/ai/calibration-fit.ts`` and covered by the golden parity harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

# Usable driving time to measure: enough for several blinks and glances to average out.
FIT_USABLE_TIME_MS = 20_000.0
# Stop waiting after this long, so "could not check" is reported instead of an old measurement.
FIT_TIMEOUT_MS = 60_000.0
# A frame counts for at most this long, the credit cap used elsewhere for slow cameras.
FIT_MAX_FRAME_CREDIT_MS = 250.0
# Below the yawn hold level (0.45): a widely open mouth already narrows the eyes.
FIT_MAX_MAR = 0.35
# Open eyes less than 15 % above the original closure line (before CLOSURE_LINE_SCALE). On 35 replayed
# YawDD clips (11 people) this marked 3 badly fitting clips; normal driving stayed at 1.26 or higher.
FIT_TOO_CLOSE_RATIO = 1.15
# Open eyes over 30 % above the calibrated level: a real closure may stay above the limit.
# Reasoned, not measured: the highest ratio in the same clips was about 1.18.
FIT_TOO_FAR_RATIO = 1.30


class CalibrationFitStatus(str, Enum):
    """Outcome of the check for the current monitoring run."""

    CHECKING = "CHECKING"
    OK = "OK"
    MISMATCH = "MISMATCH"
    UNVERIFIED = "UNVERIFIED"


class CalibrationFitReason(str, Enum):
    """Why the calibration does not fit."""

    TOO_CLOSE = "TOO_CLOSE"
    TOO_FAR = "TOO_FAR"


@dataclass(frozen=True)
class CalibrationFitResult:
    """Status of the check; ``open_ear`` is set once there is a measurement."""

    status: CalibrationFitStatus
    reason: Optional[CalibrationFitReason] = None
    open_ear: Optional[float] = None


_CHECKING = CalibrationFitResult(CalibrationFitStatus.CHECKING)


def upper_quartile(samples: List[float]) -> float:
    """75th percentile by rank: the typical open-eye level, little affected by blinks."""
    ordered = sorted(samples)
    return ordered[(3 * (len(ordered) - 1)) // 4]


def classify_fit(
    open_ear: float, closure_limit: float, calibrated_open_ear: float
) -> Tuple[CalibrationFitStatus, Optional[CalibrationFitReason]]:
    """Compare today's open-eye level with the calibrated CENTER closure limit and open level."""
    if open_ear < closure_limit * FIT_TOO_CLOSE_RATIO:
        return CalibrationFitStatus.MISMATCH, CalibrationFitReason.TOO_CLOSE
    if open_ear > calibrated_open_ear * FIT_TOO_FAR_RATIO:
        return CalibrationFitStatus.MISMATCH, CalibrationFitReason.TOO_FAR
    return CalibrationFitStatus.OK, None


class CalibrationFitChecker:
    """Collects usable frames at the start of a monitoring run and reports one result for it."""

    def __init__(self) -> None:
        self._reference: Optional[Tuple[float, float]] = None
        self.reset()

    def reset(self) -> None:
        """Start a new check (monitoring started or resumed, calibration running, mount changed)."""
        self._samples: List[float] = []
        self._usable_ms = 0.0
        self._start_ms: Optional[float] = None
        self._last_ms: Optional[float] = None
        self._was_usable = False
        self._result = _CHECKING

    def update(
        self,
        timestamp_ms: float,
        ear: float,
        is_usable: bool,
        reference: Optional[Tuple[float, float]],
    ) -> Optional[CalibrationFitResult]:
        """
        Add one frame. ``ear`` is the uncompensated weighted EAR, as used during calibration.

        ``reference`` is the profile's CENTER (original closure line, open-eye EAR), or None while there is
        no usable profile or a calibration is running. A changed reference restarts the check.
        Returns None when there is nothing to check.
        """
        if reference != self._reference:
            self._reference = reference
            self.reset()
        if reference is None:
            return None
        if self._result.status is not CalibrationFitStatus.CHECKING:
            return self._result

        if self._start_ms is None:
            self._start_ms = timestamp_ms
        if is_usable:
            self._samples.append(ear)
            # Only the time between two usable frames was really observed.
            if self._was_usable and self._last_ms is not None:
                gap_ms = timestamp_ms - self._last_ms
                self._usable_ms += min(max(gap_ms, 0.0), FIT_MAX_FRAME_CREDIT_MS)
        self._was_usable = is_usable
        self._last_ms = timestamp_ms

        if self._usable_ms >= FIT_USABLE_TIME_MS:
            open_ear = upper_quartile(self._samples)
            status, reason = classify_fit(open_ear, *reference)
            self._result = CalibrationFitResult(status, reason, open_ear)
            self._samples = []
        elif timestamp_ms - self._start_ms >= FIT_TIMEOUT_MS:
            self._result = CalibrationFitResult(CalibrationFitStatus.UNVERIFIED)
            self._samples = []
        return self._result
