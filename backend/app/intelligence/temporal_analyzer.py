"""
DriveGuard — Multi-Window Temporal Event Analyzer (Phase 6).

Aggregates instantaneous physiological observations across short (10s), intermediate (30s),
and long (60s) rolling windows to detect patterns of driver fatigue, attentional drift,
and acute drowsiness episodes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from typing import Deque, Optional, Tuple

from backend.app.features.blink_detector import BlinkClassification, BlinkEvent, BlinkState
from backend.app.features.feature_extractor import DriverFeatures
from backend.app.features.head_pose import PoseZone
from backend.app.features.mar import YawnEvent


# Frame-rate check: median of the last 5 frame intervals, once at least 3 are known.
FRAME_RATE_WINDOW_FRAMES = 5
MIN_FRAME_RATE_SAMPLES = 3


@dataclass(frozen=True)
class TemporalMetrics:
    """
    Consolidated temporal indicators across all observation windows.
    """
    timestamp_ms: float
    active_closure_duration_ms: float
    active_off_road_dwell_ms: float
    is_mirror_check_context: bool
    is_dashboard_check_context: bool
    is_nodding_microsleep: bool
    
    # 60-Second & 30-Second Rolling Blink Kinematics
    blink_count_60s: int
    blink_count_30s: int
    mean_blink_duration_ms_60s: float
    prolonged_blink_count_60s: int
    # Logged for analysis only: not used by DecisionEngine rules (needs validation data).
    severe_blink_count_60s: int
    mean_rcr_60s: float

    # Rolling Yawn Kinematics
    yawn_count_60s: int
    yawn_count_30s: int
    active_yawn_duration_ms: float

    # Cumulative PERCLOS & Sensor Continuity
    perclos_pct: float
    perclos_coverage_pct: float
    perclos_is_reliable: bool
    has_face: bool
    face_lost_duration_ms: float
    is_eye_closed: Optional[bool] = None
    completed_blink: Optional[BlinkEvent] = None
    downward_dwell_ms: float = 0.0
    # Face-loss context (Fix 2): why tracking was lost, evaluated at loss onset.
    face_lost_while_closed: bool = False
    face_lost_after_head_drop: bool = False
    # Fix 13: head currently oriented to a mirror zone (independent of dwell length).
    is_in_mirror_zone: bool = False
    # Diagnostic (Fix 1): True when an in-flight closure was carried across a
    # sampling gap / unverified interval instead of being reset.
    closure_bridged: bool = False
    # PROLONGED-classified blinks only (500-800 ms), excluding MICROSLEEP_CANDIDATE closures,
    # which already drive the EXTENDED/SUSTAINED closure rules and must not be counted twice.
    prolonged_only_count_60s: int = 0
    # Blink count / mean duration over blinks shorter than the microsleep class. A single
    # 3-4 s closure otherwise drags the 60 s mean above 500 ms for up to a minute after the
    # driver is awake again (recorded: WARNING held ~27 s after a 3.7 s closure, PERCLOS 1 %).
    # None = not computed (older callers) -> DecisionEngine falls back to the all-blink mean.
    blink_count_excl_microsleep_60s: Optional[int] = None
    mean_blink_duration_excl_microsleep_ms_60s: Optional[float] = None
    # Camera currently delivers frames slower than max_sampling_gap_ms (below ~4 FPS). Timers keep
    # working, but short blinks fall between frames, so blink statistics are incomplete.
    is_low_frame_rate: bool = False
    frame_interval_ms: float = 0.0

    @property
    def is_eye_verified_open(self) -> bool:
        """True only when eye tracking is valid and confirmed open."""
        return self.is_eye_closed is False

    @property
    def is_eye_verified_closed(self) -> bool:
        """True only when eye tracking is valid and confirmed closed."""
        return self.is_eye_closed is True

    @property
    def effective_perclos_pct(self) -> Optional[float]:
        """Gated PERCLOS percentage: returns perclos_pct if perclos_is_reliable, else None."""
        return self.perclos_pct if self.perclos_is_reliable else None


class TemporalAnalyzer:
    """
    Maintains rolling time-ordered histories of physiological events.
    """

    def __init__(
        self,
        window_60s_ms: float = 60_000.0,
        window_30s_ms: float = 30_000.0,
        nodding_pitch_drop_deg: float = -15.0,
        nodding_min_closure_ms: float = 800.0,
        max_sampling_gap_ms: float = 250.0,
        max_closure_bridge_ms: float = 2000.0,
        face_loss_min_closure_ms: float = 300.0,
        head_drop_pitch_deg: float = -12.0,
        head_drop_lookback_ms: float = 1000.0,
        max_hysteresis_hold_ms: float = 300.0,
        max_observation_gap_ms: float = 1500.0,
    ) -> None:
        self.window_60s_ms = window_60s_ms
        self.window_30s_ms = window_30s_ms
        self.nodding_pitch_drop_deg = nodding_pitch_drop_deg
        self.nodding_min_closure_ms = nodding_min_closure_ms
        self.max_sampling_gap_ms = max_sampling_gap_ms
        # Fix 1: an eye closure verified closed on both sides of a sampling gap or an
        # unverified interval no longer than this is treated as ONE continuous closure.
        # Safety rationale: a dropped frame must not reset a microsleep timer.
        self.max_closure_bridge_ms = max_closure_bridge_ms
        # Fix 2: minimum verified closure before face loss for the loss to be treated
        # as "lost while eyes closed" (longer than a normal blink to avoid flagging a
        # blink right before a shoulder check).
        self.face_loss_min_closure_ms = face_loss_min_closure_ms
        self.head_drop_pitch_deg = head_drop_pitch_deg
        self.head_drop_lookback_ms = head_drop_lookback_ms
        # Hysteresis-band cap: after EAR rises above the closure line c but stays below the
        # reopen line r, the blink detector still reports "closed". That band exists to stop
        # chatter during a real blink (a few frames). Held longer than this, the eye is
        # narrowed but open (recorded: EAR 0.15 with c=0.146 / r=0.171 for 1.5 s gave a false
        # SUSTAINED_EYE_CLOSURE CRITICAL), so the closure timer ends.
        self.max_hysteresis_hold_ms = max_hysteresis_hold_ms
        # Head-pose dwell and nod timers: a gap up to this long is a slow camera. If the driver is in
        # the same posture before and after it, the time between counts, so warnings are not late.
        # A longer gap is a camera freeze: the timers restart. Never below max_sampling_gap_ms.
        self.max_observation_gap_ms = max(max_observation_gap_ms, max_sampling_gap_ms)
        self._recent_frame_intervals_ms: Deque[float] = deque(maxlen=FRAME_RATE_WINDOW_FRAMES)
        self._last_below_closure_ts_ms: Optional[float] = None
        self._band_released = False

        # Rolling Event Buffers
        self._blinks: Deque[BlinkEvent] = deque()
        self._yawns: Deque[YawnEvent] = deque()
        self._pitch_history: Deque[Tuple[float, float]] = deque()  # (ts_ms, rel_pitch_deg)

        # Active Temporal States
        self._prev_ts_ms: Optional[float] = None
        self._closure_start_ts_ms: Optional[float] = None
        self._off_road_start_ts_ms: Optional[float] = None
        self._downward_start_ts_ms: Optional[float] = None
        self._face_lost_start_ts_ms: Optional[float] = None
        self._last_processed_blink_end_ts: Optional[float] = None
        self._last_processed_yawn_end_ts: Optional[float] = None
        self._current_closure_duration_ms: float = 0.0
        self._current_off_road_duration_ms: float = 0.0
        self._current_downward_dwell_ms: float = 0.0
        self._last_metrics: Optional[TemporalMetrics] = None

        # Fix 1 / Fix 2 state
        self._last_closed_ts_ms: Optional[float] = None
        self._face_lost_while_closed: bool = False
        self._face_lost_after_head_drop: bool = False
        # Recent valid head pitch, NOT cleared on pose-invalid frames (solvePnP often
        # fails a frame or two before the face disappears during a slump).
        self._recent_pose: Deque[Tuple[float, float]] = deque()

    def _recent_head_drop(self, ts_ms: float) -> bool:
        """True if valid head pose within the lookback window shows a downward slump."""
        lookback_ms = self.head_drop_lookback_ms
        if self._is_low_frame_rate():
            # Slow camera: look back further, otherwise 3 samples never fit in the window.
            lookback_ms *= 2.0
        recent = [p for t, p in self._recent_pose if (ts_ms - t) <= lookback_ms]
        # Require several consistent samples so one noisy solvePnP frame cannot trigger it.
        if len(recent) < 3:
            return False
        last = float(np.median(recent[-3:]))
        if last <= self.head_drop_pitch_deg:
            return True
        return (max(recent) - last) >= 10.0 and last <= (self.head_drop_pitch_deg / 2.0)

    def _is_low_frame_rate(self) -> bool:
        """True when the typical recent frame interval exceeds max_sampling_gap_ms."""
        return self._frame_interval_ms() > self.max_sampling_gap_ms

    def _frame_interval_ms(self) -> float:
        """Median of the recent frame intervals (0.0 until enough frames), so one hiccup is ignored."""
        if len(self._recent_frame_intervals_ms) < MIN_FRAME_RATE_SAMPLES:
            return 0.0
        ordered = sorted(self._recent_frame_intervals_ms)
        return float(ordered[len(ordered) // 2])

    def _hold_closure(self, ts_ms: float) -> float:
        """
        Hold an in-flight closure through an unverified interval (eyes not measurable,
        face present). The closure is NOT reset, but its duration is FROZEN at the last
        verified-closed observation: unverified time never escalates on its own. If the
        next verified observation is still closed (within the bridge window) the closure
        continues from its original start, so the gap time is then counted.
        Returns the frozen duration, or 0.0 (and drops the closure) once the bridge expires.
        """
        if (
            self._closure_start_ts_ms is not None
            and self._last_closed_ts_ms is not None
            and (ts_ms - self._last_closed_ts_ms) <= self.max_closure_bridge_ms
        ):
            return self._last_closed_ts_ms - self._closure_start_ts_ms
        self._closure_start_ts_ms = None
        self._last_closed_ts_ms = None
        return 0.0

    @property
    def current_closure_duration_ms(self) -> float:
        """Active continuous eye-closure duration in milliseconds."""
        return self._current_closure_duration_ms

    @property
    def current_off_road_duration_ms(self) -> float:
        """Active off-road gaze dwell in milliseconds."""
        return self._current_off_road_duration_ms

    @property
    def current_downward_dwell_ms(self) -> float:
        """Active downward head posture dwell in milliseconds."""
        return self._current_downward_dwell_ms

    @property
    def pitch_history(self) -> Tuple[Tuple[float, float], ...]:
        """Snapshot of rolling pitch history tuples (ts_ms, rel_pitch_deg)."""
        return tuple(self._pitch_history)

    def _make_default_metrics(self) -> TemporalMetrics:
        """Construct safe neutral metrics for uninitialized or invalid frame updates."""
        return TemporalMetrics(
            timestamp_ms=0.0,
            active_closure_duration_ms=0.0,
            active_off_road_dwell_ms=0.0,
            is_mirror_check_context=False,
            is_dashboard_check_context=False,
            is_nodding_microsleep=False,
            blink_count_60s=0,
            blink_count_30s=0,
            mean_blink_duration_ms_60s=0.0,
            prolonged_blink_count_60s=0,
            severe_blink_count_60s=0,
            mean_rcr_60s=1.0,
            yawn_count_60s=0,
            yawn_count_30s=0,
            active_yawn_duration_ms=0.0,
            perclos_pct=0.0,
            perclos_coverage_pct=0.0,
            perclos_is_reliable=False,
            has_face=False,
            face_lost_duration_ms=0.0,
            downward_dwell_ms=0.0,
        )

    def update(
        self,
        features: DriverFeatures,
        is_reliable: bool = True,
        is_ocular_viable: Optional[bool] = None,
    ) -> TemporalMetrics:
        """
        Ingest current frame's DriverFeatures and return consolidated TemporalMetrics.

        Args:
            features: Per-frame DriverFeatures snapshot.
            is_reliable: Legacy global reliability flag (used as fallback if is_ocular_viable is None).
            is_ocular_viable: Explicit ocular-channel viability from SignalConfidenceEvaluator.
                              Decouples eye-closure tracking from unrelated head-pose or mild-blur penalties.
        """
        ts_ms = features.timestamp_ms

        # ------------------------------------------------------------------
        # 0. Timestamp Validation & Integrity Guard
        # ------------------------------------------------------------------
        if not math.isfinite(ts_ms) or ts_ms < 0.0:
            # Reject non-finite or negative timestamps without mutating state
            return self._last_metrics or self._make_default_metrics()

        if self._prev_ts_ms is not None:
            dt_ms = ts_ms - self._prev_ts_ms
            if dt_ms <= 0.0:
                # Reject duplicate or backwards timestamps without mutating state
                return self._last_metrics or self._make_default_metrics()
        else:
            dt_ms = 0.0

        # Decouple actual camera sampling gap from ocular tracking gap
        is_camera_sampling_gap = (self._prev_ts_ms is not None) and (dt_ms > self.max_sampling_gap_ms)
        blink_gap_signal = getattr(features.blink, "sampling_gap_detected", False) or (
            getattr(features.blink, "state", None) == BlinkState.UNCERTAIN_GAP
        )
        is_ocular_gap = is_camera_sampling_gap or blink_gap_signal
        # Slow frames keep the head-pose timers; only a freeze restarts them.
        is_camera_freeze = (self._prev_ts_ms is not None) and (dt_ms > self.max_observation_gap_ms)
        if self._prev_ts_ms is not None:
            self._recent_frame_intervals_ms.append(dt_ms)

        # ------------------------------------------------------------------
        # 1. Face Loss Tracking
        # ------------------------------------------------------------------
        was_face_lost = self._face_lost_start_ts_ms is not None
        if not features.has_face:
            if self._face_lost_start_ts_ms is None:
                self._face_lost_start_ts_ms = ts_ms
                # Fix 2: classify WHY tracking was lost, using state from just before loss.
                closure_in_flight = (
                    self._closure_start_ts_ms is not None
                    and self._last_closed_ts_ms is not None
                    and (ts_ms - self._last_closed_ts_ms) <= self.max_closure_bridge_ms
                    and (self._last_closed_ts_ms - self._closure_start_ts_ms) >= self.face_loss_min_closure_ms
                )
                self._face_lost_while_closed = bool(closure_in_flight)
                self._face_lost_after_head_drop = self._recent_head_drop(ts_ms)
                if not closure_in_flight:
                    self._closure_start_ts_ms = None
                    self._last_closed_ts_ms = None
            face_lost_ms = ts_ms - self._face_lost_start_ts_ms
            self._off_road_start_ts_ms = None
            self._pitch_history.clear()
        else:
            self._face_lost_start_ts_ms = None
            face_lost_ms = 0.0
            if was_face_lost:
                # Face is back. If eyes were closed when it was lost, anchor the bridge
                # window at the return moment so a still-closed eye continues the SAME
                # closure (no restart from 0); an open eye resets it below.
                if self._face_lost_while_closed and self._closure_start_ts_ms is not None:
                    self._last_closed_ts_ms = ts_ms
                self._face_lost_while_closed = False
                self._face_lost_after_head_drop = False

        # ------------------------------------------------------------------
        # 2. Continuous Eye Closure Tracking
        # ------------------------------------------------------------------
        ocular_channel_viable = is_reliable if is_ocular_viable is None else bool(is_ocular_viable)
        closure_bridged = False
        if not features.has_face:
            is_eye_closed_val: Optional[bool] = None
            if self._face_lost_while_closed and self._closure_start_ts_ms is not None:
                # Eyes were closed when the face disappeared (classic microsleep slump):
                # assume still closed and keep counting until the face is seen again.
                active_closure_ms = ts_ms - self._closure_start_ts_ms
                closure_bridged = True
            else:
                active_closure_ms = 0.0
        elif not ocular_channel_viable:
            is_eye_closed_val = None
            active_closure_ms = self._hold_closure(ts_ms)
            closure_bridged = active_closure_ms > 0.0
        else:
            ear_valid = features.has_face and features.ear.is_valid
            blink_valid = (
                features.has_face
                and not features.blink.sampling_gap_detected
                and features.blink.state != BlinkState.UNCERTAIN_GAP
            )

            ear_closed = ear_valid and features.ear.is_closed
            blink_closed = blink_valid and features.blink.is_eye_closed
            if ear_closed:
                self._last_below_closure_ts_ms = ts_ms
                self._band_released = False
            elif not blink_closed:
                self._band_released = False
            elif ear_valid and (
                self._band_released
                or self._last_below_closure_ts_ms is None
                or (ts_ms - self._last_below_closure_ts_ms) > self.max_hysteresis_hold_ms
            ):
                # Eye above the closure line for too long while the detector still holds
                # "closed": narrowed but open. Count as open for the closure timer.
                self._band_released = True
                blink_closed = False

            if ear_closed or blink_closed:
                is_eye_closed_val = True
            elif ear_valid and blink_valid:
                is_eye_closed_val = False
            elif ear_valid and not features.ear.is_closed and not blink_valid:
                is_eye_closed_val = False
            else:
                # Never fabricate verified-open eyes when EAR landmarks are invalid
                is_eye_closed_val = None

            if is_eye_closed_val is True:
                # Fix 1: verified closed. Continue the in-flight closure if the previous
                # verified-closed observation is within the bridge window — even across a
                # camera sampling gap or an ocular-uncertain (UNCERTAIN_GAP) frame. Only a
                # VERIFIED OPEN observation (or a gap longer than the bridge) ends a closure.
                if (
                    self._closure_start_ts_ms is None
                    or self._last_closed_ts_ms is None
                    or (ts_ms - self._last_closed_ts_ms) > self.max_closure_bridge_ms
                ):
                    self._closure_start_ts_ms = ts_ms
                elif is_ocular_gap:
                    closure_bridged = True
                self._last_closed_ts_ms = ts_ms
                raw_closure_duration = ts_ms - self._closure_start_ts_ms
                # Blend with kinematic detector's sub-frame interpolated closure duration,
                # but never across a band release (the detector's closure began earlier).
                kin_ms = features.blink.current_closure_duration_ms
                if kin_ms > raw_closure_duration + self.max_hysteresis_hold_ms:
                    kin_ms = raw_closure_duration
                active_closure_ms = max(raw_closure_duration, kin_ms)
            elif is_eye_closed_val is False:
                self._closure_start_ts_ms = None
                self._last_closed_ts_ms = None
                active_closure_ms = 0.0
            else:
                # Unverified eye state: hold an in-flight closure for the bridge window.
                active_closure_ms = self._hold_closure(ts_ms)
                closure_bridged = active_closure_ms > 0.0

        # ------------------------------------------------------------------
        # 3. Off-Road Gaze Dwell & Cockpit Context
        # ------------------------------------------------------------------
        zone = features.head_pose.zone
        is_off_road = (
            features.has_face
            and features.head_pose.is_valid
            and zone not in (PoseZone.CENTER, PoseZone.UNKNOWN)
        )

        if is_camera_freeze:
            # Camera freeze: unobserved camera time must never be counted as off-road gaze.
            # Ocular tracking gaps do NOT reset valid head-pose off-road dwell.
            if is_off_road:
                self._off_road_start_ts_ms = ts_ms
            else:
                self._off_road_start_ts_ms = None
            active_off_road_ms = 0.0
        else:
            if is_off_road:
                if self._off_road_start_ts_ms is None:
                    self._off_road_start_ts_ms = ts_ms
                active_off_road_ms = ts_ms - self._off_road_start_ts_ms
            else:
                self._off_road_start_ts_ms = None
                active_off_road_ms = 0.0

        # Euro NCAP / SAE J941 Mirror Glance Context
        is_mirror_check = (
            zone in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR)
            and active_off_road_ms <= 3000.0
        )
        is_dashboard_check = (
            zone == PoseZone.DASHBOARD
            and active_off_road_ms <= 2000.0
        )

        # ------------------------------------------------------------------
        # 3b. Downward Head Posture Dwell Tracking
        # ------------------------------------------------------------------
        # Tracks continuous downward posture (DASHBOARD zone, rel_pitch <= -12°, |rel_yaw| < 14°).
        # Camera freezes reset/re-anchor downward dwell; ocular tracking gaps do NOT.
        is_downward_posture = (
            features.has_face
            and features.head_pose.is_valid
            and features.head_pose.zone == PoseZone.DASHBOARD
            and features.head_pose.rel_pitch_deg <= -12.0
            and abs(features.head_pose.rel_yaw_deg) < 14.0
        )

        if is_camera_freeze:
            # Camera freeze: unobserved camera time must never be credited.
            # Ocular tracking gaps (e.g. UNCERTAIN_GAP) do NOT reset valid head-pose downward dwell.
            if is_downward_posture:
                self._downward_start_ts_ms = ts_ms
            else:
                self._downward_start_ts_ms = None
            downward_dwell_ms = 0.0
        else:
            if is_downward_posture:
                if self._downward_start_ts_ms is None:
                    self._downward_start_ts_ms = ts_ms
                downward_dwell_ms = ts_ms - self._downward_start_ts_ms
            else:
                self._downward_start_ts_ms = None
                downward_dwell_ms = 0.0

        self._current_downward_dwell_ms = downward_dwell_ms

        # ------------------------------------------------------------------
        # 4. Nodding Microsleep Detection
        # ------------------------------------------------------------------
        # Pitch history is cleared on camera freezes, face loss,
        # or invalid/UNKNOWN head pose. Ocular tracking gaps (e.g. unmeasurable EAR)
        # or overall confidence degradation do NOT clear valid head-pose pitch history.
        is_pose_invalid = not features.has_face or not features.head_pose.is_valid or features.head_pose.zone == PoseZone.UNKNOWN
        if is_camera_freeze or is_pose_invalid:
            self._pitch_history.clear()

        # Fix 2: retain recent valid pitch (independent of _pitch_history clearing) so a
        # head drop that precedes face loss can still be recognised at loss onset.
        if features.has_face and features.head_pose.is_valid and features.head_pose.zone != PoseZone.UNKNOWN:
            self._recent_pose.append((ts_ms, features.head_pose.rel_pitch_deg))
        while self._recent_pose and (ts_ms - self._recent_pose[0][0]) > self.head_drop_lookback_ms * 2.0:
            self._recent_pose.popleft()

        is_nodding_microsleep = False
        if features.has_face and features.head_pose.is_valid and features.head_pose.zone != PoseZone.UNKNOWN:
            rel_pitch = features.head_pose.rel_pitch_deg
            self._pitch_history.append((ts_ms, rel_pitch))
            # Expire pitch older than 2.5s
            while self._pitch_history and (ts_ms - self._pitch_history[0][0]) > 2500.0:
                self._pitch_history.popleft()

            # Nodding condition 1: Sustained closure + downward slump
            if (
                active_closure_ms >= self.nodding_min_closure_ms
                and rel_pitch <= self.nodding_pitch_drop_deg
            ):
                is_nodding_microsleep = True

            # Nodding condition 2: Sudden downward pitch drop of > 16° while eyes are closed
            if len(self._pitch_history) >= 2 and active_closure_ms >= 500.0:
                max_pitch_recent = max(p for _, p in self._pitch_history)
                if (max_pitch_recent - rel_pitch) >= 16.0 and rel_pitch <= -12.0:
                    is_nodding_microsleep = True

        # ------------------------------------------------------------------
        # 5. Blink History Accumulation & Kinematic Aggregation
        # ------------------------------------------------------------------
        completed_blink = features.blink.completed_blink
        new_completed_blink: Optional[BlinkEvent] = None
        if (
            completed_blink is not None
            and completed_blink.end_ts_ms != self._last_processed_blink_end_ts
        ):
            self._blinks.append(completed_blink)
            self._last_processed_blink_end_ts = completed_blink.end_ts_ms
            new_completed_blink = completed_blink

        # Expire blinks older than 60s
        while self._blinks and (ts_ms - self._blinks[0].end_ts_ms) > self.window_60s_ms:
            self._blinks.popleft()

        cutoff_30s = ts_ms - self.window_30s_ms
        blinks_30s = [b for b in self._blinks if b.end_ts_ms >= cutoff_30s]

        # Only valid binocular blinks contribute to rolling binocular fatigue statistics.
        # Unilateral events are preserved in self._blinks for diagnostics but excluded here.
        binocular_blinks_60s = [
            b for b in self._blinks
            if b.is_binocular and b.classification != BlinkClassification.UNCERTAIN
        ]
        binocular_blinks_30s = [
            b for b in blinks_30s
            if b.is_binocular and b.classification != BlinkClassification.UNCERTAIN
        ]

        blink_count_60s = len(binocular_blinks_60s)
        blink_count_30s = len(binocular_blinks_30s)

        if blink_count_60s > 0:
            durations = [b.duration_ms for b in binocular_blinks_60s]
            mean_dur_60s = float(sum(durations) / blink_count_60s)
            prolonged_count_60s = sum(
                1 for b in binocular_blinks_60s
                if b.classification in (
                    BlinkClassification.PROLONGED,
                    BlinkClassification.MICROSLEEP_CANDIDATE,
                )
            )
            prolonged_only_60s = sum(
                1 for b in binocular_blinks_60s if b.classification == BlinkClassification.PROLONGED
            )
            short_durs = [
                b.duration_ms for b in binocular_blinks_60s
                if b.classification != BlinkClassification.MICROSLEEP_CANDIDATE
            ]
            short_count_60s = len(short_durs)
            short_mean_60s = float(sum(short_durs) / short_count_60s) if short_durs else 0.0
            severe_count_60s = sum(1 for d in durations if d >= 500.0)
            reliable_rcrs = [
                b.rcr for b in binocular_blinks_60s
                if getattr(b, "is_kinematics_reliable", True) and b.rcr > 0.0
            ]
            mean_rcr_60s = float(sum(reliable_rcrs) / len(reliable_rcrs)) if reliable_rcrs else 1.0
        else:
            mean_dur_60s = 0.0
            prolonged_count_60s = 0
            prolonged_only_60s = 0
            short_count_60s = 0
            short_mean_60s = 0.0
            severe_count_60s = 0
            mean_rcr_60s = 1.0

        # ------------------------------------------------------------------
        # 6. Yawn History Accumulation
        # ------------------------------------------------------------------
        completed_yawn = features.mar.completed_yawn
        if (
            completed_yawn is not None
            and completed_yawn.end_ts_ms != self._last_processed_yawn_end_ts
        ):
            self._yawns.append(completed_yawn)
            self._last_processed_yawn_end_ts = completed_yawn.end_ts_ms

        # Expire yawns older than 60s
        while self._yawns and (ts_ms - self._yawns[0].end_ts_ms) > self.window_60s_ms:
            self._yawns.popleft()

        yawns_30s = [y for y in self._yawns if y.end_ts_ms >= cutoff_30s]
        yawn_count_60s = len(self._yawns)
        yawn_count_30s = len(yawns_30s)
        active_yawn_ms = (
            features.mar.observed_yawn_duration_ms
            if (features.mar.is_valid and features.mar.is_yawn_in_progress)
            else 0.0
        )

        self._current_closure_duration_ms = active_closure_ms
        self._current_off_road_duration_ms = active_off_road_ms
        self._prev_ts_ms = ts_ms

        metrics = TemporalMetrics(
            timestamp_ms=ts_ms,
            active_closure_duration_ms=active_closure_ms,
            active_off_road_dwell_ms=active_off_road_ms,
            is_mirror_check_context=is_mirror_check,
            is_dashboard_check_context=is_dashboard_check,
            is_nodding_microsleep=is_nodding_microsleep,
            blink_count_60s=blink_count_60s,
            blink_count_30s=blink_count_30s,
            mean_blink_duration_ms_60s=mean_dur_60s,
            prolonged_blink_count_60s=prolonged_count_60s,
            prolonged_only_count_60s=prolonged_only_60s,
            blink_count_excl_microsleep_60s=short_count_60s,
            mean_blink_duration_excl_microsleep_ms_60s=short_mean_60s,
            severe_blink_count_60s=severe_count_60s,
            mean_rcr_60s=mean_rcr_60s,
            yawn_count_60s=yawn_count_60s,
            yawn_count_30s=yawn_count_30s,
            active_yawn_duration_ms=active_yawn_ms,
            perclos_pct=features.perclos.perclos_pct,
            perclos_coverage_pct=features.perclos.coverage_pct,
            perclos_is_reliable=features.perclos.is_reliable,
            has_face=features.has_face,
            face_lost_duration_ms=face_lost_ms,
            is_eye_closed=is_eye_closed_val,
            completed_blink=new_completed_blink,
            downward_dwell_ms=downward_dwell_ms,
            face_lost_while_closed=bool((not features.has_face) and self._face_lost_while_closed),
            face_lost_after_head_drop=bool((not features.has_face) and self._face_lost_after_head_drop),
            closure_bridged=closure_bridged,
            is_in_mirror_zone=bool(is_off_road and zone in (PoseZone.LEFT_MIRROR, PoseZone.RIGHT_MIRROR)),
            is_low_frame_rate=self._is_low_frame_rate(),
            frame_interval_ms=self._frame_interval_ms(),
        )
        self._last_metrics = metrics
        return metrics

    def clear_event_history(self) -> None:
        """
        Forget completed blinks and yawns without touching live timers or the
        "last processed" markers (so the same completed event is not re-ingested).

        Called when calibration finishes: blinks made while following calibration prompts
        (and measured against the old thresholds) must not count toward the 60 s
        prolonged-blink / blink-rate rules of the new monitoring session.
        """
        self._blinks.clear()
        self._yawns.clear()
        self._last_metrics = None

    def reset(self) -> None:
        """Reset all temporal history for a fresh monitoring session."""
        self._recent_frame_intervals_ms.clear()
        self._last_below_closure_ts_ms = None
        self._band_released = False
        self._blinks.clear()
        self._yawns.clear()
        self._pitch_history.clear()
        self._prev_ts_ms = None
        self._closure_start_ts_ms = None
        self._off_road_start_ts_ms = None
        self._downward_start_ts_ms = None
        self._face_lost_start_ts_ms = None
        self._last_processed_blink_end_ts = None
        self._last_processed_yawn_end_ts = None
        self._current_closure_duration_ms = 0.0
        self._current_off_road_duration_ms = 0.0
        self._current_downward_dwell_ms = 0.0
        self._last_metrics = None
        self._last_closed_ts_ms = None
        self._face_lost_while_closed = False
        self._face_lost_after_head_drop = False
        self._recent_pose.clear()
