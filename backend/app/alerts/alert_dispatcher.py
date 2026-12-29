"""
DriveGuard — Alert Dispatcher (Phase 8).

Decouples AlertStateManager from output channels (AudioWarningEngine, Visual HUD,
and EventLogger).

Enforces:
1. Event-driven priority dispatch (CRITICAL > WARNING > ATTENTION > RECOVERY).
2. Duplicate announcement suppression (no repeated voice warnings for unchanged states).
3. Cooldown management to eliminate alarm fatigue.
4. Cancellation of obsolete queued announcements upon state transition or recovery.
5. Preemption coordination (CRITICAL preempts lower-priority playback; lower alerts cannot interrupt CRITICAL).
6. Runtime audio Enable/Disable toggle integration (immediate silencing without affecting safety detection).
7. Independent delivery to visual, auditory, and logging sinks.
8. Asynchronous non-blocking operation (never blocks the webcam capture loop).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from backend.app.alerts.alert_state import AlertState, AlertTransition
from backend.app.alerts.audio_settings import AudioSettingsStore, audio_settings_store
from backend.app.alerts.audio_warning_engine import AudioWarningEngine
from backend.app.alerts.event_logger import AlertEventLogger

logger = logging.getLogger("driveguard.alert_dispatcher")


# How long a button press quiets the laptop. Same as REARM_AFTER_MS in firmware/driveguard_alert_unit.
ACKNOWLEDGE_SILENCE_MS = 2000.0


class _SilentAudioEngine:
    """Stands in for the audio engine when alerts are logged but not played."""

    voice_enabled = False

    def set_enabled(self, enabled: bool) -> None:
        """Nothing to enable."""

    def cancel_obsolete(self, target_state: AlertState) -> None:
        """Nothing is queued."""

    def enqueue_alert(self, **_: Any) -> bool:
        """Report that no sound was queued."""
        return False

    def enqueue_recovery(self, timestamp_ms: float) -> bool:
        """Report that no sound was queued."""
        return False

    def shutdown(self) -> None:
        """Nothing to stop."""


class AlertDispatcher:
    """
    Central alert distribution coordinator directing validated alert transitions
    to visual interfaces, audio warning engines, and audit loggers.
    """

    def __init__(
        self,
        audio_engine: Optional[AudioWarningEngine],
        settings_store: Optional[AudioSettingsStore] = None,
        event_logger: Optional[AlertEventLogger] = None,
        attention_cooldown_ms: float = 12000.0,
        warning_cooldown_ms: float = 15000.0,
        critical_reminder_cooldown_ms: float = 10000.0,
        continuous_critical_alarm: bool = True,
        siren_voice_reminder_ms: Optional[float] = 30000.0,
        recovery_voice_cooldown_ms: float = 30000.0,
        recovery_voice_after_attention: bool = False,
    ) -> None:
        self.audio_engine = audio_engine if audio_engine is not None else _SilentAudioEngine()
        # Fix 7: while CRITICAL is active and the driver has not started recovering,
        # loop the critical tone continuously (voice reminders still play in between).
        self.continuous_critical_alarm = bool(continuous_critical_alarm)
        # While the siren runs, the long CRITICAL voice clip would otherwise displace the
        # siren most of the time; space voice reminders out. None = legacy cadence.
        self.siren_voice_reminder_ms = siren_voice_reminder_ms
        # Fix 17: avoid alarm fatigue from a "back to normal" clip after every minor event.
        self.recovery_voice_cooldown_ms = float(recovery_voice_cooldown_ms)
        self.recovery_voice_after_attention = bool(recovery_voice_after_attention)
        self._last_recovery_voice_ts_ms: Optional[float] = None
        self.settings_store = settings_store or audio_settings_store
        self.event_logger = event_logger or AlertEventLogger()

        self.attention_cooldown_ms = attention_cooldown_ms
        self.warning_cooldown_ms = warning_cooldown_ms
        self.critical_reminder_cooldown_ms = critical_reminder_cooldown_ms

        # State tracking for deduplication & cooldowns
        self._last_announced_state: Optional[AlertState] = None
        self._last_announced_ts_ms: Dict[AlertState, float] = {}
        # Reason of the last announcement, so CRITICAL reminders repeat the same phrase.
        self._last_announced_reason_code: Optional[str] = None
        self._last_critical_reminder_log_ts_ms: Optional[float] = None
        self._listeners: List[Callable[[AlertTransition], None]] = []
        self._acknowledged_until_ms: Optional[float] = None

        # Connect settings store listener
        self.settings_store.add_listener(self._on_audio_setting_changed)
        # Sync initial state
        self.audio_engine.set_enabled(self.settings_store.is_audio_enabled())

    @property
    def is_audio_enabled(self) -> bool:
        return self.settings_store.is_audio_enabled()

    @property
    def is_audio_available(self) -> bool:
        """Fix 6: True only if the audio engine can actually produce sound."""
        return bool(getattr(self.audio_engine, "audio_available", False))

    def _is_state_audible(self, state: AlertState, audio_enabled: bool) -> bool:
        """Fix 5: CRITICAL bypasses the user mute (safety floor); other states obey it."""
        if audio_enabled:
            return True
        return state == AlertState.CRITICAL and bool(getattr(self.audio_engine, "critical_bypasses_mute", False))

    def _update_siren(
        self,
        current_state: AlertState,
        is_recovering: bool,
        critical_condition_active: Optional[bool] = None,
    ) -> None:
        """
        Fix 7: siren ON only while the CRITICAL hazard is actually happening.

        The CRITICAL *alert* stays latched after the hazard ends (e.g. eyes open again but
        PERCLOS / prolonged blinks keep the decision at WARNING), and can stay latched for a
        minute. The siren must follow the live condition (`critical_condition_active`, i.e. the
        decision engine still reports CRITICAL_WARNING), not the latch. When the caller does not
        supply it (None), fall back to "CRITICAL and not recovering".
        """
        if not self.continuous_critical_alarm:
            return
        start = getattr(self.audio_engine, "start_critical_siren", None)
        stop = getattr(self.audio_engine, "stop_critical_siren", None)
        if start is None or stop is None:
            return
        active = current_state == AlertState.CRITICAL and not is_recovering
        if critical_condition_active is not None:
            active = active and bool(critical_condition_active)
        if active:
            start()
        else:
            stop()

    def add_transition_listener(self, callback: Callable[[AlertTransition], None]) -> None:
        """Register a visual/UI listener for alert state transitions."""
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_transition_listener(self, callback: Callable[[AlertTransition], None]) -> None:
        """Unregister a transition listener."""
        if callback in self._listeners:
            self._listeners.remove(callback)

    def toggle_audio(self, active_state: Optional[AlertState] = None, timestamp_ms: float = 0.0) -> bool:
        """
        User-facing toggle for audio warnings.
        If re-enabled while CRITICAL is active, triggers one CRITICAL announcement.
        Returns the new boolean audio enabled state.
        """
        new_enabled = self.settings_store.toggle()
        logger.info("AlertDispatcher toggled audio warnings: %s", "ENABLED" if new_enabled else "MUTED")

        # If re-enabled and an active CRITICAL alert is present, announce once according to policy
        if new_enabled and active_state == AlertState.CRITICAL:
            logger.info("Audio re-enabled while CRITICAL is active; announcing danger warning.")
            self._dispatch_audio_alert(
                state=AlertState.CRITICAL,
                timestamp_ms=timestamp_ms,
                force=True,
            )

        return new_enabled

    def acknowledge(self, timestamp_ms: float) -> None:
        """
        The driver pressed the alarm button: quiet the current alarm for a short time only.
        It returns if the danger continues, and a more severe alert sounds at once.
        """
        self._acknowledged_until_ms = timestamp_ms + ACKNOWLEDGE_SILENCE_MS
        stop = getattr(self.audio_engine, "stop_critical_siren", None)
        if stop is not None:
            stop()
        silence = getattr(self.audio_engine, "silence_above", None)
        if silence is not None:
            silence(0)

    def dispatch(
        self,
        transition: Optional[AlertTransition],
        current_state: AlertState,
        timestamp_ms: float,
        is_recovering: bool = False,
        critical_condition_active: Optional[bool] = None,
    ) -> None:
        """
        Dispatch alert evaluation results to audio, visual, and logging subsystems.

        `critical_condition_active`: whether the CRITICAL hazard is live right now (decision
        state CRITICAL_WARNING). Controls the continuous siren; None = legacy behaviour.

        Handles:
        - Significant transitions (new state or recovery event).
        - Periodic reminders for active critical alerts if configured cooldown passes.
        """
        audio_enabled = self.is_audio_enabled

        got_worse = transition is not None and transition.new_state.severity > transition.previous_state.severity
        if got_worse or (self._acknowledged_until_ms is not None and timestamp_ms >= self._acknowledged_until_ms):
            self._acknowledged_until_ms = None
        is_acknowledged = self._acknowledged_until_ms is not None

        # Fix 7: keep the continuous siren in sync with the authoritative alert state.
        siren_state = transition.new_state if transition is not None else current_state
        siren_recovering = is_recovering if transition is None or not transition.is_recovery else True
        self._update_siren(siren_state, siren_recovering, False if is_acknowledged else critical_condition_active)

        # Case 1: A formal state transition or recovery occurred
        if transition is not None:
            # 1. Notify visual listeners immediately
            self._notify_visual_listeners(transition)

            # 2. Cancel obsolete queued announcements
            self.audio_engine.cancel_obsolete(target_state=transition.new_state)
            # 2b. Verified recovery (the alert manager only ever lowers the alert this way): cut off
            # any more-severe announcement still playing, so the 6.6 s CRITICAL voice stops when
            # the driver is back to normal.
            if transition.is_recovery:
                silence = getattr(self.audio_engine, "silence_above", None)
                if silence is not None:
                    silence(transition.new_state.severity)

            # 3. Determine auditory announcement requirement
            playback_status = "MUTED" if not audio_enabled else "SKIPPED"
            announcement_requested = False

            if transition.is_recovery:
                # Recovery back to normal
                self._last_announced_state = AlertState.NORMAL
                announcement_requested = True
                skip_reason = self._recovery_voice_skip_reason(transition)
                if skip_reason is None and not getattr(self.audio_engine, "voice_enabled", True):
                    # Tones-only mode: recovery is silent (the alarm stopping is the cue).
                    skip_reason = "SKIPPED_TONES_ONLY"
                if skip_reason is not None:
                    playback_status = skip_reason
                elif audio_enabled:
                    queued = self.audio_engine.enqueue_recovery(timestamp_ms=transition.timestamp_ms)
                    playback_status = "SUCCESS" if queued else "FAILED"
                    if queued:
                        self._last_recovery_voice_ts_ms = transition.timestamp_ms

            elif transition.new_state in (AlertState.ATTENTION, AlertState.WARNING, AlertState.CRITICAL):
                # Escalation or new warning level
                announcement_requested = True
                if self._is_state_audible(transition.new_state, audio_enabled):
                    last_sev = self._last_announced_state.severity if self._last_announced_state else 0
                    is_severity_escalation = transition.new_state.severity > last_sev
                    queued = self._dispatch_audio_alert(
                        state=transition.new_state,
                        timestamp_ms=transition.timestamp_ms,
                        force=is_severity_escalation,
                        reason_code=transition.reason_code,
                    )
                    playback_status = "SUCCESS" if queued else "SKIPPED_COOLDOWN"

            # 4. Log structured alert event
            self.event_logger.log_event(
                timestamp_ms=transition.timestamp_ms,
                previous_state=transition.previous_state.value,
                new_state=transition.new_state.value,
                severity=transition.severity,
                reason_code=transition.reason_code,
                reason_message=str(transition.reason) if transition.reason else None,
                is_recovery=transition.is_recovery,
                announcement_requested=announcement_requested,
                audio_enabled=audio_enabled,
                playback_status=playback_status,
                details=transition.details,
            )
            return

        # Case 2: Ongoing state without transition
        # Check if periodic reminder is warranted for sustained CRITICAL alarm
        if current_state == AlertState.CRITICAL and not is_recovering and not is_acknowledged:
            last_audio_ts = self._last_announced_ts_ms.get(AlertState.CRITICAL)
            ref_candidates = [t for t in (last_audio_ts, self._last_critical_reminder_log_ts_ms) if t is not None]
            last_ts = max(ref_candidates) if ref_candidates else None
            reminder_interval_ms = self.critical_reminder_cooldown_ms
            if self.siren_voice_reminder_ms is not None and (
                bool(getattr(self.audio_engine, "is_siren_active", False)) or critical_condition_active is False
            ):
                # Siren running, or CRITICAL only latched (driver awake again): space out the
                # long voice clip instead of repeating it every 10 s.
                reminder_interval_ms = max(reminder_interval_ms, self.siren_voice_reminder_ms)
            if last_ts is None or (timestamp_ms - last_ts) >= reminder_interval_ms:
                playback_status = "MUTED" if not audio_enabled else "SKIPPED"
                # The mute bypass is a safety floor for a LIVE critical hazard. Once the driver is
                # awake again (CRITICAL only latched), reminders respect the user's mute.
                reminder_audible = (
                    audio_enabled
                    if critical_condition_active is False
                    else self._is_state_audible(AlertState.CRITICAL, audio_enabled)
                )
                if reminder_audible:
                    queued = self._dispatch_audio_alert(
                        state=AlertState.CRITICAL,
                        timestamp_ms=timestamp_ms,
                        force=True,
                        reason_code=self._last_announced_reason_code,
                    )
                    playback_status = "SUCCESS" if queued else "FAILED"
                    if queued:
                        logger.info("Dispatched periodic CRITICAL reminder audio announcement.")
                self._last_critical_reminder_log_ts_ms = timestamp_ms
                self.event_logger.log_event(
                    timestamp_ms=timestamp_ms,
                    previous_state=current_state.value,
                    new_state=current_state.value,
                    severity=current_state.severity,
                    reason_code="CRITICAL_PERIODIC_REMINDER",
                    reason_message="Periodic CRITICAL danger reminder dispatched.",
                    is_recovery=False,
                    announcement_requested=True,
                    audio_enabled=audio_enabled,
                    playback_status=playback_status,
                    details={"periodic_reminder": True},
                )

    def shutdown(self) -> None:
        """Shutdown dispatcher and underlying audio engine."""
        self.settings_store.remove_listener(self._on_audio_setting_changed)
        stop = getattr(self.audio_engine, "stop_critical_siren", None)
        if stop is not None:
            stop()
        self.audio_engine.shutdown()

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    def _dispatch_audio_alert(
        self,
        state: AlertState,
        timestamp_ms: float,
        force: bool = False,
        reason_code: Optional[str] = None,
    ) -> bool:
        """
        Evaluate cooldown and enqueue audio alert if eligible.
        ``reason_code`` selects the phrase that names the cause (see AudioWarningEngine).
        """
        last_announced_ts = self._last_announced_ts_ms.get(state)
        cooldown = self._get_cooldown_for_state(state)

        # Allow immediate dispatch on state escalation, first announcement, or if cooldown elapsed
        if not force and last_announced_ts is not None and (timestamp_ms - last_announced_ts) < cooldown:
            logger.debug("Suppressing audio alert (%s) due to active cooldown.", state.value)
            return False

        # Enqueue with both tone and voice
        if reason_code is not None:
            queued = self.audio_engine.enqueue_alert(
                state=state,
                timestamp_ms=timestamp_ms,
                play_tone=True,
                play_voice=True,
                reason_code=reason_code,
            )
        else:
            queued = self.audio_engine.enqueue_alert(
                state=state,
                timestamp_ms=timestamp_ms,
                play_tone=True,
                play_voice=True,
            )

        if queued:
            self._last_announced_reason_code = reason_code
            self._last_announced_state = state
            self._last_announced_ts_ms[state] = timestamp_ms

        return queued

    def _recovery_voice_skip_reason(self, transition: AlertTransition) -> Optional[str]:
        """Fix 17: return why the recovery clip is skipped, or None to play it."""
        if not self.recovery_voice_after_attention and transition.previous_state == AlertState.ATTENTION:
            return "SKIPPED_MINOR_EVENT"
        last = self._last_recovery_voice_ts_ms
        if last is not None and (transition.timestamp_ms - last) < self.recovery_voice_cooldown_ms:
            return "SKIPPED_COOLDOWN"
        return None

    def _get_cooldown_for_state(self, state: AlertState) -> float:
        if state == AlertState.ATTENTION:
            return self.attention_cooldown_ms
        elif state == AlertState.WARNING:
            return self.warning_cooldown_ms
        elif state == AlertState.CRITICAL:
            return self.critical_reminder_cooldown_ms
        return 5000.0

    def _notify_visual_listeners(self, transition: AlertTransition) -> None:
        for cb in list(self._listeners):
            try:
                cb(transition)
            except Exception as e:
                logger.error("Error in visual transition listener: %s", e)

    def _on_audio_setting_changed(self, enabled: bool) -> None:
        """Callback when user toggles audio settings."""
        self.audio_engine.set_enabled(enabled)
        # Clear announced state if disabled so re-enabling behaves cleanly
        if not enabled:
            logger.info("Audio disabled: active audio terminated and pending alerts cleared.")
