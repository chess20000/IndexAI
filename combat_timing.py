"""Track idle cost and guard momentum on the active guest clock."""

from __future__ import annotations

import math


_IDLE_GRACE_SECONDS = 0.5
_IDLE_CAP_SECONDS = 1.25
_IDLE_COST_PER_SECOND = 0.06
_GUARD_QUIET_SECONDS = 1.25
_ATTACK_BOOST_SECONDS = 1.0


class CombatTiming:
    """Account for elapsed combat time without sampling the host clock."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Start a new bout with no carried idle cost or boost."""
        self._guest_time: float | None = None
        self._active = False
        self._idle = False
        self._active_elapsed = 0.0
        self._idle_elapsed = 0.0
        self._last_attack_at = 0.0
        self._attack_boost_until = 0.0

    def advance(self, guest_time: float, *, active: bool, idle: bool) -> float:
        """Advance the active clock and return the new idle cost to subtract."""
        if not math.isfinite(guest_time):
            self._guest_time = None
            self._active = False
            return 0.0
        previous_time = self._guest_time
        if previous_time is not None and guest_time < previous_time:
            self.reset()
            previous_time = None
        elapsed = guest_time - previous_time if active and self._active and previous_time is not None else 0.0
        idle_elapsed = elapsed if idle and self._idle else 0.0
        self._guest_time = guest_time
        self._active = active
        self._idle = active and idle
        if not active:
            return 0.0

        self._active_elapsed += elapsed
        before = self._idle_elapsed
        self._idle_elapsed = min(_IDLE_CAP_SECONDS, before + idle_elapsed)
        charged_seconds = self._idle_elapsed - max(before, _IDLE_GRACE_SECONDS)
        return _IDLE_COST_PER_SECOND * max(0.0, charged_seconds)

    def note_attack(self) -> None:
        """Record an attack the game accepted at the latest active sample."""
        if self._active:
            self._last_attack_at = self._active_elapsed
            self._idle_elapsed = 0.0
            self._idle = False

    def confirm_guard(self) -> float:
        """Return the multiplier for a confirmed guard and arm its attack boost."""
        if not self._active or self._active_elapsed - self._last_attack_at <= _GUARD_QUIET_SECONDS:
            return 1.0
        self._attack_boost_until = self._active_elapsed + _ATTACK_BOOST_SECONDS
        return 2.0

    @property
    def attack_multiplier(self) -> float:
        """Return the multiplier for positive attack reward at the current sample."""
        return 2.0 if self._active and self._active_elapsed < self._attack_boost_until else 1.0
