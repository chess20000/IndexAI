"""Schedule one native combat input stream from PPSSPP's guest clock."""

from dataclasses import dataclass


@dataclass(slots=True)
class GuestCombatClock:
    decision_us: int
    pulse_us: int
    next_decision: int | None = None
    release_at: int | None = None
    last_release: int | None = None
    last_decision: int | None = None
    decisions: int = 0
    decision_gap_us: int = 0
    measured_releases: int = 0
    held_us: int = 0

    def decide(self, guest_us: int | None) -> bool:
        return (
            guest_us is not None
            and (self.next_decision is None or guest_us >= self.next_decision)
            and (self.last_release is None or guest_us > self.last_release)
        )

    def release(self, guest_us: int | None) -> bool:
        return guest_us is not None and self.release_at is not None and guest_us >= self.release_at

    def issued(self, guest_us: int, holding_buttons: bool) -> None:
        # Keep the original cadence when slightly late. A heavily delayed
        # sample skips obsolete decisions and leaves room for a real release.
        next_on_cadence = (self.next_decision if self.next_decision is not None else guest_us) + self.decision_us
        self.next_decision = max(next_on_cadence, guest_us + self.pulse_us)
        if self.last_decision is not None:
            self.decision_gap_us += guest_us - self.last_decision
        self.decisions += 1
        self.last_decision = guest_us
        self.release_at = guest_us + self.pulse_us if holding_buttons else None

    def released(self, guest_us: int | None) -> None:
        if guest_us is not None and self.release_at is not None and guest_us >= self.release_at - self.pulse_us:
            self.measured_releases += 1
            self.held_us += guest_us - (self.release_at - self.pulse_us)
        self.release_at = None
        self.last_release = guest_us

    def summary(self) -> dict:
        return {
            "decisions": self.decisions,
            "mean_decision_guest_ms": round(self.decision_gap_us / (self.decisions - 1) / 1000, 2)
            if self.decisions > 1 else None,
            "measured_releases": self.measured_releases,
            "mean_held_guest_ms": round(self.held_us / self.measured_releases / 1000, 2)
            if self.measured_releases else None,
        }
