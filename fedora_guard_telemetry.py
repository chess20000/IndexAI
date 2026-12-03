"""Measure native blocks from the existing private Ad Hoc samples."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import dist

from game_state import BattleState, Fighter


_GUARD_POSE = 11
_GUARD_CONTACT = frozenset({13, 14})
_GUARD_STATES = _GUARD_CONTACT | {_GUARD_POSE}
_HIT_REACTIONS = frozenset({18, 20, 22, 23})
_ASSIST_BUTTONS = frozenset({"ltrigger", "rtrigger"})
_CROSS = frozenset({"cross"})
_SAMPLE_GAP_US = 100_000
_POSE_WINDOW_US = 450_000
_CONTACT_WINDOW_US = 1_000_000
_ATTACK_WINDOW_US = 1_500_000
_ASSIST_WINDOW_US = 2_500_000
# These two Touma attacks have measured contact ticks and close-range windows.
_MEASURED_THREATS = {(1, 59): (14, 1.10), (1, 61): (15, 1.30)}


@dataclass(slots=True)
class _Counts:
    decisions: int = 0
    actionable_decisions: int = 0
    cross_presses: int = 0
    eligible_cross_presses: int = 0
    accepted_guard_poses: int = 0
    contact_onsets: int = 0
    confirmed_contacts: int = 0
    measured_threat_opportunities: int = 0
    measured_threats_with_cross: int = 0
    measured_threats_guarded: int = 0
    duplicate_samples: int = 0
    sample_gap_resets: int = 0
    interrupted_samples: int = 0
    stale_decisions: int = 0
    assist_exclusions: int = 0
    damaged_attempts: int = 0
    rejected_contact_signatures: int = 0
    unattributed_contacts: int = 0
    unmatched_attack_contacts: int = 0


@dataclass(slots=True)
class _Sample:
    own: Fighter
    enemy: Fighter
    us: int
    vblank: int | None
    slot: int


@dataclass(slots=True)
class _Attempt:
    issued_us: int
    accepted: bool = False


def _action_onset(previous: Fighter, current: Fighter) -> bool:
    return current.action_id != previous.action_id or (
        previous.action_ticks is not None and current.action_ticks is not None
        and current.action_ticks < previous.action_ticks
    )


def _assist_started(previous: Fighter, current: Fighter) -> bool:
    return previous.assist_cooldown is not None and current.assist_cooldown is not None and (
        previous.assist_cooldown <= 0 < current.assist_cooldown
    )


def _guard_signature(previous: Fighter, current: Fighter) -> bool:
    return (
        previous.action_id in _GUARD_STATES
        and current.action_ticks is not None and 0 <= current.action_ticks <= 6
        and previous.hp == current.hp and current.hp > 0
        and previous.combo_received is not None and previous.combo_received == current.combo_received
        and current.overdrive_hp - previous.overdrive_hp == 25
    )


def confirmed_guard_contact(previous: Fighter, current: Fighter) -> bool:
    """Identify a new native block impact from the defender's visible outcome."""
    return (current.action_id in _GUARD_CONTACT and _action_onset(previous, current)
            and _guard_signature(previous, current))


class GuardTelemetry:
    """Record one seat's guard metrics for one round without affecting play.

    Observe each reader sample before recording a decision on that same sample.
    Pass the selected buttons after successful delivery, marking a still-held
    Cross with ``cross_rising=False``. Timer releases are not decisions.
    """

    def __init__(self) -> None:
        self._counts = _Counts()
        self._restart_trace(None)

    def summary(self) -> dict[str, int]:
        return asdict(self._counts)

    def _restart_trace(self, sample: _Sample | None) -> None:
        self._previous = sample
        self._decision_us: int | None = None
        self._attempt: _Attempt | None = None
        self._attack_epoch = 0
        self._attack_us: int | None = None
        self._guarded_epoch = 0
        self._measured_epoch = 0
        self._measured_cross_epoch = 0
        self._assist_us = (
            sample.us if sample is not None and any(
                (fighter.assist_cooldown or 0) > 0 for fighter in (sample.own, sample.enemy)
            ) else None
        )

    def _assist_clear(self, sample: _Sample) -> bool:
        return (
            sample.own.assist_cooldown is not None and sample.enemy.assist_cooldown is not None
            and (self._assist_us is None or sample.us - self._assist_us > _ASSIST_WINDOW_US)
        )

    def observe(
        self, battle: BattleState | None, slot: int, guest_us: int | None,
        sample_vblank: int | None = None,
    ) -> None:
        previous = self._previous
        if battle is None or battle.mode != 1 or not battle.active or guest_us is None:
            if previous is not None:
                self._counts.interrupted_samples += 1
                self._restart_trace(None)
            return
        sample = _Sample(battle.fighters[slot], battle.fighters[1 - slot], guest_us, sample_vblank, slot)
        if previous is None:
            self._restart_trace(sample)
            return
        if (sample.slot, sample.own.character, sample.enemy.character) != (
            previous.slot, previous.own.character, previous.enemy.character,
        ) or sample.us < previous.us or (
            sample.vblank is not None and previous.vblank is not None and sample.vblank < previous.vblank
        ):
            self._counts.interrupted_samples += 1
            self._restart_trace(sample)
            return
        if sample.us == previous.us or sample.vblank is not None and sample.vblank == previous.vblank:
            self._counts.duplicate_samples += 1
            return
        if sample.us - previous.us > _SAMPLE_GAP_US:
            self._counts.sample_gap_resets += 1
            self._restart_trace(sample)
            return
        self._previous = sample

        if _assist_started(previous.own, sample.own) or _assist_started(previous.enemy, sample.enemy):
            self._assist_us = sample.us
        # The broad action family is used only for deduplication. It does not
        # establish range, attack identity, or a credible contact opportunity.
        if 54 <= sample.enemy.action_id < 256 and _action_onset(previous.enemy, sample.enemy):
            self._attack_epoch += 1
            self._attack_us = sample.us
        self._observe_guard(previous, sample)

    def note_decision(
        self, battle: BattleState | None, slot: int, buttons: Iterable[str], guest_us: int | None,
        *, cross_rising: bool = True,
    ) -> None:
        sample = self._previous
        if (sample is None or battle is None or battle.mode != 1 or not battle.active
                or sample.slot != slot or guest_us != sample.us or self._decision_us == guest_us
                or battle.fighters[slot] != sample.own or battle.fighters[1 - slot] != sample.enemy):
            self._counts.stale_decisions += 1
            return

        self._decision_us = guest_us
        self._counts.decisions += 1
        pressed = frozenset(buttons)
        cross = pressed == _CROSS and cross_rising
        self._counts.cross_presses += cross
        if pressed and pressed != _CROSS:
            self._attempt = None
        if not _ASSIST_BUTTONS.isdisjoint(pressed):
            self._assist_us = guest_us
        if sample.own.action_id != 2 or sample.own.hp <= 0:
            return

        self._counts.actionable_decisions += 1
        if not self._assist_clear(sample):
            self._counts.assist_exclusions += cross
            return
        self._note_opportunity(sample, cross)
        if cross:
            self._counts.eligible_cross_presses += 1
            self._attempt = _Attempt(sample.us)

    def _note_opportunity(self, sample: _Sample, cross: bool) -> None:
        own, enemy = sample.own, sample.enemy
        threat = _MEASURED_THREATS.get((enemy.character, enemy.action_id))
        if (threat is None or self._attack_us is None or enemy.action_ticks is None
                or own.position is None or enemy.position is None):
            return
        ticks, reach = threat
        if not (0 <= enemy.action_ticks < ticks - 2 and 0 < dist(own.position[:2], enemy.position[:2]) <= reach):
            return
        if self._attack_epoch != self._measured_epoch:
            self._measured_epoch = self._attack_epoch
            self._counts.measured_threat_opportunities += 1
        if cross and self._attack_epoch != self._measured_cross_epoch:
            self._measured_cross_epoch = self._attack_epoch
            self._counts.measured_threats_with_cross += 1

    def _observe_guard(self, previous: _Sample, sample: _Sample) -> None:
        before, own = previous.own, sample.own
        onset = own.action_id in _GUARD_CONTACT and _action_onset(before, own)
        self._counts.contact_onsets += onset
        attempt = self._attempt
        if not self._assist_clear(sample):
            self._counts.assist_exclusions += attempt is not None or onset
            self._attempt = None
            return
        if attempt is not None:
            age = sample.us - attempt.issued_us
            if own.hit_confirmed_since(before) or own.action_id in _HIT_REACTIONS or own.hp <= 0:
                self._counts.damaged_attempts += 1
                self._attempt = None
            elif attempt.accepted:
                if age > _CONTACT_WINDOW_US or own.action_id not in _GUARD_STATES:
                    self._attempt = None
            elif age > _POSE_WINDOW_US or own.action_id not in {2, _GUARD_POSE}:
                self._attempt = None
            elif own.action_id == _GUARD_POSE:
                attempt.accepted = True
                self._counts.accepted_guard_poses += 1

        if not onset:
            return
        if not confirmed_guard_contact(before, own):
            self._counts.rejected_contact_signatures += 1
            # An ambiguous impact makes the originating press ambiguous too.
            self._attempt = None
        elif self._attempt is None or not self._attempt.accepted:
            self._counts.unattributed_contacts += 1
        elif (self._attack_us is None or sample.us - self._attack_us > _ATTACK_WINDOW_US
                or self._attack_epoch == self._guarded_epoch):
            self._counts.unmatched_attack_contacts += 1
            self._attempt = None
        else:
            self._counts.confirmed_contacts += 1
            self._counts.measured_threats_guarded += self._attack_epoch == self._measured_epoch
            self._guarded_epoch = self._attack_epoch
            self._attempt = None
