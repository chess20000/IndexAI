"""Collect renderer-certified attachment pixels in a private PPO bout."""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

import fedora_selfplay as pair
from fedora_arena_attachment import (
    AttachmentDisplay,
    AttachmentScreenReceipt,
    capture_attachment_display,
    capture_attachment_target,
    certify_attachment,
)
from fedora_arena_entities import RegisteredAttachmentReader
from fedora_arena_policy import ArenaKind, ArenaOwner
from fedora_ge_region_proof import LocalRegionCertificate, UncertifiableFrame, region_probe_diagnostics
from fedora_world_canary import (
    _EXACT_REGION_SIDE,
    _FRAME_US,
    _OneShot,
    _align_capture_vblank,
    _paused_driver,
    _region_and_target,
    _save_failed_capture,
)
from fedora_world_training_probe import WorldTrainingProbe
from ppsspp import PPSSPPClient, PPSSPPError
from record_arena_move_cases import CASES
from survival_bench import _guest_vblank, _step_clock

if TYPE_CHECKING:
    from fedora_arena_reader import ArenaObservation
    from game_state import BattleState


ORIGAMI_CASE = "tsuchimikado-origami"
ATTACHMENT_CASES = {
    "stiyl-rune": (9, 0, ArenaKind.STIYL_RUNE),
    "sister-projectile": (22, 1, ArenaKind.SISTER_RIFLE_BULLET),
    ORIGAMI_CASE: (33, 0, ArenaKind.TSUCHIMIKADO_ORIGAMI_NORTH),
}
_CERTIFIABLE_KINDS = frozenset(kind for _, _, kind in ATTACHMENT_CASES.values())
_ORIGAMI_NORTH_FAMILY = 0x81
_ORIGAMI_CAPTURE_LIMIT = 4


@dataclass(frozen=True, slots=True)
class AttachmentBehaviorSample:
    receipt: AttachmentScreenReceipt
    proof: LocalRegionCertificate
    battle: BattleState
    public: ArenaObservation | None
    display: AttachmentDisplay

    def matches(self, number, slot, battle, sample_us, vblank, *, client, supports):
        target, receipt, proof = self.display.target, self.receipt, self.proof
        if (battle is None or type(sample_us) is not int or type(vblank) is not int
                or client is not target.client or (number, slot) != (target.seat, target.slot)
                or (number, slot) != (receipt.seat, receipt.slot) or supports != target.supports
                or not battle.active or not self.battle.active or battle.mode != 1 or self.battle.mode != 1
                or battle.stage != target.stage or self.battle.stage != target.stage
                or tuple(f.character for f in battle.fighters) != target.fighters
                or tuple(f.character for f in self.battle.fighters) != target.fighters):
            return False
        owner = ArenaOwner.SELF if target.team == slot else ArenaOwner.OPPONENT
        x, y = receipt.pixel_center
        return (
            receipt.kind in _CERTIFIABLE_KINDS and receipt.kind == target.kind
            and target.signature.vertex_range is not None and receipt.owner == owner
            and receipt.pixel_center == proof.visible_pixel_center
            and 0 <= x <= 479 and 0 <= y <= 271 and proof.surviving_rgb_pixels > 0
            and receipt.submission_vblank == proof.submission_vblank == target.signature.vblank
            and receipt.display_vblank == proof.display_vblank == self.display.vblank == target.signature.vblank + 2
            and vblank <= target.signature.vblank and 0 <= receipt.display_vblank - vblank <= 24
            and receipt.guest_us == self.display.guest_us and sample_us <= target.guest_us < receipt.guest_us
            and 0 <= receipt.guest_us - sample_us <= 500_000
            and (self.public is None or self.public.vblank == receipt.display_vblank)
        )


class AttachmentTrainingProbe(WorldTrainingProbe):
    """Use native controls for discovery and actual local pixels for behavior."""

    def __init__(self, native_kind):
        choices = [(case, details) for case, details in ATTACHMENT_CASES.items() if details[0] == native_kind]
        if len(choices) != 1:
            raise ValueError("Unsupported attachment canary kind")
        super().__init__(exact_ge=True, fixture=True)
        self.case, (_, self.actor_seat, kind) = choices[0]
        self.move_case = CASES[self.case]
        self.native_kind = native_kind
        self.observer_seat = 1 - self.actor_seat
        self.certified_kinds = (kind,)
        self.roster_selection = "visible_attachment_fixture"
        self.prepare_bout = self._prepare_attachment_bout
        self._held_client = None
        self._observer_reader = None
        self._remaining_origami_captures = _ORIGAMI_CAPTURE_LIMIT

    def configure_roster(self):
        super().configure_roster(lineup=tuple(dict(attacker=attacker, partner=partner)
                                               for attacker, partner in self.move_case.lineup))

    def _registered(self, seat, battle, slot, vblank):
        if self._observer_reader is None:
            self._observer_reader = RegisteredAttachmentReader(seat.client)
        sample = self._observer_reader.sample(battle, expected_vblank=vblank)
        return sample is not None and any(
            candidate.native_kind == self.native_kind and candidate.fighter_slot == 1 - slot
            and (self.case != ORIGAMI_CASE or candidate.family == _ORIGAMI_NORTH_FAMILY)
            for candidate in sample.candidates
        )

    def _rune_registration_counts(self, seats, slots):
        samples = []
        for seat, slot in zip(seats, slots, strict=True):
            self.guard.check()
            with _paused_driver(seat.client):
                battle, ok = seat.sample()
                reader = seat.reader
                vblank = reader.sample_vblank
                registry = None
                if ok and battle is not None and battle.active and vblank is not None:
                    registry = RegisteredAttachmentReader(seat.client).sample(battle, expected_vblank=vblank)
                caster_slot = slot if seat.number == self.actor_seat else 1 - slot
                hud = getattr(reader, "sample_arena", None)
                samples.append({
                    "seat": seat.number,
                    "vblank": vblank,
                    "rune_hud_count": hud.stiyl_rune_count[caster_slot] if hud is not None and hud.vblank == vblank else None,
                    "registered_caster_runes": None if registry is None else sum(
                        item.native_kind == self.native_kind and item.fighter_slot == caster_slot
                        for item in registry.candidates
                    ),
                })
        return samples

    def _hold_registered_frame(self, observer, slot, wait_frames):
        client = observer.client
        limit = _guest_vblank(client) + wait_frames
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.guard.check()
            already_paused = client.request("cpu.status")["stepping"]
            if not already_paused:
                client.set_stepping(True)
            try:
                battle, ok = observer.sample()
                vblank = observer.reader.sample_vblank
                if (ok and battle is not None and battle.active and vblank is not None
                        and self._registered(observer, battle, slot, vblank)):
                    if not already_paused:
                        self._held_client = client
                    return vblank
            finally:
                if not already_paused and self._held_client is not client:
                    client.set_stepping(False)
            if vblank is not None and vblank >= limit:
                break
            time.sleep(0.012)
        return None

    def _prepare_attachment_bout(self, seats, slots, battles):
        for index, (seat, slot, battle) in enumerate(zip(seats, slots, battles, strict=True)):
            supports = seat.reader.sample_supports
            if (seat.number != index or slot not in (0, 1) or not battle.active or battle.mode != 1 or supports is None
                    or any((battle.fighters[team].character, supports[team])
                           != self.move_case.lineup[expected]
                           for team, expected in ((slot, index), (1 - slot, 1 - index)))):
                raise RuntimeError("The attachment prelude selected a different native roster")
            seat.control_history = None
        self.next_sample_us = [0, 0]
        self._remaining_origami_captures = _ORIGAMI_CAPTURE_LIMIT
        observer = seats[self.observer_seat]
        self._observer_reader = RegisteredAttachmentReader(observer.client)
        self._wait_neutral(observer)
        # Each isolated canary reuses only the first recorded native move.
        pulse = self.move_case.pulses[0]
        registration_counts = None
        if self.native_kind == 9:
            # Observe the placed card before arming or approaching it can change its state.
            registration_counts = {"before_placement": self._rune_registration_counts(seats, slots)}
        actor = seats[pulse.seat]
        actor.action(pulse.buttons, time.monotonic())
        try:
            self._wait_frames(actor, pulse.hold)
        finally:
            actor.action((), time.monotonic())
        if registration_counts is not None:
            self._wait_frames(observer, pulse.observe)
            registration_counts["after_settle"] = self._rune_registration_counts(seats, slots)
        elif self.case == ORIGAMI_CASE:
            self._wait_frames(observer, pulse.release_stills[0])
        candidate_vblank = self._hold_registered_frame(observer, slots[self.observer_seat], pulse.observe)
        pair.emit("arena_attachment_canary_prelude", case=self.case, actor=self.actor_seat,
                  observer=self.observer_seat, candidate_vblank=candidate_vblank, included_in_rollout=False,
                  registration_counts=registration_counts,
                  pulses=[{"seat": pulse.seat, "buttons": pulse.buttons, "hold_frames": pulse.hold}])

    def _capture(self, seat, target, xy, framebuffer, phase):
        driver = seat.client
        port = pair.SEAT_PORTS[seat.number]
        submitted = target.signature.vblank
        with PPSSPPClient(port) as render_peer, PPSSPPClient(port) as ge_peer:
            trace_pid, dump_pid = render_peer.version()["pid"], ge_peer.version()["pid"]
            if trace_pid != target.emulator_pid or dump_pid != target.emulator_pid:
                raise UncertifiableFrame("attachment renderer peers belong to another emulator")
            parameters = dict(target.render_params, regionDynamic=True, regionSide=_EXACT_REGION_SIDE,
                              regionX=xy[0], regionY=xy[1], regionFramebufferAddress=framebuffer)
            trace = _OneShot(render_peer, "gpu.record.tracePrimitives", parameters)
            dump = _OneShot(ge_peer, "gpu.record.dumpMemory",
                            {"exactVBlank": submitted, "exactDisplayVBlank": submitted + 2})
            for _ in range(2):
                self.guard.check()
                _step_clock(driver, _FRAME_US)
            battle, ok = seat.sample()
            reader = seat.reader
            displayed = None
            if ok and reader.sample_vblank == submitted + 2:
                displayed = capture_attachment_display(
                    driver, target, battle, reader.sample_supports, seat=seat.number, slot=target.slot,
                    expected_vblank=reader.sample_vblank, expected_guest_us=reader.sample_us,
                )
            public = getattr(reader, "sample_arena", None)
            native_trace, native_dump = trace.take(), dict(dump.take())
        uri = native_dump.pop("uri", None)
        prefix = "data:application/octet-stream;base64,"
        if not isinstance(uri, str) or not uri.startswith(prefix):
            raise UncertifiableFrame("invalid attachment GE dump")
        try:
            ge = b64decode(uri[len(prefix):], validate=True)
        except ValueError as error:
            raise UncertifiableFrame("invalid attachment GE dump bytes") from error
        if displayed is None:
            raise UncertifiableFrame("exact attachment display was unavailable")
        try:
            receipt, proof = certify_attachment(target, displayed, ge, native_dump, native_trace, framebuffer, xy,
                                                 trace_pid=trace_pid, dump_pid=dump_pid, region_side=_EXACT_REGION_SIDE)
        except UncertifiableFrame as error:
            details = {"capturePhaseUs": phase, "rejections": {displayed.vblank: str(error)},
                       "matchedPrimitives": native_trace.get("matchedPrimitives"),
                       "vertexAddressRange": native_trace.get("vertexAddressRange"),
                       "pixels": region_probe_diagnostics(ge, native_trace)}
            _save_failed_capture(seat, port, xy, framebuffer, target.render_params, _EXACT_REGION_SIDE,
                                 ge, native_dump, native_trace,
                                 {displayed.vblank: (displayed.rgb, battle, displayed.guest_us, public)}, details)
            pair.emit("arena_attachment_renderer_rejected", case=self.case, seat=seat.number,
                      submission_vblank=submitted, **details)
            return None
        return AttachmentBehaviorSample(receipt, proof, battle, public, displayed)

    def _sample(self, seat, slot):
        driver = seat.client
        with _paused_driver(driver) as emulator_pid:
            for attempt in range(3):
                phase = _align_capture_vblank(driver, self.guard.check)
                battle, ok = seat.sample()
                reader = seat.reader
                if not ok or battle is None or not battle.active:
                    return None
                target = capture_attachment_target(
                    driver, battle, reader.sample_supports, seat=seat.number, slot=slot, team=1 - slot,
                    native_kind=self.native_kind, expected_vblank=reader.sample_vblank, expected_guest_us=reader.sample_us,
                    mesh_rank=attempt if self.case == ORIGAMI_CASE else 0,
                )
                if target is None or target.emulator_pid != emulator_pid:
                    pair.emit("arena_attachment_target_unavailable", case=self.case, seat=seat.number,
                              submission_vblank=reader.sample_vblank, reason="No same-frame verified asset and pose")
                    continue
                if target.kind != self.certified_kinds[0]:
                    pair.emit("arena_attachment_unexpected_kind", case=self.case, seat=seat.number,
                              submission_vblank=target.signature.vblank, expected=self.certified_kinds[0].name,
                              actual=target.kind.name)
                    continue
                region = _region_and_target({"view_projection": target.view_projection}, target.signature,
                                            attempt, exact_ge=True)
                if region is None:
                    pair.emit("arena_attachment_target_unavailable", case=self.case, seat=seat.number,
                              submission_vblank=target.signature.vblank, reason="No projected crop on the local display")
                    continue
                xy, framebuffer = region
                try:
                    sample = self._capture(seat, target, xy, framebuffer, phase)
                except (PPSSPPError, UncertifiableFrame) as error:
                    pair.emit("arena_attachment_probe_rejected", case=self.case, seat=seat.number,
                              submission_vblank=target.signature.vblank, reason=str(error))
                    continue
                if sample is not None:
                    return sample
        return None

    def __call__(self, seat, battle, slot):
        if seat.number != self.observer_seat:
            return None
        held = self._held_client is seat.client
        try:
            now, vblank = seat.reader.sample_us, seat.reader.sample_vblank
            if now is None or vblank is None or now < self.next_sample_us[seat.number]:
                return None
            if self.case == ORIGAMI_CASE and self._remaining_origami_captures == 0:
                return None
            if not held and not self._registered(seat, battle, slot, vblank):
                return None
            if self.case == ORIGAMI_CASE:
                self._remaining_origami_captures -= 1
            self.next_sample_us[seat.number] = now + 350_000
            self.guard.check()
            pair.emit("arena_attachment_probe_started", case=self.case, seat=seat.number, vblank=vblank)
            return self._sample(seat, slot)
        except (PPSSPPError, UncertifiableFrame) as error:
            pair.emit("arena_attachment_probe_unavailable", case=self.case, seat=seat.number, reason=str(error))
            return None
        finally:
            if held:
                self._held_client = None
                seat.client.set_stepping(False)
