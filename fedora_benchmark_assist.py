"""Observe ordinary assists at a fixed Challenge decision's display frame."""

from base64 import b64decode
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from io import BytesIO

from PIL import Image

from fedora_arena_assist import (
    OrdinaryAssistTarget, capture_ordinary_assist_display, capture_ordinary_assist_target, certify_ordinary_assist,
)
from fedora_arena_entities import SECONDARY_RENDER_PATHS, decode_secondary_render_candidates
from fedora_ge_region_proof import UncertifiableFrame
from fedora_render_capture import RenderedArenaFrame, _EXACT_REGION_SIDE, _FRAME_US, _OneShot, _region_and_target
from fedora_selfplay_policy import DECISION_SECONDS
from game_state import GameStateReader, _SURVIVAL_FIGHT
from ppsspp import PPSSPPClient, PPSSPPError
from survival_bench import _POLICY_CLOCK_TOLERANCE_US, _ROUND_CLOCK_TOLERANCE_US


_CAPTURES_PER_STAGE = 4
_CAPTURE_INTERVAL_US = 350_000
_DISPLAY_LAG = 2
_ALIGN_PHASE_US = 24
_MAX_ALIGN_PHASE_US = 64
_DECISION_US = round(DECISION_SECONDS * 1_000_000)


@dataclass(frozen=True, slots=True)
class _PendingAssist:
    target: OrdinaryAssistTarget
    xy: tuple[int, int]
    framebuffer: int
    trace: _OneShot
    dump: _OneShot
    peers: ExitStack


def _frame_clock(client):
    fields = client.request("gpu.record.frameClock")
    vblank, elapsed = fields.get("vblank"), fields.get("elapsedUs")
    if (type(vblank) is not int or vblank < 0 or type(elapsed) not in (int, float)
            or not 0 <= elapsed <= _FRAME_US or int(elapsed) != elapsed):
        raise PPSSPPError("Invalid paused Vulkan frame clock")
    return vblank, int(elapsed)


def _submission_boundary(now, decision_us, vblank, elapsed):
    frame_start = now - elapsed
    offset = (decision_us - frame_start) // _FRAME_US - _DISPLAY_LAG
    return vblank + offset, frame_start + offset * _FRAME_US + _ALIGN_PHASE_US


class _SurvivalAssistObserver:
    def __init__(self, client, port, supports):
        self.client, self.port, self.supports = client, port, supports
        self.reader = GameStateReader(client)
        self.pid = client.version().get("pid")
        if type(self.pid) is not int or self.pid <= 0:
            raise PPSSPPError("Invalid Vulkan debugger process identity")
        self.pending = None
        self.capture_attempts = 0
        self.capture_rejections = 0
        self.next_capture_us = 0

    def close(self):
        if self.pending is not None:
            self.pending.peers.close()
            self.pending = None
            self.capture_rejections += 1

    def before_guest_advance(self, now, target_us, active_from, battle, advance_to):
        if (self.pending is not None or self.capture_attempts >= _CAPTURES_PER_STAGE or now < self.next_capture_us
                or active_from is None or battle is None or not battle.survival or battle.survival_phase != _SURVIVAL_FIGHT):
            return
        until_decision = _DECISION_US - (now - active_from) % _DECISION_US
        tick = target_us - now
        if not tick < until_decision <= 2 * tick:
            return
        batch = self.client.read_batch(SECONDARY_RENDER_PATHS)
        if batch is None:
            raise PPSSPPError("Rendered arena evaluation requires atomic native actor reads")
        if batch[0] != now:
            return
        candidates = decode_secondary_render_candidates(battle, batch[2])
        teams = tuple(team for team in (1, 0) if any(
            (candidate.actor.role, candidate.actor.fighter_slot, candidate.actor.character)
            == (1, team, self.supports[team])
            for candidate in candidates
        ))
        if not teams:
            return
        vblank, elapsed = _frame_clock(self.client)
        if vblank != batch[1]:
            return
        submission, boundary = _submission_boundary(now, target_us + tick, vblank, elapsed)
        aligned = submission == vblank and elapsed <= _MAX_ALIGN_PHASE_US
        if (not aligned
                and not now + _POLICY_CLOCK_TOLERANCE_US < boundary < target_us - _ROUND_CLOCK_TOLERANCE_US):
            return
        attempt = self.capture_attempts
        self.capture_attempts += 1
        self.next_capture_us = now + _CAPTURE_INTERVAL_US
        stamp = now if aligned else advance_to(boundary)
        self.pending = self._capture_submission(battle, teams, submission, stamp, attempt)
        if self.pending is None:
            self.capture_rejections += 1

    def _capture_submission(self, battle, teams, submission, stamp, attempt):
        measured, phase = _frame_clock(self.client)
        if measured != submission or not 0 <= phase <= _MAX_ALIGN_PHASE_US:
            return None
        current = self.reader.sample(native_survival=True)
        if (current is None or not current.survival or current.survival_phase != _SURVIVAL_FIGHT
                or current.stage != battle.stage or self.reader.sample_us != stamp
                or self.reader.sample_vblank != submission):
            return None
        for team in teams:
            target = capture_ordinary_assist_target(
                self.client, current, self.supports, seat=0, slot=0, team=team,
                expected_vblank=submission, native_survival=True,
            )
            if target is None or target.guest_us != stamp:
                continue
            region = _region_and_target({"view_projection": target.view_projection}, target.signature,
                                        attempt, exact_ge=True)
            if region is not None:
                return self._arm(target, *region)
        return None

    def _arm(self, target, xy, framebuffer):
        vblank = target.signature.vblank
        with ExitStack() as stack:
            trace_peer = stack.enter_context(PPSSPPClient(self.port))
            dump_peer = stack.enter_context(PPSSPPClient(self.port))
            if any(peer.version().get("pid") != self.pid for peer in (trace_peer, dump_peer)):
                raise PPSSPPError("Rendered arena peers belong to another emulator")
            trace_options = dict(
                target.render_params, regionDynamic=True, regionSide=_EXACT_REGION_SIDE,
                regionX=xy[0], regionY=xy[1], regionFramebufferAddress=framebuffer,
            )
            trace = _OneShot(trace_peer, "gpu.record.tracePrimitives", trace_options)
            dump = _OneShot(dump_peer, "gpu.record.dumpMemory",
                            {"exactVBlank": vblank, "exactDisplayVBlank": vblank + _DISPLAY_LAG})
            return _PendingAssist(target, xy, framebuffer, trace, dump, stack.pop_all())

    def observe(self, battle, supports, guest_us, vblank):
        pending = self.pending
        if pending is None:
            return None
        self.pending = None
        with pending.peers:
            submitted = pending.target.signature.vblank
            if supports != self.supports or vblank != submitted + _DISPLAY_LAG:
                self.capture_rejections += 1
                return None
            try:
                return self._certified_display(pending, battle, guest_us, vblank)
            except UncertifiableFrame:
                self.capture_rejections += 1
                return None

    def _certified_display(self, pending, battle, guest_us, vblank):
        target = pending.target
        displayed = capture_ordinary_assist_display(
            self.client, target, battle, self.supports, seat=0, slot=0, expected_vblank=vblank,
        )
        if displayed is None or displayed.guest_us != guest_us:
            raise UncertifiableFrame("The same rostered assist is unavailable at this decision")
        try:
            with Image.open(BytesIO(self.client.screenshot())) as image:
                if image.size != (480, 272):
                    raise UncertifiableFrame("Native arena display size differs from the renderer certificate")
                rgb = image.convert("RGB").tobytes()
        except (OSError, ValueError) as error:
            raise UncertifiableFrame("Cannot decode the exact native arena display") from error
        if capture_ordinary_assist_display(
            self.client, target, battle, self.supports, seat=0, slot=0, expected_vblank=vblank,
        ) != displayed:
            raise UncertifiableFrame("Native assist display changed during screenshot capture")
        trace, dump = pending.trace.take(), dict(pending.dump.take())
        uri = dump.pop("uri", None)
        prefix = "data:application/octet-stream;base64,"
        if not isinstance(uri, str) or not uri.startswith(prefix):
            raise PPSSPPError("Invalid exact GE dump")
        try:
            ge = b64decode(uri[len(prefix):], validate=True)
        except ValueError as error:
            raise PPSSPPError("Invalid exact GE dump bytes") from error
        actor, proof = certify_ordinary_assist(
            target, displayed, ge, dump, trace, pending.framebuffer, pending.xy, rgb, region_side=_EXACT_REGION_SIDE,
        )
        return RenderedArenaFrame(self.client, battle, self.supports, guest_us, vblank, actors=((actor, proof),))


@contextmanager
def survival_assist_observer(client, port, supports):
    observer = _SurvivalAssistObserver(client, port, supports)
    try:
        yield observer
    finally:
        observer.close()
