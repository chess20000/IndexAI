"""Bind registered arena-object draws to their observing client's exact presentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image

from fedora_arena_entities import RegisteredAttachmentReader, decode_fight_camera
from fedora_arena_geometry import capture_attachment_vertex_range, capture_attachment_vertex_ranges
from fedora_arena_policy import ArenaKind, ArenaOwner
from fedora_arena_render import capture_attachment_primitive_trace
from fedora_ge_region_proof import LocalRegionCertificate, NativePrimitiveSignature, UncertifiableFrame, certify_region

if TYPE_CHECKING:
    from game_state import BattleState
    from ppsspp import PPSSPPClient


_SCREEN_SIZE = (480, 272)
_DISPLAY_DELAY = 2
_ATTACHMENT_KINDS = {
    9: ArenaKind.STIYL_RUNE, 18: ArenaKind.ACCELERATOR_DEBRIS, 22: ArenaKind.SISTER_RIFLE_BULLET,
    25: ArenaKind.SISTER_GRENADE, 30: ArenaKind.KUROKO_DART, 33: ArenaKind.TSUCHIMIKADO_ORIGAMI,
}
_ASSET_KINDS = {
    (30, 0x73): ArenaKind.KUROKO_CROSS_DART,
    (33, 0x81): ArenaKind.TSUCHIMIKADO_ORIGAMI_NORTH,
    (33, 0x82): ArenaKind.TSUCHIMIKADO_ORIGAMI_WEST,
    (33, 0x83): ArenaKind.TSUCHIMIKADO_ORIGAMI_SOUTH,
    (33, 0x84): ArenaKind.TSUCHIMIKADO_ORIGAMI_EAST,
}


@dataclass(frozen=True, slots=True)
class AttachmentRenderTarget:
    client: PPSSPPClient = field(repr=False, compare=False)
    emulator_pid: int
    seat: int
    slot: int
    team: int
    kind: ArenaKind
    identity: tuple[int, int, int, int, int]
    fighters: tuple[int, int]
    supports: tuple[int, int]
    stage: int | None
    guest_us: int
    view_projection: tuple[float, ...]
    signature: NativePrimitiveSignature
    _render_parameters: tuple[tuple[str, int | str | bool], ...] = field(repr=False)

    @property
    def render_params(self) -> dict[str, int | str | bool]:
        return dict(self._render_parameters)


@dataclass(frozen=True, slots=True)
class AttachmentDisplay:
    target: AttachmentRenderTarget
    vblank: int
    guest_us: int
    rgb: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class AttachmentScreenReceipt:
    seat: int
    slot: int
    kind: ArenaKind
    owner: ArenaOwner
    pixel_center: tuple[float, float]
    submission_vblank: int
    display_vblank: int
    guest_us: int


def _is_stamp(value):
    return type(value) is int and value >= 0


def _context(battle, supports, seat, slot):
    if (battle is None or not battle.active or battle.mode != 1
            or any(type(index) is not int or index not in (0, 1) for index in (seat, slot))
            or not isinstance(supports, tuple) or len(supports) != 2
            or any(type(support) is not int or not 0 <= support <= 16 for support in supports)):
        return None
    return tuple(fighter.character for fighter in battle.fighters), supports, battle.stage


def _sample_exact(reader, battle, vblank, guest_us):
    sample = reader.sample(battle, expected_vblank=vblank)
    return sample if sample is not None and (sample.vblank, sample.guest_us) == (vblank, guest_us) else None


def capture_attachment_target(
    client: PPSSPPClient, battle: BattleState, supports: tuple[int, int], *, seat: int, slot: int, team: int,
    native_kind: int, expected_vblank: int, expected_guest_us: int, mesh_rank: int = 0,
) -> AttachmentRenderTarget | None:
    """Read a registered attachment and its VADDR/pose constraints in one paused frame."""
    context = _context(battle, supports, seat, slot)
    if (context is None or type(team) is not int or team not in (0, 1) or type(native_kind) is not int
            or native_kind not in _ATTACHMENT_KINDS or not _is_stamp(expected_vblank)
            or not _is_stamp(expected_guest_us) or not _is_stamp(mesh_rank)):
        return None
    emulator_pid = client.version().get("pid")
    if type(emulator_pid) is not int or emulator_pid <= 0:
        return None
    fighters, _, stage = context
    reader = RegisteredAttachmentReader(client)
    source = _sample_exact(reader, battle, expected_vblank, expected_guest_us)
    camera = decode_fight_camera(source.camera_raw) if source is not None else None
    if camera is None:
        return None
    for candidate in source.candidates:
        if candidate.native_kind != native_kind or candidate.fighter_slot != team or candidate.owner_role not in (0, 1, 2):
            continue
        owner = supports[team] if candidate.owner_role == 1 else fighters[team]
        if candidate.owner_character != owner:
            continue
        if native_kind in (9, 22):
            geometry = (capture_attachment_vertex_range(client, candidate, expected_vblank=expected_vblank)
                        if mesh_rank == 0 else None)
        else:
            meshes = capture_attachment_vertex_ranges(client, candidate, expected_vblank=expected_vblank)
            ranked = sorted(meshes, key=lambda mesh: (-((mesh.end - mesh.start) // mesh.step), mesh.start))
            geometry = ranked[mesh_rank] if mesh_rank < len(ranked) else None
        if geometry is None:
            continue
        params = capture_attachment_primitive_trace(client, candidate, geometry, vblank=expected_vblank,
                                                    allow_non_blended=(native_kind != 22))
        if params is None:
            continue
        signature = NativePrimitiveSignature.from_parameters(params)
        if signature.vertex_range != (geometry.start, geometry.end, geometry.step) or signature.vblank != expected_vblank:
            return None
        if _sample_exact(reader, battle, expected_vblank, expected_guest_us) != source:
            return None
        kind = _ASSET_KINDS.get((native_kind, candidate.family), _ATTACHMENT_KINDS[native_kind])
        return AttachmentRenderTarget(client, emulator_pid, seat, slot, team, kind,
                                      candidate.identity, fighters, supports, stage, expected_guest_us,
                                      camera.view_projection, signature, tuple(params.items()))
    return None


def capture_attachment_display(
    client: PPSSPPClient, target: AttachmentRenderTarget, battle: BattleState, supports: tuple[int, int], *,
    seat: int, slot: int, expected_vblank: int, expected_guest_us: int,
) -> AttachmentDisplay | None:
    """Read the exact lagged display; a submitted projectile may already have despawned."""
    context = _context(battle, supports, seat, slot)
    if (client is not target.client or (seat, slot) != (target.seat, target.slot)
            or context != (target.fighters, target.supports, target.stage)
            or not _is_stamp(expected_vblank) or expected_vblank != target.signature.vblank + _DISPLAY_DELAY
            or not _is_stamp(expected_guest_us) or expected_guest_us <= target.guest_us
            or client.version().get("pid") != target.emulator_pid):
        return None
    reader = RegisteredAttachmentReader(client)
    before = _sample_exact(reader, battle, expected_vblank, expected_guest_us)
    if before is None:
        return None
    try:
        with Image.open(BytesIO(client.screenshot())) as image:
            if image.size != _SCREEN_SIZE:
                return None
            rgb = image.convert("RGB").tobytes()
    except (OSError, ValueError):
        return None
    if _sample_exact(reader, battle, expected_vblank, expected_guest_us) != before:
        return None
    return AttachmentDisplay(target, expected_vblank, expected_guest_us, rgb)


def certify_attachment(
    target: AttachmentRenderTarget, displayed: AttachmentDisplay, ge, dump, trace, framebuffer, xy, *,
    trace_pid: int, dump_pid: int, region_side: int = 8,
) -> tuple[AttachmentScreenReceipt, LocalRegionCertificate]:
    """Certify ticketed GE results whose peer PIDs were verified before arming."""
    submitted = target.signature.vblank
    if (displayed.target is not target or displayed.vblank != submitted + _DISPLAY_DELAY
            or displayed.guest_us <= target.guest_us or target.signature.vertex_range is None
            or any(type(pid) is not int or pid != target.emulator_pid for pid in (trace_pid, dump_pid))
            or dump.get("recordingCompletedVBlank") != displayed.vblank):
        raise UncertifiableFrame("attachment display or GE peers are not bound to the submitted frame")
    proof = certify_region(ge, dump, trace, target.signature, framebuffer, xy, displayed.vblank, displayed.rgb,
                           region_side=region_side)
    owner = ArenaOwner.SELF if target.team == target.slot else ArenaOwner.OPPONENT
    receipt = AttachmentScreenReceipt(target.seat, target.slot, target.kind, owner, proof.visible_pixel_center,
                                      submitted, displayed.vblank, displayed.guest_us)
    return receipt, proof
