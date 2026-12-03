"""Bind ordinary assist render evidence to one seat, actor, and native frame."""

from dataclasses import dataclass
import struct

from fedora_arena_entities import (
    SECONDARY_RENDER_PATHS,
    VisibleSecondaryActor,
    decode_fight_camera,
    decode_secondary_render_candidates,
)
from fedora_arena_render import capture_primitive_trace
from fedora_ge_region_proof import LocalRegionCertificate, NativePrimitiveSignature, UncertifiableFrame, certify_region
from game_state import (
    BattleState, _MODE, _SURVIVAL_DISPATCH, _SURVIVAL_FIGHT, _SURVIVAL_STAGE, _SURVIVAL_TASK, _valid_pointer,
)


_SURVIVAL_ASSIST_PATHS = (
    (_MODE, (), 4), (_SURVIVAL_TASK, (8, 0), 8), (_SURVIVAL_STAGE, (), 2),
)


@dataclass(frozen=True, slots=True)
class OrdinaryAssistTarget:
    seat: int
    slot: int
    team: int
    client_id: int
    address: int
    fighters: tuple[int, int]
    supports: tuple[int, int]
    stage: int
    guest_us: int
    view_projection: tuple[float, ...]
    signature: NativePrimitiveSignature
    ge_state: str
    native_survival: bool = False

    @property
    def render_params(self):
        return {"vblank": self.signature.vblank, "ambientAlpha": self.signature.ambient_alpha,
                "geState": self.ge_state}


@dataclass(frozen=True, slots=True)
class OrdinaryAssistDisplay:
    target: OrdinaryAssistTarget
    vblank: int
    guest_us: int


def _has_context(battle, supports, seat, slot, team, native_survival):
    return (
        battle is not None and battle.active and (
            battle.survival and battle.survival_phase == _SURVIVAL_FIGHT if native_survival else battle.mode == 1
        )
        and all(type(index) is int and index in (0, 1) for index in (seat, slot, team))
        and isinstance(supports, tuple) and len(supports) == 2
        and all(type(support) is int and 0 <= support <= 16 for support in supports)
        and supports[team] > 0
    )


def _read_actor(client, supports, team, vblank, survival=None):
    read = getattr(client, "read_batch", None)
    paths = SECONDARY_RENDER_PATHS + (_SURVIVAL_ASSIST_PATHS if survival is not None else ())
    batch = read(paths) if read is not None else None
    if batch is None or batch[1] != vblank or len(batch[2]) != len(paths):
        return None
    guest_us, _, fields = batch
    if survival is not None:
        if tuple(fields[-3:]) != (
            struct.pack("<HH", 0, survival.mode_flags),
            struct.pack("<II", _SURVIVAL_DISPATCH, _SURVIVAL_FIGHT),
            struct.pack("<H", survival.stage),
        ):
            return None
        fields = fields[:len(SECONDARY_RENDER_PATHS)]
    if tuple(fields[1:3]) != tuple(struct.pack("<H", support) for support in supports):
        return None
    # Role-1 entries precede role-2 entries for both teams in the render batch.
    start = 3 + 8 * team
    pointer, _, model, identity = fields[start:start + 4]
    if (pointer is None or len(pointer) != 4 or model is None or len(model) != 0xA4
            or identity is None or len(identity) != 20):
        return None
    address, = struct.unpack("<I", pointer)
    if (not _valid_pointer(address) or struct.unpack_from("<I", model, 0xA0)[0] != address
            or struct.unpack_from("<4H", identity, 12) != (3 * team + 1, supports[team], team, 1)):
        return None
    return guest_us, fields, address


def capture_ordinary_assist_target(
    client, battle: BattleState, supports: tuple[int, int], *, seat: int, slot: int, team: int,
    expected_vblank: int, native_survival: bool = False,
) -> OrdinaryAssistTarget | None:
    """Capture the ordinary assist's render signature in a paused submission frame."""
    if (type(expected_vblank) is not int or expected_vblank < 0 or type(native_survival) is not bool
            or not _has_context(battle, supports, seat, slot, team, native_survival)):
        return None
    survival = battle if native_survival else None
    source = _read_actor(client, supports, team, expected_vblank, survival)
    if source is None:
        return None
    guest_us, fields, address = source
    candidates = decode_secondary_render_candidates(battle, fields)
    selected = next((entry for entry in candidates
                     if entry.actor.fighter_slot == team and entry.actor.role == 1), None)
    camera = decode_fight_camera(fields[0])
    if selected is None or camera is None or selected.actor_address != address:
        return None
    params = capture_primitive_trace(client, selected.pose_index, vblank=expected_vblank,
                                     alpha_override=selected.alpha_override)
    if params is None:
        return None
    checked = _read_actor(client, supports, team, expected_vblank, survival)
    if checked is None or checked[1:] != source[1:] or (native_survival and checked[0] != guest_us):
        return None
    signature = NativePrimitiveSignature.from_parameters(params)
    if signature.vblank != expected_vblank:
        return None
    return OrdinaryAssistTarget(seat, slot, team, id(client), address, tuple(f.character for f in battle.fighters),
                                supports, battle.stage, guest_us, camera.view_projection, signature, params["geState"],
                                native_survival)


def capture_ordinary_assist_display(
    client, target: OrdinaryAssistTarget, battle: BattleState, supports: tuple[int, int], *,
    seat: int, slot: int, expected_vblank: int,
) -> OrdinaryAssistDisplay | None:
    """Bind the exact display readback to the same match and rostered role-1 object."""
    if (id(client) != target.client_id or not _has_context(battle, supports, seat, slot, target.team,
                                                           target.native_survival)
            or (seat, slot, supports, battle.stage) != (target.seat, target.slot, target.supports, target.stage)
            or tuple(f.character for f in battle.fighters) != target.fighters
            or expected_vblank != target.signature.vblank + 2):
        return None
    snapshot = _read_actor(client, supports, target.team, expected_vblank, battle if target.native_survival else None)
    if snapshot is None or snapshot[2] != target.address or snapshot[0] < target.guest_us:
        return None
    return OrdinaryAssistDisplay(target, expected_vblank, snapshot[0])


def certify_ordinary_assist(
    target: OrdinaryAssistTarget, displayed: OrdinaryAssistDisplay, ge, dump, trace, framebuffer, xy, rgb, *,
    region_side=8,
) -> tuple[VisibleSecondaryActor, LocalRegionCertificate]:
    """Return only the screen evidence produced by this target's exact render trace."""
    if displayed.target is not target or displayed.vblank != target.signature.vblank + 2:
        raise UncertifiableFrame("display capture is not bound to the submitted assist")
    proof = certify_region(ge, dump, trace, target.signature, framebuffer, xy, displayed.vblank, rgb,
                           region_side=region_side)
    actor = VisibleSecondaryActor(target.team, target.supports[target.team], 1, None, proof.visible_pixel_center)
    return actor, proof
