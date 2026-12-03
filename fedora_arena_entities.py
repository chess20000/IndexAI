"""Decode fight-camera, secondary-actor, and registered render candidates."""

from dataclasses import dataclass, replace
from math import isclose, isfinite
import struct
from typing import TYPE_CHECKING, Callable

from game_state import (
    BattleState, _BATTLE_CONTROL, _BATTLE_SIGNATURE, _BATTLE_SIGNATURE_ADDRESS, _BATTLE_TABLE,
    _MODE, _SUPPORT_ID_OFFSETS, _SURVIVAL_DISPATCH, _SURVIVAL_FIGHT, _SURVIVAL_TASK, _valid_pointer,
)

if TYPE_CHECKING:
    from fedora_arena_assist import OrdinaryAssistDisplay
    from fedora_arena_reader import ArenaObservation
    from fedora_ge_region_proof import LocalRegionCertificate


CAMERA_PATH = (0x08A64700, (), 0xC0)
_SISTER = 6
_AUXILIARY_ROLE = 2
_CLONE_CHARACTERS = frozenset({3, _SISTER})
_CLONE_OFFSETS = (0x150C, 0x3480)
_CLONE_NATIVE_SLOTS = (2, 5)
_SECONDARY_NATIVE_SLOTS = (1, 2, 4, 5)
_HIDDEN_MODEL = 0x1
_DRAW_MODEL = 0x3000
_MODEL_SIZE = 0xA4
_OWNER_STRIDE = 0xA7C
_OWNER_POINTER_OFFSET = 0x14
_OWNER_COUNT = 6
_NATIVE_DETAIL_FRAME_GAP = 3
_ENTRY = struct.Struct("<HHIII")
_DIRECTORY_SIZE = _ENTRY.size * 32
_OWNER_SPAN_SIZE = (_OWNER_COUNT - 1) * _OWNER_STRIDE + 8 + _DIRECTORY_SIZE
_OWNER_SPAN_PATH = (_BATTLE_TABLE, (_OWNER_POINTER_OFFSET,), _OWNER_SPAN_SIZE)
_ATTACHMENT_SCRIPT_UPDATE = 0x0881C780
_ATTACHMENT_SCRIPT_TICK_OFFSET = 0x08
_OWNER_IDENTITIES = tuple(
    (_BATTLE_TABLE, (_OWNER_POINTER_OFFSET + slot * _OWNER_STRIDE, 0x1C, 0x424), 8)
    for slot in range(_OWNER_COUNT)
)
# The registry writer and model table lookup are native ULJS00329 instructions.
REGISTERED_ATTACHMENT_SIGNATURES = (
    (_BATTLE_SIGNATURE_ADDRESS, _BATTLE_SIGNATURE),
    (0x08847D5C, bytes.fromhex("04 00 34 ae 08 00 42 8c 0c 00 72 a6 0c 00 22 ae")),
    (0x0881D5D8, bytes.fromhex("a4 08 10 3c 18 00 bf af 0c 00 b3 af 08 00 b2 af")),
)


@dataclass(frozen=True, slots=True)
class _AttachmentType:
    character: int
    slots: range
    tag_prefix: int | None
    assets: dict[int, bytes]


# The native registration writer selects an owner slot, an inclusive registry
# slot range and an object kind. Its constructor then chooses a PSC6 family.
# Some callers supply the tag prefix at runtime; these are checked by the
# remaining fields and by an unchanged registration across the atomic reads.
# Registration identifies a candidate and carries no visibility guarantee.
_ATTACHMENT_TYPES = {
    1: _AttachmentType(2, range(2), 0x4D455300, {0x4D: b"EF02_HOLD_M00"}),
    2: _AttachmentType(2, range(2, 5), 0x4D534800, {0x42: b"EF02_SHIELD_M00"}),
    3: _AttachmentType(2, range(5, 9), 0x4D415200, {0x43: b"EF02_ARROW_M00"}),
    4: _AttachmentType(2, range(9, 13), 0x4D535000, {0x44: b"EF02_SPEAR_M00"}),
    5: _AttachmentType(2, range(13, 15), 0x4D454600, {0x46: b"EF02_ELECTCORN_M00"}),
    6: _AttachmentType(2, range(15, 17), 0x4D454300, {0x47: b"EF02_ELECTCIRCLE_M00"}),
    7: _AttachmentType(2, range(17, 19), 0x4D495200, {0x4C: b"EF02_SAND_M00"}),
    8: _AttachmentType(2, range(19, 22), 0x4D524700, {0x48: b"EF02_RAILGUN_M00"}),
    9: _AttachmentType(3, range(7), 0x53434400, {0x51: b"EF03_CARD_M00"}),
    10: _AttachmentType(3, range(7, 9), 0x53465300, {0x50: b"EF03_PRIMITIVE_M00"}),
    11: _AttachmentType(3, range(9, 11), None, {0x4F: b"EF03_SWORD_M00"}),
    12: _AttachmentType(3, range(11, 13), None, {0x54: b"EF03_CROSS_M00"}),
    13: _AttachmentType(3, range(13, 16), 0x53454400, {0x53: b"EF03_MAELSTROM_M00"}),
    14: _AttachmentType(3, range(16, 19), 0x53494E00, {0x52: b"EF03_INNOCENT_M00"}),
    15: _AttachmentType(4, range(3), None, {0x56: b"EF04_NANASEN_M00"}),
    16: _AttachmentType(4, range(3, 6), 0x4B464900, {0x58: b"EF04_FIRE_00"}),
    17: _AttachmentType(4, range(6, 10), None, {0x59: b"EF04_ICE_00"}),
    18: _AttachmentType(5, range(3), 0x41535400, {0x60: b"EF05_SHOOT_M00"}),
    19: _AttachmentType(5, range(3, 6), 0x41424C00, {0x61: b"EF05_SONICBOOM_M00"}),
    20: _AttachmentType(5, range(6, 9), 0x41514100, {0x64: b"EF05_QUAKE_M00"}),
    21: _AttachmentType(5, range(9, 15), 0x41504C00, {0x62: b"EF05_PLASMA_M00"}),
    22: _AttachmentType(_SISTER, range(9), 0x4D534D00, {0x68: b"EF06_BULLET_M00"}),
    23: _AttachmentType(_SISTER, range(9, 11), None, {0x6D: b"EF06_SPEAR_M00"}),
    24: _AttachmentType(_SISTER, range(11, 13), 0x4D454C00, {0x69: b"EF06_ELECTRIC_M00"}),
    25: _AttachmentType(_SISTER, range(13, 19), 0x4D475200, {0x6A: b"EF06_GRENADE_M00"}),
    26: _AttachmentType(_SISTER, range(19, 21), 0x4D534E00, {0x6C: b"EF06_SNIPE_M00"}),
    27: _AttachmentType(_SISTER, range(21, 23), 0x4D495300, {0x6B: b"EF06_HOLD_M00"}),
    28: _AttachmentType(_SISTER, range(23, 29), 0x4D464200, {0x70: b"EF06_FULLBOOST_M00"}),
    29: _AttachmentType(_SISTER, range(29, 31), 0x4D424300, {0x23: b"WP06_MISA_1_CAT"}),
    30: _AttachmentType(7, range(4), None, {0x72: b"EF07_DART_M00", 0x73: b"EF07_DART_M01"}),
    31: _AttachmentType(8, range(3), 0x54474E00, {0x7E: b"EF08_BULLET_M00"}),
    32: _AttachmentType(8, range(3, 6), 0x54424C00, {0x86: b"EF08_BLACK_M00"}),
    33: _AttachmentType(8, range(6, 10), 0x544F5200, {
        0x81: b"EF08_ORIGAMI_M00", 0x82: b"EF08_ORIGAMI_M01",
        0x83: b"EF08_ORIGAMI_M02", 0x84: b"EF08_ORIGAMI_M03",
    }),
    34: _AttachmentType(8, range(10, 13), 0x54484B00, {0x80: b"EF08_HAKKE_M00"}),
    35: _AttachmentType(9, range(1), 0x53534100, {0x8B: b"EF09_SAW_M00"}),
    36: _AttachmentType(9, range(1, 2), 0x53484D00, {0x89: b"EF09_HAMMER_M00"}),
    37: _AttachmentType(9, range(2, 3), 0x53564100, {0x8C: b"EF09_VAR_M00"}),
    38: _AttachmentType(9, range(3, 4), 0x53504C00, {0x8A: b"EF09_PLIERS_M00"}),
    39: _AttachmentType(9, range(4, 8), None, {0x8D: b"EF09_WATERPILLAR_M00"}),
    40: _AttachmentType(9, range(8, 12), None, {0x8E: b"EF09_WATERPILLAR_M01"}),
    41: _AttachmentType(9, range(12, 18), None, {0x8F: b"EF09_WATERPILLAR_M02"}),
    42: _AttachmentType(9, range(18, 20), 0x53575600, {0x91: b"EF09_WAVE_M00"}),
    43: _AttachmentType(9, range(20, 22), 0x53574600, {0x90: b"EF09_WATERFALL_M00"}),
    44: _AttachmentType(9, range(22, 28), 0x53494300, {0x93: b"EF09_ICEPILLAR_M00"}),
    45: _AttachmentType(9, range(28, 30), 0x53574700, {0x92: b"EF09_WATERWING_M00"}),
    46: _AttachmentType(10, range(13), 0x4F465300, {0x9A: b"EF10_SHOOT_FIRE_M00"}),
    47: _AttachmentType(10, range(13), 0x4F575300, {0x9B: b"EF10_SHOOT_WATER_M00"}),
    48: _AttachmentType(10, range(13), None, {0x9C: b"EF10_SHOOT_SOIL_M00"}),
    49: _AttachmentType(10, range(13), 0x4F575300, {0x9D: b"EF10_SHOOT_WIND_M00"}),
    50: _AttachmentType(10, range(23, 27), 0x4F545200, {0x9E: b"EF10_TRAPSET_M00"}),
    51: _AttachmentType(10, range(13, 23), 0x4F465400, {0x9F: b"EF10_TRAPRUN_FIRE_M00"}),
    52: _AttachmentType(10, range(13, 23), 0x4F575400, {0xA0: b"EF10_TRAPRUN_WATER_M00"}),
    53: _AttachmentType(10, range(13, 23), 0x4F535400, {0xA1: b"EF10_TRAPRUN_SOIL_M00"}),
    54: _AttachmentType(10, range(13, 23), 0x4F575400, {0xA2: b"EF10_TRAPRUN_WIND_M00"}),
    55: _AttachmentType(10, range(27, 29), 0x4F4D5300, {0xA3: b"EF10_LIGHT_M00"}),
    56: _AttachmentType(11, range(2), 0x49575400, {0xAA: b"EF11_WATERMAGIC_M00"}),
    57: _AttachmentType(11, range(2, 6), None, {0xA9: b"EF11_WINDMAGIC_M00"}),
    58: _AttachmentType(11, range(6, 8), None, {0xAB: b"EF11_SHICHIKYO_M00"}),
    59: _AttachmentType(12, range(4), 0x4B425200, {0xB4: b"EF12_FEATHER_TRAP_M00"}),
    60: _AttachmentType(12, range(4, 10), 0x4B475200, {0xB5: b"EF12_FEATHER_SHOOT_M00"}),
    61: _AttachmentType(12, range(10, 12), 0x4B435000, {0xB6: b"EF12_CARPET_M00"}),
    62: _AttachmentType(12, range(12, 14), 0x4B434700, {0xB7: b"EF12_FLAPPING_M00"}),
    63: _AttachmentType(12, range(14, 16), None, {0xB8: b"EF12_COCOON_M00"}),
    64: _AttachmentType(12, range(16, 18), 0x4B535000, {0xB9: b"EF12_STREAM_M00"}),
    65: _AttachmentType(13, range(2), 0x41535000, {0xC1: b"EF13_ICEJAVELINE_M00"}),
    66: _AttachmentType(13, range(2, 11), 0x41545200, {0xC3: b"EF13_WTAIL_M00"}),
    67: _AttachmentType(13, range(11, 13), 0x41484D00, {0xC2: b"EF13_WHAMMER_M00"}),
    68: _AttachmentType(13, range(13, 15), 0x41444D00, {0xC4: b"EF13_WDOME_M00"}),
    69: _AttachmentType(14, range(12), 0x4D4C5300, {0xCB: b"EF14_RASER_SINGLE_M01"}),
    70: _AttachmentType(14, range(12, 22), 0x4D534C00, {0xC7: b"EF14_SILLICON_M00"}),
    71: _AttachmentType(14, range(22, 24), 0x4D534400, {0xCA: b"EF14_SHIELD_M00"}),
    72: _AttachmentType(14, range(24, 28), 0x4D444600, {0xC6: b"EF14_DIFFUSE_M00"}),
    73: _AttachmentType(14, range(28, 30), 0x4D4C4700, {0xC8: b"EF14_RASER_BOLD_M00"}),
    74: _AttachmentType(15, range(2), 0x49435400, {0x22: b"WP15_INDX_1_CAT"}),
    75: _AttachmentType(16, range(2), 0x4C544300, {0xCC: b"EF16_CHARGE_M00"}),
    76: _AttachmentType(16, range(2, 4), 0x4C484C00, {0xCD: b"EF16_CATCH_M00"}),
    77: _AttachmentType(16, range(4, 6), 0x4C434C00, {0xCE: b"EF16_SURROUND_M00"}),
}

SECONDARY_ACTOR_PATHS = (CAMERA_PATH, *(path for offset in _CLONE_OFFSETS for path in (
    (_BATTLE_TABLE, (offset, 0x0C, 8), 20),
    (_BATTLE_TABLE, (offset, 0x10, 0), _MODEL_SIZE),
    (_BATTLE_TABLE, (offset, 0x1C, 0x418), 20),
)))
SECONDARY_RENDER_PATHS = (
    CAMERA_PATH,
    *((_BATTLE_TABLE, (offset,), 2) for offset in _SUPPORT_ID_OFFSETS),
    *(path for slot in _SECONDARY_NATIVE_SLOTS
      for offset in (_OWNER_POINTER_OFFSET + slot * _OWNER_STRIDE,)
      for path in (
          (_BATTLE_TABLE, (offset,), 4),
          (_BATTLE_TABLE, (offset, 0x0C, 8), 20),
          (_BATTLE_TABLE, (offset, 0x10, 0), _MODEL_SIZE),
          (_BATTLE_TABLE, (offset, 0x1C, 0x418), 20),
      )),
)
SECONDARY_ACTOR_SIGNATURES = (
    (0x0891BD38, bytes.fromhex(
        "a6 08 04 3c 95 12 25 0e 40 47 84 24 4a 12 25 0e "
        "21 20 00 00 a6 08 04 3c 95 12 25 0e 00 47 84 24",
    )),
    (0x0892609C, bytes.fromhex("40 47 24 26 00 47 c5 26 80 47 44 26 81 4b 25 0e 40 47 26 26")),
    (0x0888C688, bytes.fromhex(
        "02 00 62 94 04 00 02 7c 02 00 62 a4 0c 00 86 8c "
        "1c 09 02 8e 08 00 c3 8c 04 42 02 7c 1c 09 02 ae 04 21 03 7c",
    )),
    (0x0885EBF4, bytes.fromhex("13 00 80 50 80 34 44 8c 1c 00 85 8c 14 00 46 8c")),
    (0x0884118C, bytes.fromhex("10 00 87 8c 04 00 02 24 00 00 a6 ac 73 00 e2 a0")),
    (0x08916408, bytes.fromhex("24 00 82 8c 70 00 87 84 21 50 a0 00 04 00 48 90")),
    (0x08921E24, bytes.fromhex("a6 08 14 3c 6c 02 62 a2 80 46 83 26 5c 00 62 8c")),
)


@dataclass(frozen=True, slots=True)
class NativeFightCamera:
    view_projection: tuple[float, ...]

    def clip(self, position: tuple[float, float, float]) -> tuple[float, float, float, float]:
        x, y, z = position
        matrix = self.view_projection
        return tuple(matrix[row] * x + matrix[4 + row] * y + matrix[8 + row] * z + matrix[12 + row]
                     for row in range(4))

    def includes(self, position: tuple[float, float, float]) -> bool:
        x, y, z, w = self.clip(position)
        return all(map(isfinite, (x, y, z, w))) and w > 0 and all(-w < value < w for value in (x, y, z))


def decode_fight_camera(raw: bytes | None) -> NativeFightCamera | None:
    """Accept the active perspective camera only when all three matrices agree."""
    if raw is None or len(raw) != CAMERA_PATH[-1]:
        return None
    values = struct.unpack("<48f", raw)
    if not all(isfinite(value) for value in values):
        return None
    projection, view, rendered = values[:16], values[16:32], values[32:]
    if not (projection[0] > 0 and projection[5] > 0 and projection[11] == -1 and projection[15] == 0
            and view[3::4] == (0, 0, 0, 1)):
        return None
    for column in range(4):
        for row in range(4):
            index = 4 * column + row
            expected = sum(projection[4 * k + row] * view[4 * column + k] for k in range(4))
            if not isclose(rendered[index], expected, rel_tol=1e-5, abs_tol=2e-6):
                return None
    return NativeFightCamera(rendered)


@dataclass(frozen=True, slots=True)
class VisibleSecondaryActor:
    fighter_slot: int
    character: int
    role: int
    position: tuple[float, float, float] | None
    screen_position: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ArenaVisibilitySample:
    """A private seat's battle snapshot and positive presentation evidence."""

    seat: int
    slot: int
    battle: BattleState
    guest_us: int
    display_vblank: int
    actor: VisibleSecondaryActor
    proof: "LocalRegionCertificate"
    public: "ArenaObservation | None"
    assist_display: "OrdinaryAssistDisplay | None" = None

    def matches(self, seat: int, slot: int, battle: BattleState, guest_us: int, vblank: int,
                *, client=None, supports: tuple[int, int] | None = None) -> bool:
        fighters = tuple(fighter.character for fighter in battle.fighters)
        return (
            (self.seat, self.slot) == (seat, slot)
            and battle.active and self.battle.active and self.battle.mode == battle.mode == 1
            and self.battle.stage == battle.stage
            and 0 <= self.guest_us - guest_us <= 500_000
            and 0 <= self.display_vblank - vblank <= 24
            and self.display_vblank == self.proof.display_vblank
            and 0 <= self.display_vblank - self.proof.submission_vblank <= 3
            and self.proof.surviving_rgb_pixels > 0
            and (self.public is None or self.public.vblank == self.display_vblank)
            and fighters == tuple(fighter.character for fighter in self.battle.fighters)
            and self.actor.fighter_slot in (0, 1)
            and self.actor.position is None
            and (self.actor.screen_position is None or self.actor.screen_position == self.proof.visible_pixel_center)
            and self._matches_actor(fighters, client, supports)
        )

    def _matches_actor(self, fighters, client, supports):
        actor, display = self.actor, self.assist_display
        if actor.role == _AUXILIARY_ROLE:
            return display is None and actor.character == fighters[actor.fighter_slot] == _SISTER
        if actor.role != 1 or display is None or client is None or actor.screen_position is None:
            return False
        target = display.target
        return (
            (target.seat, target.slot, target.team) == (self.seat, self.slot, actor.fighter_slot)
            and target.client_id == id(client) and target.supports == supports
            and target.stage == self.battle.stage and target.fighters == fighters
            and actor.character == target.supports[actor.fighter_slot]
            and target.signature.vblank == self.proof.submission_vblank
            and display.vblank == self.display_vblank == self.proof.submission_vblank + 2
            and target.guest_us <= self.guest_us == display.guest_us
        )


@dataclass(frozen=True, slots=True)
class WorldObjectCandidate:
    """An attachment with a verified owner and native render model."""

    fighter_slot: int
    native_kind: int
    address: int
    generation: int
    model: int
    position: tuple[float, float, float]
    owner_character: int | None = None
    owner_slot: int | None = None
    owner_role: int | None = None
    registry_slot: int | None = None
    registration_tag: int | None = None
    family: int | None = None
    asset: str | None = None
    descriptor: int | None = None
    texture_table: int | None = None
    model_local_setup: int | None = None
    pose_index: int | None = None
    alpha_override: int | None = None
    model_flags: int | None = None
    native_state_ticks: int | None = None

    @property
    def identity(self) -> tuple[int, int, int, int, int]:
        return self.fighter_slot, self.native_kind, self.address, self.generation, self.model


@dataclass(frozen=True, slots=True)
class DisplayedWorldWitness:
    """Positive pixel evidence from this client's actual presentation."""

    identity: tuple[int, int, int, int, int]
    submission_vblank: int
    display_vblank: int
    position_visible: bool


@dataclass(frozen=True, slots=True)
class VisibleWorldObject:
    identity: tuple[int, int, int, int, int]
    position: tuple[float, float, float] | None
    guest_us: int | None
    family: int | None = None
    native_active: bool = False


@dataclass(frozen=True, slots=True)
class WorldObservationFrame:
    submission_vblank: int
    candidates: tuple[WorldObjectCandidate, ...]
    witnesses: tuple[DisplayedWorldWitness, ...]
    guest_us: int | None = None


@dataclass(frozen=True, slots=True)
class RegisteredAttachmentSample:
    """One guest snapshot of candidate objects and the local camera."""

    vblank: int
    guest_us: int
    candidates: tuple[WorldObjectCandidate, ...]
    camera_raw: bytes | None


@dataclass(frozen=True, slots=True)
class _Registration:
    owner_slot: int
    owner_address: int
    owner_character: int
    slot: int
    kind: int
    tag: int
    address: int
    generation: int

    def detail_paths(self):
        return (
            (self.address, (), 0x14),
            (self.address + 0x0C, (0x10,), 12),
            (self.address + 0x10, (0,), _MODEL_SIZE),
            (self.address + 0x10, (0x24, 0), 0x48),
            (self.address + 0x10, (0x24, 0x44, 0), 32),
        )

    def native_paths(self):
        return (
            (self.address, (), 0x20),
            (self.address + 0x0C, (0x10,), 12),
            (self.address + 0x1C, (0,), 0x10),
        )


def _attachment_context(battle: BattleState, fields, *, with_camera=True):
    battle_raw, mode_raw, phase, directory, *identities = fields
    camera = identities.pop(0) if with_camera else None
    if (battle_raw is None or not _valid_pointer(int.from_bytes(battle_raw, "little"))
            or mode_raw is None or struct.unpack("<HH", mode_raw) != (battle.mode, battle.mode_flags)
            or phase is None or directory is None or len(directory) != _OWNER_SPAN_SIZE):
        return None
    if battle.mode == 1:
        if int.from_bytes(phase, "little") != 2:
            return None
    elif struct.unpack("<II", phase) != (_SURVIVAL_DISPATCH, _SURVIVAL_FIGHT):
        return None

    supports = tuple(struct.unpack_from("<H", directory, offset - _OWNER_POINTER_OFFSET)[0]
                     for offset in _SUPPORT_ID_OFFSETS)
    registrations = []
    for owner_slot, raw in enumerate(identities):
        seat, role = divmod(owner_slot, 3)
        first = owner_slot * _OWNER_STRIDE
        owner_address = struct.unpack_from("<I", directory, first)[0]
        character = supports[seat] if role == 1 else battle.fighters[seat].character
        if role == _AUXILIARY_ROLE and character not in _CLONE_CHARACTERS:
            continue
        valid_owner = (
            raw is not None and len(raw) == 8 and _valid_pointer(owner_address)
            and 1 <= character <= 16 and struct.unpack("<4H", raw) == (owner_slot, character, seat, role)
        )
        if not valid_owner:
            if role == 0:
                return None
            continue
        start = first + 8
        entries = _ENTRY.iter_unpack(directory[start:start + _DIRECTORY_SIZE])
        for index, (slot, kind, tag, address, generation) in enumerate(entries):
            spec = _ATTACHMENT_TYPES.get(kind)
            if (slot != index or spec is None or character != spec.character or slot not in spec.slots
                    or not _attachment_tag_matches(tag, spec) or not _valid_pointer(address) or generation == 0):
                continue
            registrations.append(_Registration(owner_slot, owner_address, character,
                                               slot, kind, tag, address, generation))
    return battle_raw, camera, tuple(registrations)


def _attachment_tag_matches(tag: int, spec: _AttachmentType) -> bool:
    return spec.tag_prefix is None or (tag & 0xFFFFFF00) == spec.tag_prefix


def _attachment_candidate(registration: _Registration, fields) -> WorldObjectCandidate | None:
    header, position_raw, model, descriptor, asset_raw = fields
    if header is None or position_raw is None or model is None or descriptor is None or asset_raw is None:
        return None
    family = struct.unpack_from("<H", header)[0]
    generation, transform_address, model_address = struct.unpack_from("<3I", header, 8)
    descriptor_address = struct.unpack_from("<I", model, 0x24)[0]
    name_address = struct.unpack_from("<I", descriptor, 0x44)[0]
    asset = asset_raw.split(b"\x00", 1)[0]
    spec = _ATTACHMENT_TYPES[registration.kind]
    if (generation != registration.generation or spec.assets.get(family) != asset
            or descriptor[:4] != b"PSC6"
            or not all(map(_valid_pointer, (transform_address, model_address, descriptor_address, name_address)))):
        return None
    position = struct.unpack("<3f", position_raw)
    if not all(isfinite(value) and abs(value) < 1e6 for value in position):
        return None
    return WorldObjectCandidate(
        registration.owner_slot // 3, registration.kind, registration.address, generation, model_address,
        position, owner_character=registration.owner_character, owner_slot=registration.owner_slot,
        owner_role=registration.owner_slot % 3, registry_slot=registration.slot, registration_tag=registration.tag,
        family=family, asset=asset.decode("ascii"), descriptor=descriptor_address,
        texture_table=struct.unpack_from("<I", model, 0x88)[0],
        model_local_setup=struct.unpack_from("<I", model, 0x38)[0],
        pose_index=struct.unpack_from("<h", model, 0x70)[0], alpha_override=model[0x73],
        model_flags=struct.unpack_from("<H", model, 2)[0],
    )


def _native_attachment_candidate(registration: _Registration, fields) -> WorldObjectCandidate | None:
    header, position_raw, script = fields
    if header is None or len(header) != 0x20 or position_raw is None or len(position_raw) != 12:
        return None
    family, = struct.unpack_from("<H", header)
    generation, transform, model, update, _, state = struct.unpack_from("<6I", header, 8)
    spec = _ATTACHMENT_TYPES[registration.kind]
    asset = spec.assets.get(family)
    if (generation != registration.generation or not _valid_pointer(transform)
            or not _valid_pointer(state) or update != _ATTACHMENT_SCRIPT_UPDATE or asset is None
            or script is None or len(script) != 0x10):
        return None
    # The native script dispatcher increments this counter after executing its
    # first update. A freshly allocated registration can still have zero ticks.
    script_table, = struct.unpack_from("<I", script)
    ticks, = struct.unpack_from("<I", script, _ATTACHMENT_SCRIPT_TICK_OFFSET)
    position = struct.unpack("<3f", position_raw)
    if not _valid_pointer(script_table) or ticks == 0 or not all(isfinite(v) and abs(v) < 1e6 for v in position):
        return None
    return WorldObjectCandidate(
        registration.owner_slot // 3, registration.kind, registration.address, generation,
        model if _valid_pointer(model) else 0, position, owner_character=registration.owner_character,
        owner_slot=registration.owner_slot, owner_role=registration.owner_slot % 3,
        registry_slot=registration.slot, registration_tag=registration.tag, family=family,
        asset=asset.decode("ascii"), native_state_ticks=ticks,
    )


class RegisteredAttachmentReader:
    """Opt-in candidate discovery using the debugger's atomic guest reads."""

    def __init__(self, client):
        self._read_batch = getattr(client, "read_batch", None)
        self._signature_ok = None

    def sample(self, battle: BattleState, *, expected_vblank: int | None = None, native_only: bool = False
               ) -> RegisteredAttachmentSample | None:
        """Return a coherent candidate sample, optionally without graphics fields."""
        if self._read_batch is None or self._signature_ok is False or not battle.active:
            return None
        if battle.mode == 1:
            phase_path = (_BATTLE_CONTROL, (0x102A4,), 2)
        elif battle.survival:
            phase_path = (_SURVIVAL_TASK, (8, 0), 8)
        else:
            return None
        context_paths = (
            (_BATTLE_TABLE, (), 4), (_MODE, (), 4), phase_path, _OWNER_SPAN_PATH,
            *(() if native_only else (CAMERA_PATH,)), *_OWNER_IDENTITIES,
        )
        signatures = REGISTERED_ATTACHMENT_SIGNATURES if self._signature_ok is None else ()
        paths = (*context_paths, *((address, (), len(code)) for address, code in signatures))
        batch = self._read_batch(paths)
        if batch is None:
            return None
        guest_us, vblank, fields = batch
        if expected_vblank is not None and expected_vblank != vblank:
            return None
        if signatures:
            self._signature_ok = all(
                found == code for found, (_, code) in zip(fields[len(context_paths):], signatures, strict=True)
            )
            if not self._signature_ok:
                return None
        discovery = _attachment_context(battle, fields[:len(context_paths)], with_camera=not native_only)
        if discovery is None:
            return None
        battle_pointer, camera, registrations = discovery

        # The debugger supports 32 read ranges per transaction. Multiple chunks
        # can contribute to one sample only when the guest clock has not advanced.
        object_paths = _Registration.native_paths if native_only else _Registration.detail_paths
        decode_object = _native_attachment_candidate if native_only else _attachment_candidate
        per_object = 3 if native_only else 5
        batch_size = (32 - len(context_paths)) // per_object
        candidates = []
        detail_timestamp = None
        detail_vblank = vblank
        for start in range(0, len(registrations), batch_size):
            chunk = registrations[start:start + batch_size]
            batch = self._read_batch((*context_paths, *(path for item in chunk for path in object_paths(item))))
            if batch is None:
                return None
            sampled_us, sampled_vblank, fields = batch
            if native_only:
                if not 0 <= sampled_vblank - vblank <= _NATIVE_DETAIL_FRAME_GAP:
                    return None
            elif sampled_vblank != vblank or (detail_timestamp is not None and detail_timestamp != sampled_us):
                return None
            detail_timestamp = sampled_us
            detail_vblank = sampled_vblank
            current = _attachment_context(battle, fields[:len(context_paths)], with_camera=not native_only)
            if current is None or current[0] != battle_pointer or current[2] != registrations:
                return None
            camera = current[1]
            details = fields[len(context_paths):]
            for index, registration in enumerate(chunk):
                item = decode_object(registration, details[index * per_object:(index + 1) * per_object])
                if item is not None:
                    candidates.append(item)
        return RegisteredAttachmentSample(detail_vblank, detail_timestamp if detail_timestamp is not None else guest_us,
                                          tuple(candidates), camera)


def decode_native_world_objects(
    battle: BattleState, sample: RegisteredAttachmentSample | None,
) -> tuple[VisibleWorldObject, ...]:
    """Expose started native attachments and their positions without claiming visibility."""
    if not battle.active or sample is None:
        return ()
    active = {}
    for candidate in sample.candidates:
        spec = _ATTACHMENT_TYPES.get(candidate.native_kind)
        if (candidate.fighter_slot not in (0, 1) or candidate.owner_slot is None
                or candidate.generation <= 0 or not _valid_pointer(candidate.address)
                or type(candidate.native_state_ticks) is not int or candidate.native_state_ticks <= 0
                or len(candidate.position) != 3 or not all(map(isfinite, candidate.position))
                or spec is None or not _matches_attachment_owner(candidate, spec, battle)):
            continue
        active[candidate.identity] = VisibleWorldObject(
            candidate.identity, candidate.position, sample.guest_us, family=candidate.family, native_active=True,
        )
    return tuple(active.values())


def decode_displayed_objects(
    battle: BattleState, frame: WorldObservationFrame, *, display_vblank: int,
) -> tuple[VisibleWorldObject, ...]:
    """Bind attributed pixels to the same registration and the exact displayed frame.

    The caller supplies evidence scoped to its own client. Draw submission alone
    is insufficient. A cropped object can be perceptible without revealing its root.
    """
    if not battle.active or frame.submission_vblank > display_vblank:
        return ()
    proven = {
        witness.identity: witness for witness in frame.witnesses
        if (witness.submission_vblank, witness.display_vblank) == (frame.submission_vblank, display_vblank)
    }
    visible = {}
    for candidate in frame.candidates:
        spec = _ATTACHMENT_TYPES.get(candidate.native_kind)
        if (candidate.fighter_slot not in (0, 1) or candidate.generation <= 0
                or not _valid_pointer(candidate.address) or not _valid_pointer(candidate.model)
                or len(candidate.position) != 3 or not all(map(isfinite, candidate.position))
                or spec is None or not _matches_attachment_owner(candidate, spec, battle)):
            continue
        witness = proven.get(candidate.identity)
        if witness is not None:
            visible[candidate.identity] = VisibleWorldObject(
                candidate.identity, candidate.position if witness.position_visible else None, frame.guest_us,
                family=candidate.family,
            )
    return tuple(visible.values())


def _matches_attachment_owner(candidate: WorldObjectCandidate, spec: _AttachmentType, battle: BattleState) -> bool:
    main_character = battle.fighters[candidate.fighter_slot].character
    if candidate.owner_slot is None:
        # Archived card and rifle evidence used main-fighter-only records.
        return (
            candidate.native_kind in (9, 22) and main_character == spec.character
            and candidate.owner_role is None and candidate.owner_character is None and candidate.family is None
        )
    seat, role = divmod(candidate.owner_slot, 3)
    asset = spec.assets.get(candidate.family)
    return (
        seat == candidate.fighter_slot and role == candidate.owner_role
        and candidate.owner_character == spec.character
        and (role == 1 or spec.character == main_character)
        and (role != _AUXILIARY_ROLE or spec.character in _CLONE_CHARACTERS)
        and candidate.registry_slot in spec.slots
        and candidate.registration_tag is not None
        and _attachment_tag_matches(candidate.registration_tag, spec)
        and asset is not None and candidate.asset == asset.decode("ascii")
    )


@dataclass(frozen=True, slots=True)
class SecondaryActorRenderCandidate:
    actor: VisibleSecondaryActor
    actor_address: int
    pose_index: int
    texture_table: int
    alpha_override: int
    root_in_view: bool
    action: int
    action_ticks: int


def _secondary_actor_candidate(
    camera: NativeFightCamera, slot: int, character: int, transform: bytes | None, model: bytes | None,
    identity: bytes | None, native_address: int | None = None,
) -> SecondaryActorRenderCandidate | None:
    if transform is None or model is None or identity is None:
        return None
    if len(transform) != 20 or len(model) != _MODEL_SIZE or len(identity) != 20:
        return None
    seat, role = divmod(slot, 3)
    if not 1 <= character <= 16 or struct.unpack_from("<4H", identity, 12) != (slot, character, seat, role):
        return None
    model_flags = struct.unpack_from("<H", model, 2)[0]
    if model_flags & _HIDDEN_MODEL or (model_flags & _DRAW_MODEL) != _DRAW_MODEL:
        return None
    alpha_override = model[0x73]
    pose_index = struct.unpack_from("<h", model, 0x70)[0]
    texture_table = struct.unpack_from("<I", model, 0x88)[0]
    actor_address = struct.unpack_from("<I", model, 0xA0)[0]
    if (not (alpha_override == 0 or 4 <= alpha_override <= 128) or pose_index < 0
            or not _valid_pointer(texture_table) or not _valid_pointer(actor_address)
            or (native_address is not None and actor_address != native_address)):
        return None
    position = struct.unpack_from("<3f", transform, 8)
    if not all(isfinite(value) and abs(value) < 1e6 for value in position):
        return None
    return SecondaryActorRenderCandidate(
        VisibleSecondaryActor(seat, character, role, position), actor_address, pose_index, texture_table,
        alpha_override, camera.includes(position), identity[0], struct.unpack_from("<I", identity, 4)[0],
    )


def decode_secondary_actor_candidates(battle: BattleState, fields) -> tuple[SecondaryActorRenderCandidate, ...]:
    """Return auxiliary model candidates in the existing compact batch."""
    if not battle.active or len(fields) != len(SECONDARY_ACTOR_PATHS):
        return ()
    camera = decode_fight_camera(fields[0])
    if camera is None:
        return ()
    actors = []
    for seat, fighter in enumerate(battle.fighters):
        if fighter.character not in _CLONE_CHARACTERS:
            continue
        candidate = _secondary_actor_candidate(
            camera, _CLONE_NATIVE_SLOTS[seat], fighter.character, *fields[1 + 3 * seat:4 + 3 * seat],
        )
        if candidate is not None:
            actors.append(candidate)
    return tuple(actors)


def decode_secondary_render_candidates(battle: BattleState, fields) -> tuple[SecondaryActorRenderCandidate, ...]:
    """Return ordinary assist and auxiliary models from one complete guest batch."""
    if not battle.active or len(fields) != len(SECONDARY_RENDER_PATHS):
        return ()
    camera = decode_fight_camera(fields[0])
    if camera is None:
        return ()
    supports = tuple(int.from_bytes(raw, "little") if raw is not None and len(raw) == 2 else 0
                     for raw in fields[1:3])
    actors = []
    for index, slot in enumerate(_SECONDARY_NATIVE_SLOTS):
        seat, role = divmod(slot, 3)
        character = supports[seat] if role == 1 else battle.fighters[seat].character
        if role == _AUXILIARY_ROLE and character not in _CLONE_CHARACTERS:
            continue
        start = 3 + 4 * index
        pointer, transform, model, identity = fields[start:start + 4]
        if pointer is None or len(pointer) != 4:
            continue
        address = int.from_bytes(pointer, "little")
        if not _valid_pointer(address):
            continue
        candidate = _secondary_actor_candidate(camera, slot, character, transform, model, identity, address)
        if candidate is not None:
            actors.append(candidate)
    return tuple(actors)


def decode_secondary_actors(
    battle: BattleState, fields, *, is_rendered: Callable[[SecondaryActorRenderCandidate], bool] | None = None,
) -> tuple[VisibleSecondaryActor, ...]:
    """Expose coordinates only with matching same-frame rendering evidence.

    The caller owns the current camera, frame, and actor-specific surface
    witness. Render eligibility and clip bounds alone cannot establish visibility.
    """
    if is_rendered is None:
        return ()
    return tuple(
        candidate.actor if candidate.root_in_view else replace(candidate.actor, position=None)
        for candidate in decode_secondary_actor_candidates(battle, fields) if is_rendered(candidate)
    )
