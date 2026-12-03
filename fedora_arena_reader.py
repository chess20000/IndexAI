"""Sample the native public Ad Hoc HUD in the same dispatch as both fighters."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import struct

from fedora_arena_entities import (
    SECONDARY_ACTOR_PATHS, SECONDARY_ACTOR_SIGNATURES, RegisteredAttachmentReader,
    VisibleSecondaryActor, VisibleWorldObject,
    decode_displayed_objects, decode_secondary_actors,
)
from fedora_arena_hud_extra import (
    GAUGE_PATHS, GAUGE_SIGNATURES, ITSUWA_SIGNATURES, TIMER_PATHS, TIMER_SIGNATURES, TSUCHIMIKADO_SIGNATURES,
    PublicFighterGauge, _ENERGY_CAPS, _gauge_fill_pixels, decode_gauge_hud, decode_itsuwa_hud,
    decode_timer_hud, decode_tsuchimikado_hud,
)
from fedora_itsuwa_native import ITSUWA_NATIVE_PATHS, ITSUWA_NATIVE_SIGNATURES, decode_itsuwa_native_elements
from fedora_itsuwa_render import ITSUWA_RENDER_PATHS, ITSUWA_RENDER_SIGNATURES, decode_itsuwa_render_elements
from fedora_online_reader import OnlineGameStateReader, _ONLINE_PATHS
from game_state import _BATTLE_TABLE, _MAIN_OBJECT_FIELDS, _valid_pointer
from ppsspp import PPSSPPError


_STIYL = 3
_RUNE_LIMIT = 7
_MISAKA_SISTER = 6
_HUD_ROOT = 0x08A465A8
_HUD_ROOT_SIGNATURE = (0x08867AA8, bytes.fromhex("a8 65 52 8c 00 00 43 92"))
_RUNE_HUD_WRITE_SIGNATURE = (0x08868100, bytes.fromhex(
    "25 ea 21 0e 21 28 00 00 01 00 f7 26 60 9f 21 0a 04 00 22 ae",
))
_SISTER_HUD_SIGNATURES = (
    (0x08867D40, bytes.fromhex(
        "80 13 42 24 21 88 42 02 00 00 25 8e 21 10 b2 02 06 00 03 24 28 01 a3 10 1c 00 44 8c",
    )),
    (0x088681F8, bytes.fromhex("4f 23 22 0e 01 00 f7 26 21 80 40 00")),
    (0x08868294, bytes.fromhex("60 9f 21 0a 0c 00 30 ae")),
)
_HUD_SEATS = (0x1380, 0x13C0)
_HUD_ACTORS = (0x1C, 0x24)
_FIGHTER_ADDRESS_INDEXES = tuple(_ONLINE_PATHS.index((_BATTLE_TABLE, (offset,), 4))
                                 for offset in _MAIN_OBJECT_FIELDS)
_HUD_PATHS = (
    (_HUD_ROOT, (0,), 0x28),
    *((_HUD_ROOT, (offset,), 0x40) for offset in _HUD_SEATS),
)
_SISTER_LEVEL_PATHS = tuple((_HUD_ROOT, (offset + 0xC,), 4) for offset in _HUD_SEATS)
_NATIVE_SECONDARY_SLOTS = (1, 2, 4, 5)
NATIVE_SECONDARY_PATHS = tuple(
    path for slot in _NATIVE_SECONDARY_SLOTS for offset in (0x14 + slot * 0xA7C,) for path in (
        (_BATTLE_TABLE, (offset, 0x0C, 8), 20),
        (_BATTLE_TABLE, (offset, 0x1C, 0x418), 20),
    )
)


@dataclass(frozen=True, slots=True)
class NativeSecondaryActor:
    """A started assist or auxiliary actor from native combat state."""

    fighter_slot: int
    character: int
    role: int
    position: tuple[float, float, float]
    action: int
    action_ticks: int


def decode_native_secondary_actors(battle, supports, fields) -> tuple[NativeSecondaryActor, ...]:
    if not battle.active or len(fields) != len(NATIVE_SECONDARY_PATHS):
        return ()
    actors = []
    for i, slot in enumerate(_NATIVE_SECONDARY_SLOTS):
        team, role = divmod(slot, 3)
        character = supports[team] if role == 1 else battle.fighters[team].character
        transform, state = fields[2 * i:2 * i + 2]
        if (character is None or not 1 <= character <= 16
                or (role == 2 and character not in (_STIYL, _MISAKA_SISTER))
                or transform is None or len(transform) != 20 or state is None or len(state) != 20):
            continue
        if struct.unpack_from("<4H", state, 12) != (slot, character, team, role):
            continue
        action, ticks = struct.unpack_from("<B3xI", state)
        # Idle/preloaded actors do not describe a started move. The transform
        # disable bit also clears earlier than any renderer signal on activation.
        if action <= 2 or struct.unpack_from("<I", transform)[0] & 0x10:
            continue
        position = struct.unpack_from("<3f", transform, 8)
        if all(isfinite(value) and abs(value) < 1e6 for value in position):
            actors.append(NativeSecondaryActor(team, character, role, position, action, ticks))
    return tuple(actors)


def decode_native_timer(raw):
    if raw is None or len(raw) != 4:
        return None
    remaining, = struct.unpack("<i", raw)
    if remaining == -1:
        return -1
    return remaining // 1920 if 0 <= remaining < 100 * 1920 else None


def decode_native_gauges(battle, supports, raw):
    if raw is None or len(raw) != 0x3C:
        return None, None
    energies = struct.unpack_from("<2i", raw)
    segments = struct.unpack_from("<2i", raw, 0x14)
    heat = struct.unpack_from("<2i", raw, 0x1C)
    gauges = []
    for slot, fighter in enumerate(battle.fighters):
        od = segments[slot] if 1 <= segments[slot] <= 3 else None
        energy = energies[slot]
        cooldown = fighter.assist_cooldown
        support = supports[slot]
        gauges.append(PublicFighterGauge(
            od, heat[slot] if 0 <= heat[slot] <= 3 else None,
            _gauge_fill_pixels(energy, od) if od is not None and 0 <= energy <= _ENERGY_CAPS[od - 1] else None,
            cooldown <= 0 if cooldown is not None and support is not None and 1 <= support <= 16 else None,
        ))
    return tuple(gauges)


def decode_native_origami(battle, hud_header, hud_seats, actor_addresses):
    masks = []
    for slot, fighter in enumerate(battle.fighters):
        raw = hud_seats[slot]
        mask = None
        if (fighter.character == 8 and raw is not None and len(raw) >= 0x1C
                and _hud_actor_matches(hud_header, slot, actor_addresses[slot])):
            character, = struct.unpack_from("<I", raw)
            count, = struct.unpack_from("<I", raw, 0x18)
            if character == 8 and count < 16:
                mask = count
        masks.append(mask)
    return tuple(masks)


def _hud_actor_matches(hud_header, seat, actor):
    hud_offset = _HUD_ACTORS[seat]
    return (
        actor is not None
        and _valid_pointer(int.from_bytes(actor, "little"))
        and hud_header[hud_offset:hud_offset + 4] == actor
    )


def decode_stiyl_hud(battle, hud_header, hud_seats, actor_addresses) -> tuple[int | None, int | None]:
    """Validate the active native HUD cache against the sampled fighter order."""
    if hud_header is None or not hud_header[0]:
        return None, None
    counts = [None, None]
    for seat, fighter in enumerate(battle.fighters):
        raw = hud_seats[seat]
        if (
            fighter.character != _STIYL or raw is None
            or not _hud_actor_matches(hud_header, seat, actor_addresses[seat])
        ):
            continue
        character, count = struct.unpack_from("<II", raw)
        if character == _STIYL and count <= _RUNE_LIMIT:
            counts[seat] = count
    return counts[0], counts[1]


def decode_sister_hud(battle, hud_header, hud_seats, actor_addresses,
                      level_fields=None) -> tuple[int | None, int | None]:
    """Read the displayed Sister Network level for each matching actor."""
    if hud_header is None or not hud_header[0]:
        return None, None
    levels = [None, None]
    for seat, fighter in enumerate(battle.fighters):
        raw = hud_seats[seat]
        if (
            fighter.character != _MISAKA_SISTER or raw is None
            or not _hud_actor_matches(hud_header, seat, actor_addresses[seat])
        ):
            continue
        level_raw = raw[0xC:0x10] if level_fields is None else level_fields[seat]
        if level_raw is None or len(level_raw) != 4:
            continue
        character = struct.unpack_from("<I", raw)[0]
        level = struct.unpack("<I", level_raw)[0]
        if character == _MISAKA_SISTER and 1 <= level <= 3:
            levels[seat] = level
    return levels[0], levels[1]


def decode_matched_move_hud(battle, hud_header, hud_seats, actor_addresses, *, itsuwa_ok, origami_ok):
    """Accept character-specific HUD caches only for the current main actors."""
    if not hud_header:
        return (None, None), (None, None)
    matched = tuple(raw if _hud_actor_matches(hud_header, seat, actor_addresses[seat]) else None
                    for seat, raw in enumerate(hud_seats))
    itsuwa_seats = tuple(raw if fighter.character == 11 else None
                         for fighter, raw in zip(battle.fighters, matched, strict=True))
    origami_seats = tuple(raw if fighter.character == 8 else None
                          for fighter, raw in zip(battle.fighters, matched, strict=True))
    unknown = (None, None)
    return (decode_itsuwa_hud(hud_header, itsuwa_seats) if itsuwa_ok else unknown,
            decode_tsuchimikado_hud(hud_header, origami_seats) if origami_ok else unknown)


@dataclass(frozen=True, slots=True)
class ArenaObservation:
    """Public values ordered by BattleState fighter slot."""

    vblank: int
    stiyl_rune_count: tuple[int | None, int | None]
    sister_network_level: tuple[int | None, int | None] = (None, None)
    round_seconds: int | None = None
    gauges: tuple[PublicFighterGauge | None, PublicFighterGauge | None] = (None, None)
    secondary_actors: tuple[VisibleSecondaryActor | NativeSecondaryActor, ...] = ()
    itsuwa_marks: tuple[int | None, int | None] = (None, None)
    origami_masks: tuple[int | None, int | None] = (None, None)
    itsuwa_elements: tuple[int | None, int | None] = (None, None)
    world_objects: tuple[VisibleWorldObject, ...] = ()


class FedoraArenaReader(OnlineGameStateReader):
    """Expose values copied by the game's own HUD updater.

    Zero is an observed empty rune count. None means unavailable for that
    seat. The attachment directory remains a separate diagnostic source.
    """

    def __init__(self, client, *, secondary_actors=False, itsuwa_render=False, world_observer=None,
                 native_arena=False):
        super().__init__(client)
        self.sample_arena: ArenaObservation | None = None
        self._arena_layout_ok = False
        self._sister_layout_ok = False
        self._timer_layout_ok = False
        self._gauge_layout_ok = False
        self._itsuwa_layout_ok = False
        self._origami_layout_ok = False
        self._secondary_actors = secondary_actors
        self._secondary_layout_ok = False
        self._native_arena = native_arena
        self._registered = RegisteredAttachmentReader(client) if native_arena else None
        self._world_observer = world_observer
        self._itsuwa_render = itsuwa_render
        self._itsuwa_render_layout_ok = False
        self._itsuwa_native_layout_ok = False
        self._prior_active_itsuwa_mark = False
        self._arena_seed = None
        self._native_batch = self._read_batch
        if self._native_batch is not None:
            self._read_batch = self._read_with_hud

    def identify(self):
        if not super().identify():
            return False
        hud_layout_ok = self._matches_layout((_HUD_ROOT_SIGNATURE,))
        self._arena_layout_ok = hud_layout_ok and self._matches_layout((_RUNE_HUD_WRITE_SIGNATURE,))
        self._sister_layout_ok = hud_layout_ok and self._matches_layout(_SISTER_HUD_SIGNATURES)
        self._timer_layout_ok = hud_layout_ok and self._matches_layout(TIMER_SIGNATURES)
        self._gauge_layout_ok = hud_layout_ok and self._matches_layout(GAUGE_SIGNATURES)
        self._itsuwa_layout_ok = hud_layout_ok and self._matches_layout(ITSUWA_SIGNATURES)
        self._itsuwa_native_layout_ok = self._native_arena and self._matches_layout(ITSUWA_NATIVE_SIGNATURES)
        self._itsuwa_render_layout_ok = (self._itsuwa_render and self._itsuwa_layout_ok
                                         and self._matches_layout(ITSUWA_RENDER_SIGNATURES))
        self._origami_layout_ok = hud_layout_ok and self._matches_layout(TSUCHIMIKADO_SIGNATURES)
        self._secondary_layout_ok = (self._secondary_actors or self._native_arena) and self._matches_layout(
            SECONDARY_ACTOR_SIGNATURES,
        )
        return True

    def _matches_layout(self, checks):
        reads = tuple((address, len(expected)) for address, expected in checks)
        try:
            if self._read_many is not None:
                signatures = self._read_many(reads)
            else:
                signatures = tuple(self.client.read_bytes(*request) for request in reads)
            return signatures == tuple(expected for _, expected in checks)
        except PPSSPPError:
            return False

    def _read_with_hud(self, paths):
        hud_layouts = (self._arena_layout_ok, self._sister_layout_ok, self._timer_layout_ok,
                       self._gauge_layout_ok, self._itsuwa_layout_ok, self._origami_layout_ok)
        if paths != _ONLINE_PATHS or not (any(hud_layouts) or self._secondary_layout_ok or self._itsuwa_native_layout_ok):
            return self._native_batch(paths)
        timer_paths = (TIMER_PATHS[:1] if self._native_arena else TIMER_PATHS) if self._timer_layout_ok else ()
        gauge_paths = (GAUGE_PATHS[-1:] if self._native_arena else GAUGE_PATHS) if self._gauge_layout_ok else ()
        secondary_paths = ()
        if self._secondary_layout_ok:
            secondary_paths = NATIVE_SECONDARY_PATHS if self._native_arena else SECONDARY_ACTOR_PATHS
        mark_paths = ()
        if self._itsuwa_native_layout_ok:
            mark_paths = ITSUWA_NATIVE_PATHS
        elif self._itsuwa_render_layout_ok and self._prior_active_itsuwa_mark:
            mark_paths = ITSUWA_RENDER_PATHS
        extra_paths = _HUD_PATHS + timer_paths + gauge_paths + secondary_paths + mark_paths
        batch = self._native_batch(paths + extra_paths)
        if batch is None:
            return None
        guest_us, vblank, fields = batch
        fight_fields = fields[:len(paths)]
        hud_end = len(paths) + len(_HUD_PATHS)
        timer_end = hud_end + len(timer_paths)
        gauge_end = timer_end + len(gauge_paths)
        secondary_end = gauge_end + len(secondary_paths)
        self._arena_seed = (vblank, fight_fields, fields[len(paths):hud_end], fields[hud_end:timer_end],
                            fields[timer_end:gauge_end], fields[gauge_end:secondary_end], fields[secondary_end:])
        return guest_us, vblank, fight_fields

    def native_world_objects(self, battle):
        if self._registered is None or self.sample_vblank is None or not battle.active:
            return ()
        from fedora_arena_entities import decode_native_world_objects

        try:
            sample = self._registered.sample(battle, native_only=True)
        except PPSSPPError:
            return ()
        if sample is None or not 0 <= sample.vblank - self.sample_vblank <= 8:
            return ()
        return decode_native_world_objects(battle, sample)

    def sample(self, *, offline_screen=None, native_survival=False):
        self.sample_arena = None
        self._arena_seed = None
        battle = super().sample(offline_screen=offline_screen, native_survival=native_survival)
        self._prior_active_itsuwa_mark = False
        if battle is None or battle.mode != 1 or not battle.active or self.sample_vblank is None:
            return battle
        world_objects = ()
        if self._world_observer is not None:
            frame = self._world_observer(self.client, battle, self.sample_vblank)
            if frame is not None and (frame.guest_us is None or 0 <= frame.guest_us <= self.sample_us):
                world_objects = decode_displayed_objects(battle, frame, display_vblank=self.sample_vblank)
        if self._arena_seed is None:
            if world_objects:
                self.sample_arena = ArenaObservation(self.sample_vblank, (None, None), world_objects=world_objects)
            return battle
        (vblank, fight_fields, (hud_header, *hud_seats), timer_fields,
         gauge_fields, secondary_fields, mark_fields) = self._arena_seed
        supports = self.sample_supports or (None, None)
        secondary_actors = (
            decode_native_secondary_actors(battle, supports, secondary_fields)
            if self._native_arena else decode_secondary_actors(battle, secondary_fields)
        )
        native_elements = decode_itsuwa_native_elements(battle, mark_fields) if self._native_arena else (None, None)
        native_marks = tuple(None if element is None else int(element != 0) for element in native_elements)
        header = fight_fields[0]
        hud_base = struct.unpack_from("<I", header, _HUD_ROOT - _BATTLE_TABLE)[0]
        if not _valid_pointer(hud_base) or hud_header is None or not hud_header[0]:
            if secondary_actors or world_objects or any(element is not None for element in native_elements):
                self.sample_arena = ArenaObservation(vblank, (None, None), secondary_actors=secondary_actors,
                                                     itsuwa_marks=native_marks, itsuwa_elements=native_elements,
                                                     world_objects=world_objects)
            return battle

        actor_addresses = tuple(fight_fields[index] for index in _FIGHTER_ADDRESS_INDEXES)
        rune_counts = (None, None)
        sister_levels = (None, None)
        if self._arena_layout_ok:
            rune_counts = decode_stiyl_hud(battle, hud_header, hud_seats, actor_addresses)
        if self._sister_layout_ok:
            sister_levels = decode_sister_hud(battle, hud_header, hud_seats, actor_addresses)
        if self._native_arena:
            itsuwa_marks, itsuwa_elements = native_marks, native_elements
            origami_masks = (decode_native_origami(battle, hud_header, hud_seats, actor_addresses)
                             if self._origami_layout_ok else (None, None))
            round_seconds = decode_native_timer(timer_fields[0]) if timer_fields else None
            decoded = decode_native_gauges(battle, supports, gauge_fields[0]) if gauge_fields else (None, None)
        else:
            itsuwa_marks, origami_masks = decode_matched_move_hud(
                battle, hud_header, hud_seats, actor_addresses,
                itsuwa_ok=self._itsuwa_layout_ok, origami_ok=self._origami_layout_ok,
            )
            self._prior_active_itsuwa_mark = 1 in itsuwa_marks
            itsuwa_elements = (decode_itsuwa_render_elements(
                hud_header, tuple(raw if mark == 1 else None
                                  for raw, mark in zip(hud_seats, itsuwa_marks, strict=True)), mark_fields,
            ) if mark_fields else (None, None))
            round_seconds = decode_timer_hud(hud_header, timer_fields) if self._timer_layout_ok else None
            decoded = decode_gauge_hud(hud_header, gauge_fields) if self._gauge_layout_ok else (None, None)
        gauges = tuple(gauge if _hud_actor_matches(hud_header, slot, actor_addresses[slot]) else None
                       for slot, gauge in enumerate(decoded))
        self.sample_arena = ArenaObservation(
            vblank, rune_counts, sister_levels, round_seconds, gauges, secondary_actors, itsuwa_marks, origami_masks,
            itsuwa_elements, world_objects,
        )
        return battle
