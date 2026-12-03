"""Sample both Ad Hoc fighters and the guest clock in one debugger dispatch."""

from dataclasses import replace
import struct

from game_state import (
    BattleState,
    GameStateReader,
    _BATTLE_CONTROL,
    _BATTLE_HEADER_SIZE,
    _BATTLE_TABLE,
    _FIGHTER_FIELDS_SIZE,
    _FIGHTER_FIELDS_START,
    _MAIN_OBJECT_FIELDS,
    _MODE,
    _SUPPORT_ID_OFFSETS,
    _SURVIVAL_STAGE,
    _valid_pointer,
)


_ONLINE_PATHS = (
    (_BATTLE_TABLE, (), _BATTLE_HEADER_SIZE),
    (_SURVIVAL_STAGE, (), 2),
    (_BATTLE_CONTROL, (0x102A4,), 12),
    *(path for offset in _MAIN_OBJECT_FIELDS for path in (
        (_BATTLE_TABLE, (offset,), 4),
        (_BATTLE_TABLE, (offset, 0x0C), 0x14),
        (_BATTLE_TABLE, (offset, 0x1C, _FIGHTER_FIELDS_START), _FIGHTER_FIELDS_SIZE),
        (_BATTLE_TABLE, (offset, 0x0C, 0x10), 12),
    )),
    *((_BATTLE_TABLE, (offset,), 2) for offset in _SUPPORT_ID_OFFSETS),
)


class OnlineGameStateReader(GameStateReader):
    """Use current PPSSPP batch telemetry, including its same-dispatch clock."""

    def __init__(self, client):
        super().__init__(client)
        self.sample_supports: tuple[int | None, int | None] | None = None

    def sample(self, *, offline_screen=None, native_survival=False) -> BattleState | None:
        self.sample_us = self.sample_vblank = self.sample_supports = None
        if offline_screen is not None or native_survival or self._read_batch is None:
            return super().sample(offline_screen=offline_screen, native_survival=native_survival)
        if not self.identified and not self.identify():
            return None
        batch = self._read_batch(_ONLINE_PATHS)
        if batch is None:
            return super().sample()
        self.sample_us, self.sample_vblank, fields = batch
        header, stage_raw, control_raw, *slots, support_one, support_two = fields
        if header is None or stage_raw is None or control_raw is None:
            return None
        mode, mode_flags = struct.unpack_from("<HH", header, _MODE - _BATTLE_TABLE)
        if mode != 1:
            return None
        battle_address = struct.unpack_from("<I", header)[0]
        control_address = struct.unpack_from("<I", header, _BATTLE_CONTROL - _BATTLE_TABLE)[0]
        if not (_valid_pointer(battle_address) and _valid_pointer(control_address)):
            return None
        fighters = []
        for start in range(0, len(slots), 4):
            pointer, pointers, raw, position = slots[start:start + 4]
            if pointer is None or pointers is None or raw is None:
                return None
            object_address = struct.unpack("<I", pointer)[0]
            transform = struct.unpack_from("<I", pointers)[0]
            fighter_address = struct.unpack_from("<I", pointers, 0x10)[0]
            if not (_valid_pointer(object_address) and _valid_pointer(fighter_address)):
                return None
            fighter = self._decode_fighter(raw)
            if fighter is None:
                return None
            if position is not None and _valid_pointer(transform):
                fighter = replace(fighter, position=self._position(position))
            fighters.append(fighter)
        state, queued, _, _, flags, next_flags = struct.unpack("<6H", control_raw)
        stage = struct.unpack("<H", stage_raw)[0]
        self.sample_supports = (
            struct.unpack("<H", support_one)[0] if support_one is not None else None,
            struct.unpack("<H", support_two)[0] if support_two is not None else None,
        )
        return BattleState(tuple(fighters), mode, mode_flags, stage, (state, queued, flags, next_flags), None)

    def support_character(self, slot):
        if self.sample_supports is not None:
            return self.sample_supports[slot]
        return super().support_character(slot)
