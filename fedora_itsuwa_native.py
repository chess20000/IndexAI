"""Decode Itsuwa's gameplay mark from the same guest batch as both fighters."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from game_state import _BATTLE_TABLE, _MAIN_OBJECT_FIELDS

if TYPE_CHECKING:
    from game_state import BattleState


_ITSUWA = 11
_MARK = struct.Struct("<I")

# Both native routines follow the main object's actor pointer. The getter
# supplies the HUD cache and the setter stores the actual gameplay state.
ITSUWA_NATIVE_SIGNATURES = (
    (0x088A6E08, bytes.fromhex("1c 00 83 8c 08 00 e0 03 88 09 62 8c")),
    (0x088A0704, bytes.fromhex("1c 00 82 8c 8c 09 46 ac 08 00 e0 03 88 09 45 ac")),
)
ITSUWA_NATIVE_PATHS = tuple(
    (_BATTLE_TABLE, (offset, 0x1C, 0x988), _MARK.size) for offset in _MAIN_OBJECT_FIELDS
)


def decode_itsuwa_native_elements(
    battle: BattleState, fields: tuple[bytes | None, ...],
) -> tuple[int | None, int | None]:
    """Return no mark (0) or fire, water, wind and earth (1–4) per main fighter."""
    if not battle.active or len(fields) != len(ITSUWA_NATIVE_PATHS):
        return None, None
    result = [None, None]
    for slot, (fighter, raw) in enumerate(zip(battle.fighters, fields, strict=True)):
        if fighter.character == _ITSUWA and raw is not None and len(raw) == _MARK.size:
            element, = _MARK.unpack(raw)
            if 0 <= element <= 4:
                result[slot] = element
    return result[0], result[1]
