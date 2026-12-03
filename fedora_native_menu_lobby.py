"""Read ULJS00329 lobby and team selection without rendered menu frames."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Collection

from game_state import _valid_pointer
from fedora_roster_selector import legal_choices

if TYPE_CHECKING:
    from fedora_native_menu import MenuSnapshot


_LOBBY_SIZE = 0x474
_MATCH_LOOP = 10
_LOBBY_ENTRIES = 7
_INVITATION = 11
_EDITABLE_DIALOG = 4
_SELECT_ROLES = {6: "attacker", 11: "partner"}
_SELECT_CONFIRM = {20: "ideal", 29: "stage"}


def decode_lobby(work: bytes | None, network_phase: int | None,
                 dialog: tuple[int, int, int] | None) -> tuple[int | None, bool, int | None]:
    """Decode the active lobby work and the incoming invitation's dialog."""
    if work is None or len(work) != _LOBBY_SIZE:
        return None, False, None
    phase, = struct.unpack_from("<I", work)
    if network_phase != _MATCH_LOOP:
        return phase, False, None
    if phase == _LOBBY_ENTRIES:
        # At 0x088D8DCC Circle looks up the selected row. Kind 2 points to a peer
        # in the matching table. Kind 1 can occur before this peer is actionable.
        row, = struct.unpack_from("<I", work, 0x434)
        if row < 8:
            peer_kind, = struct.unpack_from("<I", work, 0x2C + row * 0x40)
            peer, = struct.unpack_from("<I", work, 0x5C + row * 0x40)
            return phase, peer_kind == 2 and _valid_pointer(peer), None
    if phase == _INVITATION and dialog is not None:
        # The generic dialog polls input in phase 4, then reports its answer to
        # the lobby. The invitation has exactly two choices and defaults to 1.
        dialog_phase, options, choice = dialog
        peer, = struct.unpack_from("<I", work, 0x43C)
        if dialog_phase == _EDITABLE_DIALOG and options == 2 and choice in (0, 1) and _valid_pointer(peer):
            return phase, False, choice
    return phase, False, None


def lobby_command(snapshot: MenuSnapshot, pending_roles: Collection[str],
                  team: tuple[int, int] | None = None) -> tuple[str, str | None] | None:
    """Return a native menu label and a PSP button for an actionable state."""
    if snapshot.scene == "lobby":
        if snapshot.lobby_choice == 0:
            return "invite_accept", "circle"
        if snapshot.lobby_choice == 1:
            return "invite_decline", "up"
        return ("lobby" if snapshot.lobby_peer_ready else "lobby_waiting"), None
    if snapshot.scene == "select":
        role = _SELECT_ROLES.get(snapshot.select_phase)
        if role is not None:
            if role not in pending_roles:
                return role, "circle"
            if team is None:
                return role, "square"
            attacker, partner = team
            target = attacker if role == "attacker" else partner
            current = snapshot.select_cursor
            if current not in legal_choices(role, attacker):
                return role, None
            if current == target:
                return role, "circle"
            # Walking toward the target avoids wrapping through the native random slot.
            return role, "right" if current < target else "left"
        stage = _SELECT_CONFIRM.get(snapshot.select_phase)
        if stage is not None:
            return stage, "circle"
        return "select_waiting", None
    return None
