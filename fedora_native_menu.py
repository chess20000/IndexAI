"""Navigate the Japanese PSP release in a private loopback session."""

from dataclasses import dataclass
import struct

from fedora_native_menu_boot import boot_command
from fedora_native_menu_lobby import decode_lobby, lobby_command
from game_state import _BATTLE_CONTROL, _MODE, _RESULT_SCORE_WORK


# The game installs the callback and swaps the current group/index at
# 0x0880A168. Old menu allocations can survive a scene change.
_SCENES = {
    (2, 0, 0x088BC37C): "title",
    (2, 1, 0x088C2798): "select",
    (2, 3, 0x088D6088): "lobby",
    (2, 4, 0x088D9F80): "main",
    (2, 10, 0x08906A94): "intro",
    (2, 11, 0x0890694C): "boot_notice",
    (1, 0, 0x0885F978): "battle",
}
_MENU_PATHS = (
    (0x08A3D294, (), 0x30),
    (0x08A3CFC0, (), 4),
    (0x08A507B8, (0,), 0x14),
    (0x08A5079C, (0,), 0x474),
    (0x08A46E18, (0x2C,), 0x70),
    (0x08A54EC8, (), 4),
    (0x08A7585C, (), 4),
    (0x08A75C1C, (), 8),
    (_MODE, (), 2),
    (_BATTLE_CONTROL, (0x102A4,), 4),
    (_RESULT_SCORE_WORK, (0x14,), 4),
)
_INPUT_INTERVAL = 20


@dataclass(frozen=True)
class MenuSnapshot:
    scene: str
    vblank: int
    main_phase: int | None = None
    main_cursor: int | None = None
    lobby_phase: int | None = None
    lobby_peer_ready: bool = False
    lobby_choice: int | None = None
    select_phase: int | None = None
    select_cursor: int | None = None
    battle_mode: int | None = None
    battle_state: int | None = None
    result_phase: int | None = None
    dialog: tuple[int, int, int] | None = None


def _word(raw, offset=0):
    return struct.unpack_from("<I", raw, offset)[0] if raw is not None else None


def sample_menu(client):
    batch = client.read_batch(_MENU_PATHS)
    if batch is None:
        raise RuntimeError("Native menu navigation requires PPSSPP memory.readBatch")
    _, vblank, (scene_data, transition, main, lobby, selection, network,
                dialog_phase, dialog_options, battle_mode, battle_control, result) = batch
    if scene_data is None or _word(transition) != 0:
        return MenuSnapshot("unknown", vblank)
    index, group = struct.unpack_from("<II", scene_data, 0x28)
    scene = _SCENES.get((group, index, _word(scene_data)), "unknown")
    if scene == "main":
        return MenuSnapshot(scene, vblank, main_phase=_word(main), main_cursor=_word(main, 0xC))
    dialog = None
    if dialog_phase is not None and dialog_options is not None:
        dialog = (_word(dialog_phase), *struct.unpack("<II", dialog_options))
    if scene == "lobby":
        phase, ready, choice = decode_lobby(lobby, _word(network), dialog)
        return MenuSnapshot(scene, vblank, lobby_phase=phase, lobby_peer_ready=ready, lobby_choice=choice)
    if scene == "select":
        # Selection work stores the native fighter ID minus one at +0x6C.
        cursor = _word(selection, 0x6C)
        return MenuSnapshot(scene, vblank, select_phase=_word(selection),
                            select_cursor=cursor + 1 if cursor is not None else None)
    if scene == "battle":
        return MenuSnapshot(
            scene, vblank, battle_mode=int.from_bytes(battle_mode, "little") if battle_mode else None,
            battle_state=struct.unpack_from("<H", battle_control)[0] if battle_control else None,
            result_phase=_word(result), dialog=dialog,
        )
    return MenuSnapshot(scene, vblank)


class NativeMenuNavigator:
    def __init__(self):
        self.last_snapshot = None
        self._last_input = None

    def step(self, client, pending_roles, team=None):
        snapshot = sample_menu(client)
        self.last_snapshot = snapshot
        stage, button = self.command(snapshot, pending_roles, team)
        if button is None:
            return stage, None
        if self._last_input is not None and (snapshot.vblank - self._last_input) % 2**32 < _INPUT_INTERVAL:
            return stage, None
        self._last_input = snapshot.vblank
        return stage, button

    def command(self, snapshot, pending_roles, team=None):
        if snapshot.scene != "battle":
            return boot_command(snapshot) or lobby_command(snapshot, pending_roles, team) or (snapshot.scene, None)
        if snapshot.battle_mode != 1:
            return "battle_waiting", None
        if snapshot.result_phase == 21:
            # This three-choice dialog takes input in phase 5 on the null backend.
            if snapshot.dialog is not None and snapshot.dialog[:2] == (5, 3):
                choice = snapshot.dialog[2]
                if choice in range(3):
                    return (("network_rematch_repeat", "down"),
                            ("network_rematch_reselect", "circle"),
                            ("network_rematch_leave", "up"))[choice]
            return "network_result", None
        if snapshot.result_phase in (5, 9, 13, 20):
            return "network_result", "circle"
        if snapshot.result_phase == 0 and snapshot.battle_state == 1:
            return "opener", "square"
        return "battle_waiting", None
