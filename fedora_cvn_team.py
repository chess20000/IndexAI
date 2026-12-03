"""Choose IndexAI's public team using the game's own character selection cursor."""

from fedora_native_menu import NativeMenuNavigator
from network import NetCommand, NetworkNavigator
from ppsspp import PPSSPPError


PUBLIC_TEAM = (5, 6)  # Accelerator and Misaka Sister
_ROSTER_ROLES = frozenset({"attacker", "partner"})
_SELECT_STAGES = {"attacker", "partner", "ideal", "stage"}


class PublicTeamNavigator(NetworkNavigator):
    def __init__(self, client):
        super().__init__(accept_generic_result=True, always_rematch=True)
        self.client = client
        self.native = NativeMenuNavigator()
        self.native_selection = False

    def step(self, frame, now=None):
        self.native_selection = False
        try:
            stage, button = self.native.step(self.client, _ROSTER_ROLES, PUBLIC_TEAM)
        except PPSSPPError as exc:
            if str(exc) != "Timed out waiting for memory.readBatch":
                raise
            self.state = "unknown"
            return None
        if self.native.last_snapshot.scene == "select":
            self.native_selection = True
            self.state = stage
            return NetCommand(button, 3, stage) if button is not None else None

        command = super().step(frame, now=now)
        # The rendered carousel can outlive a native scene transition.
        if self.state in _SELECT_STAGES:
            return None
        return command
