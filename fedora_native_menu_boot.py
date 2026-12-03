"""Input routing for the native ULJS00329 startup and VS HUMAN menu."""

from typing import Protocol


class BootSnapshot(Protocol):
    @property
    def scene(self) -> str: ...

    @property
    def main_phase(self) -> int | None: ...

    @property
    def main_cursor(self) -> int | None: ...

    @property
    def vblank(self) -> int: ...


def boot_command(snapshot: BootSnapshot) -> tuple[str, str | None] | None:
    """Return one button for a recognized startup scene or main-menu phase."""
    if snapshot.scene in {"intro", "title"}:
        # A PSP save notification can temporarily own input while either scene is active.
        button = "start" if (snapshot.vblank // 60) % 2 == 0 else "circle"
        return ("skip_intro" if snapshot.scene == "intro" else "title"), button
    if snapshot.scene == "boot_notice":
        return "boot_dialogue", "circle"
    if snapshot.scene != "main":
        return None
    if snapshot.main_phase == 21:
        return "unlock_notice", "circle"
    if snapshot.main_phase != 6 or snapshot.main_cursor not in range(6):
        return "main", None
    if snapshot.main_cursor == 4:
        return "main_vs_human", "circle"
    return "main", "down" if snapshot.main_cursor < 4 else "up"
