"""Recognize the game menus and select the next Survival menu input."""

from dataclasses import dataclass
from enum import Enum
from time import perf_counter

import cv2
import numpy as np

from viewport import psp_viewport


class MenuState(str, Enum):
    UNKNOWN = "unknown"
    AUTOSAVE = "autosave"
    UNLOCK_NOTICE = "unlock_notice"
    TITLE = "title"
    BOOT_DIALOGUE = "boot_dialogue"
    MAIN = "main"
    CHALLENGE = "challenge"
    ATTACKER = "attacker"
    PARTNER = "partner"
    IDEAL = "ideal"
    CONFIRM = "confirm"
    OPENER = "opener"
    BATTLE = "battle"
    RESULTS = "results"
    RANKING = "ranking"
    RETRY = "retry"

    __str__ = str.__str__


@dataclass(frozen=True, slots=True)
class MenuCommand:
    button: str
    state: MenuState
    frames: int = 5


def _screen(frame_bgr: np.ndarray) -> np.ndarray:
    viewport = psp_viewport(frame_bgr)
    if viewport.shape[:2] == (272, 480):
        return viewport
    return cv2.resize(viewport, (480, 272), interpolation=cv2.INTER_AREA)


def _mask(image, box, colour):
    left, top, right, bottom = box
    blue, green, red = cv2.split(image[top:bottom, left:right].astype(np.int16))
    match colour:
        case "blue":
            return (blue > 105) & (green > 87) & (blue - red > 15)
        case "cyan":
            return (blue > 120) & (green > 120) & (green - red > 35)
        case "light_blue":
            return (blue > 160) & (green > 140) & (red > 100)
        case "gold":
            return (red > 150) & (green > 130) & (blue < 150) & (green - blue > 40)
        case "white":
            low = np.minimum.reduce((blue, green, red))
            high = np.maximum.reduce((blue, green, red))
            return (low > 134) & (high - low < 48)
        case _:
            raise ValueError(f"Unknown menu colour {colour}")


def _signature(image, box, colour, cutoff=0.18):
    mask = _mask(image, box, colour)
    cells = cv2.resize(mask.astype(np.float32), (12, 5), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(cells > cutoff).tobytes(), "big")


def _signatures(image, box, colour, cutoff):
    offsets = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
    left, top, right, bottom = box
    for x, y in offsets:
        adjusted = left + x, top + y, right + x, bottom + y
        yield _signature(image, adjusted, colour, cutoff)


def _matches(image, box, colour, expected, tolerance=3, cutoff=0.18):
    return any(
        (signature ^ expected).bit_count() <= tolerance
        for signature in _signatures(image, box, colour, cutoff)
    )


def _survival_highlighted(image):
    return _matches(image, (276, 62, 388, 84), "gold", 0x000C00C004000000, 2)


def _ranking_board(image):
    # At compact window sizes the Ranking title can match the Result title.
    # The ranking mode selector and repeating light score rows identify the board.
    if not _matches(image, (348, 25, 472, 44), "blue", 0xFFF8C01F81F8FFF0, 8):
        return False
    return sum(
        _mask(image, (71, top, 355, top + 23), "white").mean() > 0.16
        for top in (70, 101, 132, 163, 194)
    ) >= 3


def _save_setup_dialog(image):
    # The PSP utility is also used for save deletion. Only recognize the
    # initial warning, create-save question and creation confirmation.
    for y, x in ((34, 56), (153, 37), (208, 406)):
        if np.max(np.abs(image[y, x].astype(np.int16) - (151, 134, 130))) > 8:
            return False
    return any(
        _matches(image, (145, 81, 345, 156), "white", signature, 5, 0.16)
        for signature in (0xFF8FFFFFCFFCF800, 0xFC07FE78CF00FE00, 0x000FFF3F80000E00)
    )


def _boot_dialogue(image):
    if (image[:65].max(axis=2) < 24).mean() < 0.90:
        return False
    return (
        _mask(image, (12, 190, 415, 197), "blue").mean(axis=1).max() > 0.80
        and _mask(image, (12, 260, 415, 269), "blue").mean(axis=1).max() > 0.80
        and _mask(image, (12, 167, 110, 188), "light_blue").mean() > 0.04
        and _mask(image, (43, 201, 395, 252), "white").mean() > 0.025
    )


def _classify(image):
    # Each descriptor is 60 coarse colour-occurrence bits from a small menu region.
    # Multiple independent regions distinguish similar-looking screens where needed.
    if (
        _matches(image, (165, 109, 316, 132), "white", 0x000580FBE3780000, 5)
        and _mask(image, (90, 93, 390, 104), "blue").mean() > 0.24
        and _mask(image, (90, 167, 390, 178), "blue").mean() > 0.24
    ):
        return MenuState.UNLOCK_NOTICE

    if _matches(image, (178, 5, 303, 30), "blue", 0x000E30FFE3FF17F0, 9):
        if (
            _survival_highlighted(image)
            or _matches(image, (293, 86, 413, 107), "blue", 0x0004227BE7FE0000, 5)
            or _matches(image, (293, 111, 385, 133), "blue", 0x0006507FE7FE0000, 5)
        ):
            return MenuState.CHALLENGE
        return MenuState.MAIN

    character_header = (22, 5, 172, 29)
    if _matches(image, character_header, "blue", 0x0004507F00F0000, 14) and _matches(
        image, (193, 99, 288, 120), "white", 0x0006AE7FE5BE0000, 5
    ):
        return MenuState.CONFIRM

    if _matches(image, character_header, "blue", 0x600EC7FFF7FF2100, 5):
        role_box = (27, 57, 105, 70)
        if _matches(image, role_box, "light_blue", 0x4107FE7FE7FE7FE0, 3, 0.22):
            return MenuState.ATTACKER
        if _matches(image, role_box, "light_blue", 0x6003FC3FE3FC7FC0, 5, 0.22):
            return MenuState.PARTNER
        if _matches(image, (10, 155, 262, 210), "blue", 0xFFF200000000FFF0, 9, 0.2):
            return MenuState.IDEAL
        return MenuState.UNKNOWN

    if _matches(image, (14, 4, 105, 26), "blue", 0x0010ABF2A60020, 14) and _matches(
        image, (204, 89, 280, 112), "white", 0x0001683783A80000, 5
    ):
        return MenuState.RETRY
    if _matches(image, (14, 4, 105, 26), "blue", 0x1C00F4FFFFFEFFF0, 2) or _ranking_board(image):
        return MenuState.RANKING
    if _matches(image, (15, 4, 85, 26), "blue", 0x0F00F7FFFFFFDFF0, 3):
        return MenuState.RESULTS
    if _matches(image, (144, 82, 339, 191), "cyan", 0x0E83FF07E0FE00E0, 8) or _matches(
        image, (144, 82, 339, 191), "cyan", 0x8E8BFF7FE3FE05E0, 4
    ):
        return MenuState.TITLE
    if _save_setup_dialog(image):
        return MenuState.AUTOSAVE
    if _boot_dialogue(image):
        return MenuState.BOOT_DIALOGUE

    blue, green, red = cv2.split(image[8:25, 227:254].astype(np.int16))
    timer = (red > 110) & (green > 95) & (blue < 110) & (abs(red - green) < 100) & (red - blue > 35)
    if timer.mean() > 0.055 and _mask(image, (252, 4, 264, 29), "blue").mean() > 0.08:
        if _matches(image, (22, 158, 102, 174), "gold", 0x000000EFF7DE0000, 6) and _matches(
            image, (209, 228, 273, 248), "blue", 0x3FF3FF3FC0000000, 8
        ):
            return MenuState.OPENER
        return MenuState.BATTLE
    return MenuState.UNKNOWN


def classify_menu(frame_bgr: np.ndarray) -> MenuState:
    """Classify a client-area capture without sending inputs."""
    return _classify(_screen(frame_bgr))


def _selection(image, state):
    if state == MenuState.MAIN:
        labels = tuple(_signatures(image, (73, 104, 185, 124), "gold", 0.12))
        references = (
            ("challenge", 0x640FFEF80E117FA0),
            ("story", 0x0003F83F83FC3FC0),
            ("vs_cpu", 0x0783747F47FC3FC0),
            ("training", 0x6007FA7DE3DA7FC0),
            ("vs_human", 0x1F27FCF6E7FE3FC0),
        )
        distance, name = min(
            ((label ^ expected).bit_count(), item)
            for item, expected in references
            for label in labels
        )
        if distance <= 9:
            return name
        return "other" if labels[0].bit_count() >= 12 else None
    if state == MenuState.CHALLENGE:
        return "survival" if _survival_highlighted(image) else "other"
    if state == MenuState.CONFIRM:
        if _mask(image, (210, 127, 268, 151), "gold").mean() > 0.08:
            return "yes"
        if _mask(image, (210, 146, 268, 173), "gold").mean() > 0.08:
            return "no"
    if state == MenuState.RETRY:
        for name, top, bottom in (
            ("retry", 122, 136),
            ("characters", 141, 157),
            ("main", 160, 177),
        ):
            if _mask(image, (157, top, 324, bottom), "gold").mean() > 0.04:
                return name
    return None


def menu_selection(frame_bgr: np.ndarray, state: MenuState) -> str | None:
    """Identify a highlighted menu item where identification is supported."""
    return _selection(_screen(frame_bgr), state)


def _portrait_signature(gray):
    reduced = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(reduced)[:8, :8].ravel()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def _locked_attacker_is_accelerator(image):
    # The Partner screen shows the confirmed attacker in the lower-left slot.
    # Its portrait is independent of the animated name used to move the carousel.
    portrait = cv2.cvtColor(image[183:229, 76:116], cv2.COLOR_BGR2GRAY)
    references = (0x05C03F0A768DEE36, 0x01C4372A7285EFB6)
    for top in range(3):
        for left in range(3):
            crop = portrait[top:top + 44, left:left + 38]
            signature = _portrait_signature(crop)
            if any((signature ^ reference).bit_count() <= 10 for reference in references):
                return True
    return False


def _centered_partner_is_tsuchimikado(image):
    # The center portrait changes before its name finishes animating.
    face = cv2.cvtColor(image[40:100, 221:268], cv2.COLOR_BGR2GRAY)
    return (_portrait_signature(face) ^ 0x0540BE2CF23ADF34).bit_count() <= 12


def _centered_attacker_is_accelerator(image):
    face = cv2.cvtColor(image[44:105, 215:271], cv2.COLOR_BGR2GRAY)
    return (_portrait_signature(face) ^ 0xAAA416507E6E78E4).bit_count() <= 12


class AcceleratorTeam:
    """Select Accelerator and Tsuchimikado using the visible carousel labels."""

    _TOUMA = 0x126C001F7C001F7C001FF4003F72003F7C00065C0
    _ACCELERATOR = 0x3680003FC001FFC003FBC001FBC0007FC0001200
    _TSUCHIMIKADO = 0x2D96007FBE0073BE0073BD007FB9007FBE0004860

    def __init__(self):
        self.reset()

    def reset(self):
        self.ready = False
        self._role = None
        self._attacker_selected = False
        self._direction = "left"

    def choose(self, image, role):
        if role != self._role:
            self._role = role
            self._direction = "left"
            if role == MenuState.ATTACKER:
                self._attacker_selected = self.ready = False

        # Read the selected name, which is stable across costume changes.
        name = _mask(image, (26, 79, 177, 100), "white").astype(np.float32)
        cells = cv2.resize(name, (24, 7), interpolation=cv2.INTER_AREA)
        cursor = int.from_bytes(np.packbits(cells > 0.20).tobytes(), "big")
        if cursor.bit_count() < 16:
            return cursor, None
        target = self._ACCELERATOR if role == MenuState.ATTACKER else self._TSUCHIMIKADO
        tolerance = 9 if role == MenuState.PARTNER else 6
        if (cursor ^ target).bit_count() <= tolerance:
            return cursor, "circle"
        if (cursor ^ self._TOUMA).bit_count() <= 6:
            self._direction = "right"
        return cursor, self._direction

    def confirmed(self, role, button):
        if button != "circle":
            return
        if role == MenuState.ATTACKER:
            self._attacker_selected = True
        elif role == MenuState.PARTNER:
            self.ready = self._attacker_selected

    def settled_choice(self, image, role):
        selection, button = self.choose(image, role)
        partner = role == MenuState.PARTNER
        if partner and not self._attacker_selected:
            if _locked_attacker_is_accelerator(image):
                self._attacker_selected = True
            else:
                return None, "cross" if button is not None else None
        target_portrait = (
            _centered_partner_is_tsuchimikado(image) if partner else _centered_attacker_is_accelerator(image)
        )
        if target_portrait:
            # Let the selected name catch up with the portrait before confirming.
            return "confirm", "circle" if button == "circle" else None
        if button == "circle":
            return None, None
        return selection, button


class SurvivalNavigator:
    """Wait for visible state changes before emitting another PSP button press.

    With rotate_team and auto_retry, each new run starts from a random roster pick.
    """

    def __init__(
        self, *, random_team: bool = False, auto_retry: bool = False, rotate_team: bool = False,
        fixed_team: bool = False,
    ):
        self.random_team = random_team or rotate_team
        self.auto_retry = auto_retry
        self.rotate_team = rotate_team
        self.team = AcceleratorTeam() if fixed_team else None
        self.state = MenuState.UNKNOWN
        self._candidate = None
        self._candidate_frames = 0
        self._candidate_since = float("-inf")
        self._last_observed_at = float("-inf")
        self._last_command = None
        self._last_pressed_at = float("-inf")
        self._attempts = 0
        self._boot_movie_at = None
        self._in_boot = True
        self._unknown_since = None

    def step(
        self, frame_bgr: np.ndarray, *, now: float | None = None, leave_wrong_mode: bool = False,
    ) -> MenuCommand | None:
        now = perf_counter() if now is None else now
        if now - self._last_observed_at > 3:
            # Combat owns input between menus. A new round can show the same opener.
            self._candidate = None
            self._last_command = None
            self._unknown_since = None
        self._last_observed_at = now
        image = _screen(frame_bgr)
        self.state = _classify(image)
        if self._in_boot and self._boot_movie_at is not None and self.state == MenuState.MAIN:
            # A movie transition can match the menu header without the visible information box.
            if _mask(image, (163, 146, 466, 157), "gold").mean(axis=1).max() < 0.60:
                self.state = MenuState.UNKNOWN
        if self.state != MenuState.UNKNOWN:
            self._unknown_since = None
        elif self._unknown_since is None:
            self._unknown_since = now
        if self.state in {MenuState.MAIN, MenuState.CHALLENGE, MenuState.ATTACKER, MenuState.RESULTS}:
            self._in_boot = False
        if self._in_boot and self.state == MenuState.AUTOSAVE:
            self._boot_movie_at = now + 2.0
        elif self.state != MenuState.UNKNOWN:
            self._boot_movie_at = None
        team_menu = self.team is not None and self.state in {MenuState.ATTACKER, MenuState.PARTNER}
        if team_menu:
            selection, team_button = self.team.settled_choice(image, self.state)
        else:
            selection = _selection(image, self.state)
        candidate = (self.state, selection)
        if candidate == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = candidate
            self._candidate_frames = 1
            self._candidate_since = now
        minimum_interval = 0.95 if team_menu else 0.5
        if self._candidate_frames < 2 or now - self._last_pressed_at < minimum_interval:
            return None
        if team_menu and team_button == "circle" and now - self._candidate_since < 0.25:
            # Stable confirmation must follow the carousel animation, not a passing frame.
            return None
        if candidate != self._last_command and self.state != MenuState.UNKNOWN:
            self._last_command = None

        boot_movie = False
        if team_menu:
            button = team_button
        elif self.state == MenuState.MAIN:
            button = "circle" if selection == "challenge" else "down" if selection else None
        elif self.state == MenuState.CHALLENGE:
            button = "circle" if selection == "survival" else "up"
        elif self.state == MenuState.CONFIRM:
            button = {"no": "up", "yes": "circle"}.get(selection)
        elif self.state == MenuState.ATTACKER:
            button = "select" if self.random_team else "circle"
        elif self.state == MenuState.RETRY:
            if leave_wrong_mode:
                button = {"retry": "down", "characters": "down", "main": "circle"}.get(selection)
            elif not self.auto_retry:
                button = None
            elif self.team is not None and self.team.ready:
                button = {"retry": "circle", "characters": "up", "main": "up"}.get(selection)
            elif self.rotate_team:
                button = {"retry": "down", "characters": "circle", "main": "up"}.get(selection)
            else:
                button = "circle" if selection == "retry" else None
        elif self.state == MenuState.RESULTS:
            button = "circle"
        elif self.state == MenuState.RANKING:
            button = "cross"
        elif self.state == MenuState.BOOT_DIALOGUE:
            button = "circle" if self._in_boot else None
        else:
            button = {
                MenuState.AUTOSAVE: "circle",
                MenuState.UNLOCK_NOTICE: "circle",
                MenuState.TITLE: "start",
                MenuState.PARTNER: "circle",
                MenuState.IDEAL: "circle",
                MenuState.OPENER: "square",
            }.get(self.state)
            if self._in_boot and self.state == MenuState.UNKNOWN and self._boot_movie_at is not None:
                boot_movie = (
                    self._boot_movie_at <= now <= self._boot_movie_at + 75
                    and now - self._unknown_since >= 2.0
                )
                if boot_movie:
                    button = "start"
        if button is None:
            return None
        if candidate == self._last_command:
            boot_message = self.state == MenuState.BOOT_DIALOGUE
            if now - self._last_pressed_at < (1.0 if boot_movie or boot_message else 3.0):
                return None
            retry_while_visible = boot_movie or boot_message or self.state in {MenuState.RESULTS, MenuState.RANKING}
            if not retry_while_visible and self._attempts >= 3:
                return None
            self._attempts += 1
        else:
            self._last_command = candidate
            self._attempts = 1
        self._last_pressed_at = now
        if team_menu:
            self.team.confirmed(self.state, button)
        return MenuCommand(button, self.state)
