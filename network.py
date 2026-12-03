"""Navigate the original Ad Hoc lobby and respond to match invitations."""

from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

from viewport import psp_viewport
from navigation import AcceleratorTeam, MenuState, _mask, _matches, _screen, classify_menu


_HEADER = (0.012, 0.028, 0.192, 0.137)
_MAIN_SELECTION = (0.153, 0.374, 0.384, 0.467)
_LOBBY = 0xA13AD2C29292D6FC
_EMPTY_LOBBY = 0x81329686B6B4FCE8
_RESULT = 0x833AC0C618B0DEFE
_MAIN = 0x50AA5EEB9424F14E
_VS_HUMAN = 0x2A5E56C0E0E1E17E
_CHARACTER_SELECT = 0xC31AD2829AA0E7BE
_MATCH_PROGRESS = {
    "invite_decline": 1,
    "invite_accept": 2,
    "attacker": 3,
    "partner": 4,
    "ideal": 5,
    "stage": 6,
    "confirm": 7,
    "opener": 8,
    "network_result": 9,
}


@dataclass(frozen=True)
class NetCommand:
    button: str
    frames: int
    state: str


class CVNLobbyWatchdog:
    """Track fresh proof that a launched CVN client can match or is in a match."""

    def __init__(self, timeout: int, now: float):
        self.timeout = timeout
        self.last_healthy_at = now
        self.last_screen: str | None = None
        self._match_progress = 0
        self._online_phase: int | None = None
        self._result_seen = False

    def expired(self, now: float, *, screen: str | None, online_phase: int | None) -> bool:
        if online_phase is not None:
            if online_phase == 2 or online_phase != self._online_phase:
                self.last_healthy_at = now
            if online_phase == 2:
                self._result_seen = False
            self._online_phase = online_phase

        if screen is not None:
            self.last_screen = screen
            progress = _MATCH_PROGRESS.get(screen, 0)
            if screen == "lobby":
                self.last_healthy_at = now
                self._match_progress = 0
                self._online_phase = None
                self._result_seen = False
            elif screen == "network_result":
                if not self._result_seen:
                    self.last_healthy_at = now
                    self._match_progress = progress
                    self._result_seen = True
            elif screen == "attacker" and self._match_progress == _MATCH_PROGRESS["network_result"]:
                # A peer can choose to change characters after we request a rematch.
                self.last_healthy_at = now
                self._match_progress = progress
            elif progress > self._match_progress and (
                self._match_progress or screen in {"invite_decline", "invite_accept"}
            ):
                # Only forward progress grants time. A stuck screen or its
                # intermittent misclassification cannot defer recovery forever.
                self.last_healthy_at = now
                self._match_progress = progress
        return now - self.last_healthy_at >= self.timeout


def _region(frame, box):
    left, top, right, bottom = box
    height, width = frame.shape[:2]
    return frame[round(top * height):round(bottom * height), round(left * width):round(right * width)]


def _hash(frame, box):
    gray = cv2.cvtColor(_region(frame, box), cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeffs = cv2.dct(reduced)[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(), "big")


def _close(value, reference):
    return (value ^ reference).bit_count() <= 7


def _gold_fraction(frame, box):
    patch = _region(frame, box)
    blue, green, red = (patch[..., channel].astype(np.int16) for channel in range(3))
    return np.mean((red > 160) & (green > 125) & (red > blue + 48) & (green > blue + 32))


def _selected_invite_choice(frame):
    # The centered modal spans the lobby. Its cyan/white top edge is absent
    # from the list of waiting players.
    line = _region(frame, (0.20, 0.395, 0.80, 0.420))
    if np.max(np.mean(line[..., 0], axis=1)) < 155:
        return None
    for name, top, bottom in (("decline", 0.708, 0.779), ("accept", 0.636, 0.706)):
        left = _gold_fraction(frame, (0.395, top, 0.427, bottom))
        right = _gold_fraction(frame, (0.575, top, 0.607, bottom))
        if min(left, right) > 0.07:
            return name
    return None


def _selected_rematch_choice(frame):
    for name, center in (("repeat", 130), ("reselect", 150), ("leave", 170)):
        top, bottom = (center - 8) / 272, (center + 8) / 272
        left = _gold_fraction(frame, (156 / 480, top, 169 / 480, bottom))
        right = _gold_fraction(frame, (310 / 480, top, 323 / 480, bottom))
        if min(left, right) > 0.10:
            return name
    return None


def _has_rematch_dialog(frame):
    image = _screen(frame)
    # The modal's blue rails and static title survive the dimmed result background.
    return all(
        _mask(image, (20, top, 460, bottom), "light_blue").mean(axis=1).max() > 0.75
        for top, bottom in ((75, 85), (186, 197))
    ) and _matches(image, (184, 88, 298, 110), "white", 0x56E7FA7FC0400, 5, 0.15)


def _stage_carousel(frame):
    # The carousel has two white rails on either side of the center card.
    for top, bottom in ((0.449, 0.475), (0.609, 0.642)):
        for left, right in ((0.0, 0.32), (0.68, 1.0)):
            rail = _region(frame, (left, top, right, bottom))
            if np.max(np.mean(np.min(rail, axis=2) > 182, axis=1)) < 0.8:
                return False
    return True


class NetworkNavigator:
    def __init__(
        self, *, fixed_team: bool = False, redraw_after_result: bool = False,
        accept_generic_result: bool = False, always_rematch: bool = False,
    ):
        self.team = AcceleratorTeam() if fixed_team else None
        self.redraw_after_result = redraw_after_result
        self.accept_generic_result = accept_generic_result
        self.always_rematch = always_rematch
        self.rematch_attempts = 0
        self._rematch_pressed_at = 0.0
        self.state = "unknown"
        self._last_state = None
        self._state_since = 0.0
        self._last_press = 0.0
        self._boot_movie_at = None
        self._team_confirmation = None
        self._team_backtracked = False

    def reset_rematch(self):
        self.rematch_attempts = 0

    def step(self, frame, now=None):
        now = monotonic() if now is None else now
        frame = psp_viewport(frame)
        header = _hash(frame, _HEADER)
        recognition = classify_menu(frame) if self.accept_generic_result else None
        button = None
        rematch_dialog = self.always_rematch and _has_rematch_dialog(frame)
        if rematch_dialog:
            state = "network_result"
            choice = _selected_rematch_choice(frame)
            if not self.rematch_attempts:
                button = {"repeat": "circle", "reselect": "up", "leave": "up"}.get(choice)
            elif self.rematch_attempts == 1 and choice == "repeat" and now - self._rematch_pressed_at >= 1.5:
                button = "circle"
        elif _close(header, _LOBBY) or _close(header, _EMPTY_LOBBY):
            choice = _selected_invite_choice(frame)
            state = "invite_" + choice if choice else "lobby"
            button = {"decline": "up", "accept": "circle"}.get(choice)
        elif _close(header, _RESULT) or recognition == MenuState.RESULTS:
            state = "network_result"
            button = None if self.rematch_attempts else "circle"
            if self.redraw_after_result and (choice := _selected_rematch_choice(frame)):
                state = "network_rematch_" + choice
                button = {"repeat": "down", "reselect": "circle", "leave": "up"}[choice]
        elif _close(header, _MAIN) and _close(_hash(frame, _MAIN_SELECTION), _VS_HUMAN):
            state = "main_vs_human"
            button = "circle"
        elif _close(header, _CHARACTER_SELECT) and _stage_carousel(frame):
            state = "stage"
            button = "circle"
        else:
            if recognition is None:
                recognition = classify_menu(frame)
            state = getattr(recognition, "value", recognition)
            if self.team is not None and recognition in {MenuState.ATTACKER, MenuState.PARTNER}:
                _, button = self.team.settled_choice(_screen(frame), recognition)
            elif state == "main":
                if _close(_hash(frame, _MAIN_SELECTION), _VS_HUMAN):
                    state = "main_vs_human"
                    button = "circle"
                else:
                    button = "down"
            else:
                button = {
                    "autosave": "circle",
                    "unlock_notice": "circle",
                    "title": "start",
                    "attacker": "circle",
                    "partner": "circle",
                    "ideal": "circle",
                    "opener": "square",
                }.get(state)
        if state == "autosave":
            self._boot_movie_at = now + 2.0
        elif state != "unknown":
            self._boot_movie_at = None
        elif self._boot_movie_at is not None and self._boot_movie_at <= now <= self._boot_movie_at + 35:
            state = "boot_movie"
            button = "start"
        self.state = state
        if state != self._last_state:
            self._last_state = state
            self._state_since = now
            self._team_confirmation = None
        if self.team is not None and state in {"lobby", "network_result"} and now - self._state_since >= 0.25:
            self.team.reset()
            self._team_backtracked = False
        team_menu = self.team is not None and state in {"attacker", "partner"}
        if team_menu and button == "circle":
            if self._team_confirmation is None:
                self._team_confirmation = now
            if now - self._team_confirmation < 0.25:
                return None
        else:
            self._team_confirmation = None
        if team_menu and button == "cross" and (self._team_backtracked or now - self._state_since < 1.25):
            return None
        interval = 0.95 if team_menu else 0.8
        if button is None or now - self._state_since < 0.14 or now - self._last_press < interval:
            return None
        self._last_press = now
        if rematch_dialog and button == "circle":
            self.rematch_attempts += 1
            self._rematch_pressed_at = now
        if self.team is not None:
            self.team.confirmed(state, button)
            if team_menu and button == "cross":
                self._team_backtracked = True
        return NetCommand(button, 6, state)
