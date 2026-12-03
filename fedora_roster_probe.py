"""Map and verify roster selections in one isolated Fedora self-play pair."""

import os
import random
import time
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

import fedora_selfplay as pair
from fedora_roster_selector import carousel_button, character_for_signature, draft_team, legal_choices, name_signature
from navigation import AcceleratorTeam, _classify, _screen


class ProbeComplete(Exception):
    pass


class HostGuard:
    def __init__(self):
        self.previous = None
        self.pressure = 0

    def check(self):
        now = time.monotonic()
        if self.previous is not None and now - self.previous[0] < 2:
            return
        slots = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        total, idle = sum(slots), slots[3] + slots[4]
        if self.previous is not None:
            _, previous_total, previous_idle = self.previous
            busy = 100 * (1 - (idle - previous_idle) / max(1, total - previous_total))
            self.pressure = self.pressure + 1 if busy >= 90 else 0
            if self.pressure >= 2:
                raise RuntimeError(f"Roster probe stopped under sustained host CPU pressure ({busy:.1f}%)")
        self.previous = now, total, idle


def same_label(first, second):
    return (first ^ second).bit_count() <= 8


class ProbeSeat(pair.Seat):
    def menu(self):
        guard.check()
        return super().menu()

    def settled_label(self, role, previous=None, wait=1.2):
        deadline = time.monotonic() + wait
        recent = None
        while time.monotonic() < deadline:
            guard.check()
            image = _screen(self.photograph())
            if _classify(image).value == role:
                label = name_signature(image)
                if label.bit_count() >= 16 and (previous is None or not same_label(previous, label)):
                    if recent is not None and same_label(recent, label):
                        strip = cv2.cvtColor(image[76:104, 21:181], cv2.COLOR_BGR2RGB)
                        return label, Image.fromarray(strip)
                    recent = label
                else:
                    recent = None
            time.sleep(0.08)
        return None

    def move(self, role, previous, direction):
        for _ in range(2):
            self.press_menu(direction, 6)
            time.sleep(0.20)
            entry = self.settled_label(role, previous)
            if entry is not None:
                return entry
        raise RuntimeError(f"Seat {self.number} {role} label did not change after {direction}")

    def select_character(self, role):
        character = self.choose_from_labels(role) if fast else self.scan_labels(role)
        targets[self.number][role] = character
        self.press_menu("circle", 6)
        self.pending_roles.remove(role)

    def choose_from_labels(self, role):
        entry = self.settled_label(role)
        if entry is None:
            raise RuntimeError(f"Seat {self.number} has no stable {role} starting label")
        roster = legal_choices(role, targets[self.number].get("attacker"))
        target = planned[self.number][role]
        visited = [character_for_signature(entry[0])]
        for _ in roster:
            button = carousel_button(roster, visited[-1], target)
            if button is None:
                raise RuntimeError(f"Seat {self.number} could not identify the current {role} label")
            if button == "circle":
                pair.emit("roster_probe_selection", seat=self.number, role=role, target=target, visited=visited)
                return target
            expected_index = roster.index(visited[-1]) + (1 if button == "right" else -1)
            expected = roster[expected_index % len(roster)]
            entry = self.move(role, entry[0], button)
            visited.append(character_for_signature(entry[0]))
            if visited[-1] != expected:
                raise RuntimeError(f"Seat {self.number} {role} moved to {visited[-1]}, expected {expected}")
        raise RuntimeError(f"Seat {self.number} could not reach native {role} target {target}")

    def scan_labels(self, role):
        entry = self.settled_label(role)
        if entry is None:
            raise RuntimeError(f"Seat {self.number} has no stable {role} starting label")
        entries = [entry]
        for _ in range(19):
            entry = self.move(role, entries[-1][0], "right")
            if same_label(entry[0], entries[0][0]):
                break
            if any(same_label(entry[0], label) for label, _ in entries):
                raise RuntimeError(f"Seat {self.number} {role} cycle repeated away from its start")
            entries.append(entry)
        else:
            raise RuntimeError(f"Seat {self.number} {role} cycle did not wrap")
        collage = Image.new("RGB", (195, 28 * len(entries)))
        labels = ImageDraw.Draw(collage)
        for index, (_, image) in enumerate(entries):
            position = index * 28
            labels.text((2, position + 7), str(index), fill="white")
            collage.paste(image, (30, position))
        collage.save(self.directory / f"{role}-cycle.png")
        if role == "attacker":
            roster = list(range(1, 15))
        else:
            attacker = targets[self.number]["attacker"]
            roster = [character for character in range(1, 17) if character != attacker]
        if len(entries) != len(roster):
            raise RuntimeError(f"Seat {self.number} {role} exposed {len(entries)} of {len(roster)} choices")
        for character, known in (
            (1, AcceleratorTeam._TOUMA),
            (5, AcceleratorTeam._ACCELERATOR),
            (8, AcceleratorTeam._TSUCHIMIKADO),
        ):
            if character in roster and not same_label(entries[roster.index(character)][0], known):
                raise RuntimeError(f"Seat {self.number} {role} visible order disagrees at native ID {character}")
        character = choices[self.number].choice(roster)
        target = roster.index(character)
        steps = target if target <= len(entries) // 2 else target - len(entries)
        direction = "right" if steps >= 0 else "left"
        for _ in range(abs(steps)):
            entry = self.move(role, entry[0], direction)
        if not same_label(entry[0], entries[target][0]):
            raise RuntimeError(f"Seat {self.number} {role} moved to the wrong seeded target")
        pair.emit("roster_probe_selection", seat=self.number, role=role, target=character, index=target, roster=roster,
                  signatures=[f"{label:x}" for label, _ in entries], steps=steps)
        return character


def verify_lineup(seats, matches, second_slot):
    lineup = native_lineup(seats, matches, second_slot)
    if lineup is not None:
        assert all(set(seat_targets) == {"attacker", "partner"} for seat_targets in targets)
        assert not any(seat.pending_roles for seat in seats)
        slots, attackers, supports = lineup
        expected_attackers = tuple(selected["attacker"] for selected in targets)
        expected_supports = tuple(selected["partner"] for selected in targets)
        if attackers != expected_attackers or supports[0] != expected_supports:
            raise RuntimeError(f"Native lineup mismatch: expected {targets}, observed {attackers}/{supports}")
        pair.emit("roster_probe_verified_lineup", targets=targets, slots=slots, attackers=attackers, supports=supports)
        raise ProbeComplete
    return None


if __name__ == "__main__":
    seed = int(os.environ.get("INDEXAI_ROSTER_PROBE_SEED", "20261202"))
    fast = os.environ.get("INDEXAI_ROSTER_PROBE_FAST") == "1"
    choices = [random.Random(seed * 2 + seat) for seat in range(2)]
    planned = [
        dict(zip(("attacker", "partner"), draft_team(random.Random(seed * 2 + seat)), strict=True))
        for seat in range(2)
    ]
    targets = [{}, {}]
    guard = HostGuard()
    native_lineup = pair.match_lineup
    pair.Seat = ProbeSeat
    pair.match_lineup = verify_lineup
    try:
        pair.main()
    except ProbeComplete:
        pair.emit("roster_probe_complete", seed=seed)
