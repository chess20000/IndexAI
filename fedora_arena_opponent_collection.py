"""Collect causal opponent-action targets from private native Ad Hoc rounds."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import deque
from contextlib import redirect_stdout
from math import isfinite
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from fedora_arena_promotion_duel import (
    FrozenDuelPilot, drafted_teams, frozen_arena_pilot, native_pair_args, native_rounds, pin_bytes, seed_for_teams,
)
from fedora_selfplay import atomic_json, run_pair
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS


SCHEMA = "indexai-opponent-action-collection-v1"
NO_ONSET = 257
_TARGET_US = 800_000
_MAX_GAP_US = 250_000
_PAST_ACTIONS = 6
_MODE_NAMES = ("pressure", "spacing", "counter", "assist")
_HELDOUT_MODES = ("feint_advance", "side_step", "assist_then_close", "defend_and_poke")
_ACTION_FIELDS = ("categories", "features", "arena_categories", "arena_features", "arena_present")
_PULSES = {frozenset(intent.pulse): index for index, intent in enumerate(ARENA_CONTROL_ACTIONS)
           if not intent.press and not intent.release}


def _pulse(*buttons):
    return _PULSES[frozenset(buttons)]


class ScriptedOpponent:
    """Choose physical inputs with private, independently randomized mode and opener state."""

    def __init__(self, seed, team, *, focus_matchup=False, recipe="training"):
        self.rng = random.Random(seed)
        opener_choices = ((), ("up",), ("down",), ("left",), ("right",), ("cross",))
        self.opener = tuple(self.rng.choice(opener_choices) for _ in range(self.rng.randint(1, 5)))
        self.opener_step = 0
        self.opening = True
        self.recipe = recipe
        names = _HELDOUT_MODES if recipe == "heldout" else _MODE_NAMES
        special = "mikoto_kuroko_heldout" if recipe == "heldout" else "mikoto_kuroko"
        self.mode_names = (*names, special) if team == (2, 7) else names
        mode = special if focus_matchup else self.rng.choice(self.mode_names)
        self.modes = [(0, mode)]
        self.mode_started = [(0, self.modes[0][1])]
        self.switch_at = self.rng.randint(3_100_000, 6_900_000) if recipe == "heldout" else self.rng.randint(2_200_000, 5_300_000)

    def choose(self, elapsed, battle, slot):
        if elapsed >= self.switch_at:
            previous = self.modes[-1][1]
            mode = self.rng.choice(tuple(name for name in self.mode_names if name != previous))
            self.modes.append((self.switch_at, mode))
            self.mode_started.append((elapsed, mode))
            dwell = (4_000_000, 8_500_000) if self.recipe == "heldout" else (3_200_000, 6_700_000)
            self.switch_at = elapsed + self.rng.randint(*dwell)
        if self.opener_step < len(self.opener):
            buttons = self.opener[self.opener_step]
            self.opener_step += 1
            return _pulse(*buttons)
        self.opening = False
        own = battle.fighters[slot]
        if own.action_id in (18, 20, 22, 23):
            return _pulse("cross")
        distance = battle.distance
        close = distance is not None and distance < 1.65
        mode = self.modes[-1][1]
        if mode == "pressure":
            choices = (("square",), ("square",), ("triangle",), ("up", "square")) if close else (
                ("up",), ("up", "square"), ("up", "triangle"))
        elif mode == "spacing":
            choices = (("down", "cross"), ("down",), ("down", "triangle")) if close else (
                ("up", "triangle"), ("down", "triangle"), ("left",), ("right",), ("square",))
        elif mode == "counter":
            choices = (("cross",), ("cross",), ("left", "cross"), ("square",)) if close else (
                ("cross",), ("up",), ("left",), ("right",))
        elif mode == "assist":
            choices = (("ltrigger",), ("rtrigger",), ("ltrigger", "rtrigger"), ("up", "square"), ("cross",))
        elif mode == "mikoto_kuroko":
            # The command list identifies these attacks and assist calls. Labels come from this live bout.
            choices = (("down", "triangle"), ("down", "square"), ("square",), ("ltrigger",), ("rtrigger",)) if close else (
                ("triangle",), ("up", "triangle"), ("up", "square"), ("ltrigger",), ("up",))
        elif mode == "feint_advance":
            choices = (("down",), ("up", "square"), ("up", "triangle")) if close else (
                ("up",), ("up",), ("right", "cross"), ("up", "square"))
        elif mode == "side_step":
            choices = (("left", "square"), ("right", "square"), ("left", "cross"), ("right", "cross"))
        elif mode == "assist_then_close":
            choices = (("up", "square"), ("up", "triangle"), ("ltrigger",)) if close else (
                ("rtrigger",), ("up",), ("up", "square"), ("down", "cross"))
        elif mode == "defend_and_poke":
            choices = (("cross",), ("down", "square"), ("down", "cross"), ("up", "square")) if close else (
                ("up",), ("left", "cross"), ("down", "triangle"), ("cross",))
        else:
            choices = (("rtrigger",), ("up", "triangle"), ("left", "square"), ("down", "square")) if close else (
                ("ltrigger",), ("triangle",), ("triangle",), ("right", "cross"), ("up", "square"))
        return _pulse(*self.rng.choice(choices))


def target_rows(timeline, decisions, *, horizon_us=_TARGET_US, max_gap_us=_MAX_GAP_US):
    """Label a strictly future observable action onset or a continuously observed quiet window."""
    times = [item[0] for item in timeline]
    labels = []
    for timestamp in decisions:
        index = bisect_left(times, timestamp)
        label = (-1, -1, False)
        if index < len(timeline) and times[index] == timestamp and timeline[index][1] is not None:
            previous = timeline[index]
            for following in range(index + 1, len(timeline)):
                current = timeline[following]
                if current[1] is None or current[0] - previous[0] > max_gap_us:
                    break
                onset = current[1] != previous[1] or (
                    current[2] is not None and previous[2] is not None and current[2] < previous[2]
                )
                offset = current[0] - timestamp
                if onset:
                    if offset <= horizon_us and 0 <= current[1] < NO_ONSET:
                        label = current[1], offset, True
                    break
                if current[2] is None or previous[2] is None:
                    break
                if offset >= horizon_us:
                    label = NO_ONSET, horizon_us, True
                    break
                previous = current
        labels.append(label)
    return labels


def _model_frame(args, kwargs):
    frame = {key: tensor[0, -1].detach().cpu().clone()
             for key, tensor in zip(_ACTION_FIELDS, args, strict=True)}
    if kwargs.get("round_memory") is not None:
        frame["round_memory"] = kwargs["round_memory"][0].detach().cpu().clone()
    return frame


def _stack_frames(frames):
    slots = max(frame["arena_present"].shape[0] for frame in frames)
    result = {}
    for key in frames[0]:
        values = [frame[key] for frame in frames]
        if key.startswith("arena_"):
            padding = (0, 0) if values[0].ndim == 2 else ()
            fill = float("nan") if key == "arena_features" else 0
            values = [F.pad(tensor, (*padding, 0, slots - tensor.shape[0]), value=fill) for tensor in values]
        result[key] = torch.stack(values)
    return result


class CollectionPilot(FrozenDuelPilot):
    """Run one frozen learner against an isolated input-driven opponent."""

    def __init__(self, checkpoint, seed, *, matchup="random", recipe="training"):
        rng = random.Random(seed ^ 0x6E2814)
        self.learner_seat = rng.randrange(2)
        focus = matchup == "accelerator-vs-mikoto"
        teams = ((5, 8), (2, 7)) if self.learner_seat == 0 else ((2, 7), (5, 8))
        self.native_seed = seed_for_teams(teams, start=seed) if focus else seed
        pilots = tuple(frozen_arena_pilot(checkpoint) for _ in range(2))
        super().__init__(pilots, drafted_teams(self.native_seed), wins_required=1, inference="sample")
        self.script = ScriptedOpponent(rng.getrandbits(32), self.teams[1 - self.learner_seat], focus_matchup=focus,
                                         recipe=recipe)
        self.origins = None
        self.rows = []
        self.chosen = []
        self.decision_times = []
        self.past = deque(maxlen=_PAST_ACTIONS)
        self.timeline = []
        self.script_controls = []
        self.pending = [None, None]
        self.frame = None
        self.observation_interrupted = False

    def capture_frame(self, _model, args, kwargs):
        self.frame = _model_frame(args, kwargs)

    def _record_sample(self, sample, seat, learner_slot):
        battle, ok = sample()
        us = seat.reader.sample_us
        if not ok or type(us) is not int:
            self.observation_interrupted = True
        elif not self.timeline or us > self.timeline[-1][0]:
            enemy = battle.fighters[1 - learner_slot] if battle is not None and battle.active else None
            if self.observation_interrupted and self.timeline and self.timeline[-1][0] + 1 < us:
                self.timeline.append((self.timeline[-1][0] + 1, None, None))
            self.timeline.append((us, enemy.action_id, enemy.action_ticks) if enemy is not None else (us, None, None))
            self.observation_interrupted = False
        return battle, ok

    def _record_action(self, issue, seat, intent, now):
        held = issue(intent, now)
        pending = self.pending[seat]
        self.pending[seat] = None
        if pending is None:
            return held
        stamp, selected = pending[:2]
        if seat == self.learner_seat:
            frame = pending[2]
            past = [-1] * (_PAST_ACTIONS - len(self.past)) + list(self.past)
            frame["past_learner_actions"] = torch.tensor(past, dtype=torch.int64)
            self.rows.append(frame)
            self.chosen.append(selected)
            self.decision_times.append(stamp)
            self.past.append(selected)
        else:
            self.script_controls.append({"guest_offset_us": stamp - self.origins[seat], "action": selected,
                                         "held": sorted(held), "opening": pending[2], "mode": pending[3]})
        return held

    def prepare_bout(self, seats, slots, battles):
        super().prepare_bout(seats, slots, battles)
        self.origins = tuple(seat.reader.sample_us for seat in seats)
        if any(type(us) is not int for us in self.origins):
            raise RuntimeError("Native collection requires both guest clocks")
        learner = seats[self.learner_seat]
        learner_sample = learner.sample

        def record_sample():
            return self._record_sample(learner_sample, learner, slots[self.learner_seat])

        learner.sample = record_sample
        for seat in seats:
            def record_action(intent, now, *, number=seat.number, issue=seat.action):
                return self._record_action(issue, number, intent, now)

            seat.action = record_action

    def act(self, bout, battle, slot, supports, seat):
        number, us = seat.number, seat.reader.sample_us
        if type(us) is not int or us < self.origins[number]:
            raise RuntimeError("A decision has no monotonic native guest clock")
        if number != self.learner_seat:
            action = self.script.choose(us - self.origins[number], battle, slot)
            self.pending[number] = (us, action, self.script.opening, self.script.modes[-1][1])
            return ARENA_CONTROL_ACTIONS[action]
        self.frame = None
        actual_bout = bout.bouts[number]
        before = len(actual_bout._decisions[number])
        intent = super().act(bout, battle, slot, supports, seat)
        if self.frame is None or len(actual_bout._decisions[number]) != before + 1:
            raise RuntimeError("Expected exact sampled learner input and action")
        action = actual_bout._decisions[number][-1].action
        self.pending[number] = (us, action, self.frame)
        return intent

    def write_training_data(self, root):
        if not self.rows:
            return 0, 0, 0
        labels = target_rows(self.timeline, self.decision_times)
        labels, offsets, valid = zip(*labels, strict=True)
        tensors = _stack_frames(self.rows)
        tensors["chosen_action"] = torch.tensor(self.chosen, dtype=torch.int64)
        torch.save(tensors, root / "inputs.pt")
        torch.save({"next_opponent_action": torch.tensor(labels, dtype=torch.int64),
                    "target_offset_us": torch.tensor(offsets, dtype=torch.int64),
                    "valid": torch.tensor(valid, dtype=torch.bool)}, root / "targets.pt")
        return len(labels), sum(valid), labels.count(NO_ONSET)


def collect_round(args, directory, frozen, seed):
    directory.mkdir()
    checkpoint = Path(frozen["path"])
    pilot = CollectionPilot(checkpoint, seed, matchup=args.matchup, recipe=args.recipe)
    options = native_pair_args(exe=args.exe, iso=args.iso, save_template=args.save_template,
                               directory=directory, checkpoint=checkpoint, seed=pilot.native_seed, max_rounds=1,
                               menu_timeout=args.menu_timeout, fight_timeout=args.fight_timeout)
    log_path = directory / "native.jsonl"
    error = None
    rounds = []
    hook = pilot.pilots[pilot.learner_seat].learner.model.register_forward_pre_hook(pilot.capture_frame, with_kwargs=True)
    try:
        with log_path.open("x", encoding="utf-8") as log, redirect_stdout(log):
            run_pair(options, policy_pilot=pilot)
        labels = ("learner", "script") if pilot.learner_seat == 0 else ("script", "learner")
        rounds = native_rounds(log_path, pilot, labels)
    except (OSError, RuntimeError, ValueError) as exception:
        error = f"{type(exception).__name__}: {exception}"
    finally:
        hook.remove()
    verified = len(rounds) == 1 and rounds[0]["verified"] and error is None
    row_count, valid_count, no_onset_count = pilot.write_training_data(directory) if verified else (0, 0, 0)
    atomic_json(directory / "audit.json", {
        "seed": seed, "native_roster_seed": pilot.native_seed, "scripted_opening": pilot.script.opener,
        "recipe": args.recipe,
        "hidden_schedule": pilot.script.modes,
        "control_switches_guest_us": pilot.script.mode_started, "script_controls": pilot.script_controls,
        "learner_decision_guest_us": pilot.decision_times, "learner_view_opponent_timeline": pilot.timeline,
    })
    result = {"schema": SCHEMA, "state": "complete" if verified else "incomplete", "error": error,
              "source": "localhost_ad_hoc", "backend": "NULL", "learner_seat": pilot.learner_seat,
              "teams": pilot.teams, "rounds": rounds, "checkpoint_sha256": frozen["sha256"],
              "generation": pilot.generation, "target_horizon_us": _TARGET_US,
              "no_onset_action": NO_ONSET, "decisions": row_count, "valid_targets": valid_count,
              "no_onset_targets": no_onset_count, "censored_targets": row_count - valid_count}
    atomic_json(directory / "receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "exe", "iso", "save-template", "directory"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--seed", type=int, default=941123)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--matchup", choices=("random", "accelerator-vs-mikoto"), default="random")
    parser.add_argument("--recipe", choices=("training", "heldout"), default="training")
    parser.add_argument("--menu-timeout", type=float, default=100)
    parser.add_argument("--fight-timeout", type=float, default=210)
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.rounds <= 64 or any(
        not isfinite(value) or value <= 0 for value in (args.menu_timeout, args.fight_timeout)
    ):
        parser.error("Use a nonnegative seed, 1–64 rounds and positive finite timeouts")
    directory = args.directory.resolve()
    directory.mkdir(parents=True)
    frozen = pin_bytes(args.checkpoint, directory / "frozen.pt", args.checkpoint_sha256)
    rng = random.Random(args.seed)
    seeds = [rng.randrange(2**31) for _ in range(args.rounds)]
    results = [collect_round(args, directory / f"round-{number:03d}", frozen, seed)
               for number, seed in enumerate(seeds, 1)]
    atomic_json(directory / "manifest.json", {"schema": SCHEMA, "checkpoint": frozen, "results": results})
    return 0 if all(row["state"] == "complete" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
