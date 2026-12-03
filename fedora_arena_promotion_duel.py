"""Compare two immutable Arena checkpoints in mirrored private native Ad Hoc sets."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import signal
from types import SimpleNamespace

from fedora_arena_pilot import ArenaPilot
from fedora_arena_training import ArenaLearner
from fedora_native_menu import NativeMenuNavigator
from fedora_opponent_style import STYLE_INDEX_ENV, style_index_from_env
from fedora_roster_selector import draft_team, legal_choices
from fedora_selfplay import atomic_json, run_pair
from fedora_selfplay_policy import ARENA_CONTROL_VERSION


def drafted_teams(seed):
    return tuple(draft_team(random.Random((seed << 1) | seat)) for seat in (0, 1))


def seed_for_teams(teams, *, start=0):
    """Find a reproducible native draft for a scripted test with exact teams."""
    first, second = teams
    for fighter, support in teams:
        if fighter not in legal_choices("attacker") or support not in legal_choices("partner", fighter):
            raise ValueError(f"Illegal team {(fighter, support)}")
    for seed in range(start, start + 1_000_000):
        if draft_team(random.Random(seed << 1)) == first and draft_team(random.Random((seed << 1) | 1)) == second:
            return seed
    raise RuntimeError(f"No private draft seed found for teams {teams}")


def frozen_arena_pilot(checkpoint):
    learner = ArenaLearner(checkpoint, device="cpu", training=False, action_version=ARENA_CONTROL_VERSION)
    learner.model.eval()
    return ArenaPilot(learner, fighters_only=False, queue=None)


def native_pair_args(*, exe, iso, save_template, directory, checkpoint, seed, max_rounds,
                     menu_timeout, fight_timeout):
    return SimpleNamespace(
        exe=exe.resolve(), iso=iso.resolve(), save_template=save_template.resolve(),
        directory=directory.resolve(), checkpoint=checkpoint.resolve(), seed=seed, bouts=max_rounds,
        backend="NULL", render_skip=0, second_slot=0, queue=None, guest_combat_clock=True,
        menu_timeout=menu_timeout, fight_timeout=fight_timeout, opponent_history=None, opponent_history_percent=0,
        opponent_history_pinned_percent=0,
    )


class _SameTeamNavigator(NativeMenuNavigator):
    def command(self, snapshot, pending_roles, team=None):
        if (snapshot.scene == "battle" and snapshot.battle_mode == 1 and snapshot.result_phase == 21
                and snapshot.dialog is not None and snapshot.dialog[:2] == (5, 3)):
            return "network_rematch_repeat", "circle" if snapshot.dialog[2] == 0 else "up"
        return super().command(snapshot, pending_roles, team)


class _FrozenRound:
    action_version = ARENA_CONTROL_VERSION
    uses_round_memory = True  # Enables the driver's two-client native timeout-draw check.

    def __init__(self, pilot, seed):
        self.pilot = pilot
        self.generation = pilot.generation
        self.seed = seed
        self.bouts = tuple(arena.new_bout(seed=seed) for arena in pilot.pilots)
        for bout in self.bouts:
            # SelfPlayBout uses the same categorical sampling path as CVN. Its transient
            # decisions are never finalized as a training rollout by this wrapper.
            bout._training = pilot.inference == "sample"
            if pilot.temperature != 1.0 and not hasattr(bout, "sampling_temperatures"):
                raise RuntimeError("This Arena policy build does not support explicit sampling temperatures")
            if hasattr(bout, "sampling_temperatures"):
                bout.sampling_temperatures = (pilot.temperature, pilot.temperature)

    def finish(self, winner, final_battle, *, elapsed_guest_seconds, outcome):
        self.pilot.finish_round(winner, final_battle, elapsed_guest_seconds=elapsed_guest_seconds, outcome=outcome)
        self.pilot.rounds[-1]["policy_seed"] = self.seed
        if self.pilot.inference == "sample":
            self.pilot.rounds[-1]["sampled_action_counts"] = [
                dict(Counter(step.action for step in bout._decisions[seat])) for seat, bout in enumerate(self.bouts)
            ]
        return None  # The driver writes a rollout only when finish returns one.


class FrozenDuelPilot:
    """Give frozen actors independent observation history and verify the native lineup."""

    native_arena = True
    roster_selection = "native_random"
    queue = None

    def __init__(self, pilots, teams, *, wins_required, inference="greedy", temperature=1.0):
        if len(pilots) != 2 or any(pilot.learner.training or pilot.queue is not None for pilot in pilots):
            raise ValueError("A duel requires two frozen pilots without training queues")
        self.pilots = pilots
        self.teams = teams
        self.wins_required = wins_required
        self.inference = inference
        self.temperature = temperature
        self.generation = pilots[0].generation
        self.reader_type = pilots[0].reader_type
        self.rounds = []
        self.wins = [0, 0]
        self.winner = None
        self.completed = False

    def refresh(self):
        return False  # Weight bytes were loaded before either leg started.

    def open_audio(self, stack, seat, directory):
        return None

    def prepare_bout(self, seats, slots, battles):
        actual = tuple((battle.fighters[slot].character, seat.reader.support_character(slot))
                       for seat, slot, battle in zip(seats, slots, battles, strict=True))
        if actual != self.teams:
            raise RuntimeError(f"Observed teams {actual} differ from the frozen lineups {self.teams}")
        for seat in seats:
            if not isinstance(seat.navigator, _SameTeamNavigator):
                seat.navigator = _SameTeamNavigator()

    def new_bout(self, *, seed, opponent=None, opponent_seat=None):
        if opponent is not None or opponent_seat is not None:
            raise RuntimeError("Frozen evaluation does not draw a training opponent")
        return _FrozenRound(self, seed)

    def act(self, bout, battle, slot, supports, seat):
        return self.pilots[seat.number].act(bout.bouts[seat.number], battle, slot, supports, seat)

    def finish_round(self, winner, final_battle, *, elapsed_guest_seconds, outcome):
        verified = (final_battle is not None and outcome in {"knockout", "finish", "timeout"}
                    and (winner in (0, 1) or (winner == -1 and outcome == "timeout")))
        self.rounds.append({
            "verified": verified, "winner_seat": winner if verified and winner != -1 else None,
            "outcome": outcome if verified else None, "draw": verified and winner == -1,
            "guest_seconds": elapsed_guest_seconds,
            "host_hp": [fighter.hp for fighter in final_battle.fighters] if verified else None,
        })
        if not verified:
            self.completed = True
        elif winner != -1:
            self.wins[winner] += 1
            if self.wins[winner] >= self.wins_required:
                self.winner = winner
                self.completed = True

    def update(self, *_args):
        raise RuntimeError("A frozen match must never generate a training rollout")


def pin_bytes(source, target, expected=None):
    source = source.resolve(strict=True)
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()
    if expected is not None and expected.lower() != digest:
        raise ValueError(f"SHA-256 mismatch for {source}")
    with target.open("xb") as file:
        file.write(payload)
    target.chmod(0o400)
    return {"source": str(source), "path": str(target), "sha256": digest, "bytes": len(payload)}


def native_rounds(log_path, pilot, labels):
    """Retain the agreement evidence emitted by both native clients."""
    starts, results = [], []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] == "match_started":
            starts.append(event)
        elif event["event"] == "match_finished":
            results.append(event)
    rows = []
    for start, result, row in zip(starts, results, pilot.rounds):
        seat = row["winner_seat"]
        if (tuple(zip(start["attackers"], start["supports"], strict=True)) != pilot.teams
                or result["samples"] != 0 or row["verified"] != result["verified"]
                or (row["verified"] and (-1 if row["draw"] else seat) != result["winner"])):
            raise RuntimeError("Native match log conflicts with frozen duel evidence")
        rows.append({**row, "winner": labels[seat] if seat is not None else None,
                     "teams": list(zip(start["attackers"], start["supports"], strict=True)),
                     "slots": start["slots"], "native_winners": result["native_winners"],
                     "native_result_reasons": result["result_reasons"], "native_flags": result["native_flags"],
                     "wall_seconds": result["seconds"], "guest_input_timing": result.get("guest_input_timing")})
    if len(rows) != len(pilot.rounds) or len(rows) != len(results):
        raise RuntimeError("A frozen round is missing its native result evidence")
    return rows


def _run_leg(args, entry, pilots, directory, checkpoint):
    labels = tuple(entry["seats"])
    teams = tuple(entry["teams"])
    pilot = FrozenDuelPilot(tuple(pilots[label] for label in labels), teams, wins_required=args.wins,
                            inference=args.inference, temperature=args.temperature)
    directory.mkdir()
    log_path = directory / "native.jsonl"
    options = native_pair_args(exe=args.exe, iso=args.iso, save_template=args.save_template,
                               directory=directory, checkpoint=checkpoint, seed=entry["seed"],
                               max_rounds=args.max_rounds, menu_timeout=args.menu_timeout,
                               fight_timeout=args.fight_timeout)
    entry["native_log"] = str(log_path)
    try:
        with log_path.open("x", encoding="utf-8") as log, redirect_stdout(log):
            run_pair(options, policy_pilot=pilot)
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        entry["error"] = f"{type(error).__name__}: {error}"
    try:
        entry["rounds"] = native_rounds(log_path, pilot, labels)
    except (OSError, RuntimeError, ValueError) as error:
        entry["error"] = str(error)
    entry["state"] = "complete" if pilot.winner is not None and not entry.get("error") else "incomplete"
    entry["winner"] = labels[pilot.winner] if entry["state"] == "complete" else None
    entry["wins"] = dict(zip(labels, pilot.wins, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "incumbent", "exe", "iso", "save-template", "directory"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--incumbent-sha256")
    parser.add_argument("--style-index", type=Path, help="Use an explicitly pinned opponent style index")
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--inference", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--wins", type=int, default=2, help="Wins required to settle each mirrored set")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--menu-timeout", type=float, default=90)
    parser.add_argument("--fight-timeout", type=float, default=180)
    parser.add_argument("--preflight", action="store_true", help="Validate pinned weights and teams without launching")
    args = parser.parse_args()
    if args.seed < 0 or args.wins < 1 or args.max_rounds < 2 * args.wins - 1:
        parser.error("Use a nonnegative seed and enough rounds for a decisive set")
    if (not math.isfinite(args.temperature) or args.temperature <= 0
            or (args.inference == "greedy" and args.temperature != 1.0)):
        parser.error("Use a positive, finite temperature for sampling")
    if any(not math.isfinite(seconds) or seconds <= 0 for seconds in (args.menu_timeout, args.fight_timeout)):
        parser.error("Timeouts must be positive and finite")
    if not args.exe.is_file() or not args.iso.is_file() or not args.save_template.is_dir():
        parser.error("An emulator, ISO and savedata template are required")
    directory = args.directory.resolve()
    directory.mkdir(parents=True)
    teams = drafted_teams(args.seed)
    checkpoints = {label: pin_bytes(getattr(args, label), directory / f"{label}.pt", getattr(args, f"{label}_sha256"))
                   for label in ("candidate", "incumbent")}
    pilots = {label: frozen_arena_pilot(Path(info["path"])) for label, info in checkpoints.items()}
    for label, pilot in pilots.items():
        checkpoints[label].update(generation=pilot.generation, lineage=pilot.learner.lineage,
                                  action_version=pilot.learner.action_version,
                                  round_memory_version=pilot.learner.round_memory_version)
    style_index = None
    os.environ.pop(STYLE_INDEX_ENV, None)
    if args.style_index is not None:
        style_index = pin_bytes(args.style_index, directory / "style-index.pt")
        os.environ[STYLE_INDEX_ENV] = style_index["path"]
        style_index_from_env()
    receipt = {
        "version": 1, "state": "preflight" if args.preflight else "running", "backend": "NULL",
        "inference": args.inference, "temperature": args.temperature,
        "wins_required": args.wins, "max_rounds": args.max_rounds,
        "training_rollouts": 0, "checkpoints": checkpoints, "style_index": style_index,
        "legs": [
            {"seed": args.seed, "teams": teams, "seats": ["candidate", "incumbent"], "state": "pending"},
            {"seed": args.seed, "teams": teams, "seats": ["incumbent", "candidate"], "state": "pending"},
        ],
    }
    receipt_path = directory / "receipt.json"
    atomic_json(receipt_path, receipt)
    if args.preflight:
        print(receipt_path)
        return 0

    signal.signal(signal.SIGTERM, _interrupted)
    for number, leg in enumerate(receipt["legs"], 1):
        _run_leg(args, leg, pilots, directory / f"leg-{number}", Path(checkpoints["candidate"]["path"]))
        atomic_json(receipt_path, receipt)
        if leg["state"] != "complete":
            break
    receipt["state"] = "complete" if all(leg["state"] == "complete" for leg in receipt["legs"]) else "incomplete"
    atomic_json(receipt_path, receipt)
    print(receipt_path)
    return 0 if receipt["state"] == "complete" else 1


def _interrupted(_signum, _frame):
    raise KeyboardInterrupt("Received SIGTERM during private evaluation")


if __name__ == "__main__":
    raise SystemExit(main())
