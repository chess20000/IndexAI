"""Run a resumable sequence of mirrored frozen-checkpoint duels on Fedora."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from fedora_arena_promotion_duel import drafted_teams
from fedora_selfplay import atomic_json


def checkpoint(value):
    generation, digest, filename = value
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("Provide the lowercase SHA-256 digest for each checkpoint")
    path = Path(filename).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Checkpoint is not a file: {path}")
    return {"generation": int(generation), "sha256": digest, "path": str(path)}


def block_plan(seed):
    rng = random.Random(seed)
    used_seeds = set()
    used_fighters = set()
    blocks = []
    for number in range(1, 13):
        # Favor seeing the entire native main roster before repeating fighters.
        choices = [rng.randrange(1, 2**31) for _ in range(30)]
        options = []
        for value in choices:
            teams = drafted_teams(value)
            fighters = {team[0] for team in teams}
            if value not in used_seeds and len(fighters) == 2:
                options.append((len(fighters - used_fighters), value, teams, fighters))
        if not options:
            raise RuntimeError("Could not generate a distinct roster draw")
        _, value, teams, fighters = max(options, key=lambda option: option[0])
        used_seeds.add(value)
        used_fighters.update(fighters)
        blocks.append({"number": number, "seed": value, "teams": [list(team) for team in teams]})
    return blocks


def complete_receipt(path, candidate, incumbent, block, *, inference="greedy", temperature=1.0):
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if (receipt["state"] != "complete" or receipt["inference"] != inference
                or receipt.get("temperature", 1.0) != temperature or receipt["wins_required"] != 2
                or receipt["max_rounds"] != 5 or receipt["training_rollouts"] != 0):
            return False
        for label, expected in (("candidate", candidate), ("incumbent", incumbent)):
            actual = receipt["checkpoints"][label]
            if any(actual[key] != expected[key] for key in ("generation", "sha256")):
                return False
        expected_seats = (["candidate", "incumbent"], ["incumbent", "candidate"])
        for leg, seats in zip(receipt["legs"], expected_seats, strict=True):
            if (leg["state"] != "complete" or leg["seed"] != block["seed"] or leg["teams"] != block["teams"]
                    or leg["seats"] != seats or leg["winner"] not in seats
                    or leg["wins"][leg["winner"]] != 2
                    or not 2 <= len(leg["rounds"]) <= 5
                    or any(not row["verified"] or row["teams"] != block["teams"] for row in leg["rounds"])):
                return False
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return True


def run_attempt(args, candidate, incumbent, block, path):
    command = [
        "timeout", "--kill-after=20s", "1600s", "nice", "-n", "8",
        "unshare", "--user", "--map-root-user", "--net", "sh", "-c", 'ip link set lo up && exec "$@"',
        "indexai", sys.executable, "-B", "-u", str(Path(__file__).with_name("fedora_arena_promotion_duel.py")),
        "--candidate", candidate["path"], "--candidate-sha256", candidate["sha256"],
        "--incumbent", incumbent["path"], "--incumbent-sha256", incumbent["sha256"],
        "--directory", str(path), "--seed", str(block["seed"]), "--wins", "2", "--max-rounds", "5",
        "--inference", args.inference, "--temperature", str(args.temperature),
        "--exe", str(args.exe.resolve()), "--iso", str(args.iso.resolve()),
        "--save-template", str(args.save_template.resolve()), "--menu-timeout", "110", "--fight-timeout", "205",
    ]
    if args.style_index is not None:
        command += ["--style-index", str(args.style_index.resolve())]
    with path.with_suffix(".log").open("x", encoding="utf-8") as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def run_series(args, directory, plan):
    status_path = directory / "status.json"
    status = {"state": "running", "attempts_per_block": args.attempts, "blocks": []}
    atomic_json(status_path, status)
    for block in plan["blocks"]:
        for candidate in plan["candidates"]:
            block_dir = directory / f"gen-{candidate['generation']}" / f"block-{block['number']:02d}"
            block_dir.mkdir(parents=True, exist_ok=True)
            result = {"generation": candidate["generation"], "number": block["number"], "state": "pending"}
            status["blocks"].append(result)
            incumbent = plan["incumbent"]
            for attempt in range(1, args.attempts + 1):
                attempt_dir = block_dir / f"try-{attempt:02d}"
                receipt = attempt_dir / "receipt.json"
                result["attempt"] = attempt
                result["receipt"] = str(receipt)
                if not attempt_dir.exists() and not attempt_dir.with_suffix(".log").exists():
                    result["state"] = "running"
                    atomic_json(status_path, status)
                    print(f"Running generation {candidate['generation']}, block {block['number']}, attempt {attempt}",
                          flush=True)
                    result["returncode"] = run_attempt(args, candidate, incumbent, block, attempt_dir)
                if complete_receipt(receipt, candidate, incumbent, block,
                                    inference=args.inference, temperature=args.temperature):
                    result["state"] = "complete"
                    break
            else:
                result["state"] = "insufficient"
            atomic_json(status_path, status)
            if block["number"] == 1 and candidate == plan["candidates"][0]:
                if result["state"] != "complete":
                    status["state"] = "qualification_failed"
                    atomic_json(status_path, status)
                    return
                if args.qualify_only:
                    status["state"] = "qualified"
                    atomic_json(status_path, status)
                    return
    status["state"] = "complete" if all(row["state"] == "complete" for row in status["blocks"]) else "insufficient"
    atomic_json(status_path, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "exe", "iso", "save-template"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--incumbent", nargs=3, required=True, metavar=("GENERATION", "SHA256", "FILE"))
    parser.add_argument("--candidate", nargs=3, action="append", required=True, metavar=("GENERATION", "SHA256", "FILE"))
    parser.add_argument("--style-index", type=Path)
    parser.add_argument("--series-seed", type=int, default=62006355)
    parser.add_argument("--inference", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--attempts", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--qualify-only", action="store_true")
    parser.add_argument("--extend-existing", action="store_true",
                        help="Append candidate checkpoints while preserving the original evaluation plan")
    args = parser.parse_args()
    if (not math.isfinite(args.temperature) or args.temperature <= 0
            or (args.inference == "greedy" and args.temperature != 1.0)):
        parser.error("Use a positive, finite temperature for sampling")
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    incumbent = checkpoint(args.incumbent)
    candidates = [checkpoint(candidate) for candidate in args.candidate]
    generations = {entry["generation"] for entry in [incumbent, *candidates]}
    if len(generations) != len(candidates) + 1:
        parser.error("Every model in the series must have a distinct generation")
    plan = {"incumbent": incumbent, "candidates": candidates, "blocks": block_plan(args.series_seed),
             "rules": {"wins_required": 2, "max_rounds": 5, "attempts": args.attempts, "backend": "NULL",
                      "inference": args.inference, "temperature": args.temperature,
                      "exe": str(args.exe.resolve()), "iso": str(args.iso.resolve()),
                      "save_template": str(args.save_template.resolve()),
                      "style_index": str(args.style_index.resolve()) if args.style_index else None}}
    path = directory / "plan.json"
    with (directory / "series.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous != plan:
                prefix = plan["candidates"][:len(previous["candidates"])]
                if not args.extend_existing or previous != {**plan, "candidates": prefix}:
                    raise RuntimeError("Existing promotion series uses a different pinned plan")
                atomic_json(path, plan)
        else:
            atomic_json(path, plan)
        run_series(args, directory, plan)


if __name__ == "__main__":
    main()
