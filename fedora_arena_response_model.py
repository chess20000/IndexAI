"""Fit an action-conditioned prediction of the opponent's next visible onset."""

import argparse
from dataclasses import dataclass, fields
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from fedora_arena_round_memory import ROUND_MEMORY_WIDTH
from fedora_selfplay_policy import ARENA_CONTROL_ACTIONS, BUTTONS, _CATEGORIES, _FEATURES


_CATEGORY_SIZES = (*_CATEGORIES, len(BUTTONS))
_CATEGORY_WIDTHS = (8, 8, 6, 6, 10, 10, 6)
OWN_ACTION_COUNT = len(ARENA_CONTROL_ACTIONS)
NO_ONSET = 257
_SCHEMA = "indexai-opponent-action-collection-v1"
_HORIZON_US = 800_000


@dataclass(frozen=True)
class ResponseBatch:
    categories: torch.Tensor
    features: torch.Tensor
    memory: torch.Tensor
    own_actions: torch.Tensor
    targets: torch.Tensor

    def select(self, indices):
        return ResponseBatch(self.categories[indices], self.features[indices], self.memory[indices],
                             self.own_actions[indices], self.targets[indices])


class ArenaResponseModel(nn.Module):
    """Use prior observations and one candidate action, with no script inputs."""

    def __init__(self):
        super().__init__()
        self.categories = nn.ModuleList(
            nn.Embedding(size, width) for size, width in zip(_CATEGORY_SIZES, _CATEGORY_WIDTHS, strict=True)
        )
        self.memory = nn.Sequential(nn.Linear(ROUND_MEMORY_WIDTH, 32), nn.SiLU())
        self.context = nn.Sequential(
            nn.Linear(sum(_CATEGORY_WIDTHS) + _FEATURES + 32, 64), nn.SiLU(),
        )
        self.own_action = nn.Embedding(OWN_ACTION_COUNT, 12)
        self.next_onset = nn.Sequential(nn.Linear(64 + 12, 64), nn.SiLU(), nn.Linear(64, NO_ONSET + 1))

    def forward(self, categories, features, memory, own_actions):
        encoded = [embedding(categories[:, index]) for index, embedding in enumerate(self.categories)]
        context = self.context(torch.cat((*encoded, features, self.memory(memory)), dim=-1))
        return self.next_onset(torch.cat((context, self.own_action(own_actions)), dim=-1))


def load_response_round(directory):
    """Read verified same-seat inputs and strictly-future targets from one native round."""
    receipt = json.loads((directory / "receipt.json").read_bytes())
    if (receipt.get("schema") != _SCHEMA or receipt.get("state") != "complete"
            or receipt.get("target_horizon_us") != _HORIZON_US or receipt.get("no_onset_action") != NO_ONSET):
        raise ValueError(f"Incompatible or incomplete response round in {directory}")
    source = torch.load(directory / "inputs.pt", map_location="cpu", weights_only=True)
    evidence = torch.load(directory / "targets.pt", map_location="cpu", weights_only=True)
    categories, features = source["categories"], source["features"]
    memory, own_actions = source["round_memory"], source["chosen_action"]
    targets, valid, offsets = (evidence[name] for name in ("next_opponent_action", "valid", "target_offset_us"))
    size = receipt["decisions"]
    limits = torch.tensor(_CATEGORY_SIZES)
    if (type(size) is not int or size <= 0 or valid.shape != (size,) or valid.dtype != torch.bool
            or categories.shape != (size, len(_CATEGORY_SIZES)) or categories.dtype != torch.long
            or (categories < 0).any() or (categories >= limits).any()
            or features.shape != (size, _FEATURES) or features.dtype != torch.float32
            or not torch.isfinite(features).all()
            or memory.ndim != 2 or memory.shape[0] != size or memory.shape[1] < ROUND_MEMORY_WIDTH
            or memory.dtype != torch.float32 or not torch.isfinite(memory).all()
            or own_actions.shape != (size,) or own_actions.dtype != torch.long
            or (own_actions < 0).any() or (own_actions >= OWN_ACTION_COUNT).any()
            or targets.shape != (size,) or targets.dtype != torch.long
            or offsets.shape != (size,) or offsets.dtype != torch.long):
        raise ValueError(f"Invalid response inputs or target layout in {directory}")
    targets, offsets = targets[valid], offsets[valid]
    if (len(targets) != receipt["valid_targets"] or (targets < 0).any() or (targets > NO_ONSET).any()
            or (offsets <= 0).any() or (offsets > _HORIZON_US).any()
            or (offsets[targets == NO_ONSET] != _HORIZON_US).any()):
        raise ValueError(f"Response labels conflict with verified evidence in {directory}")
    return ResponseBatch(categories[valid], features[valid], memory[valid, :ROUND_MEMORY_WIDTH],
                         own_actions[valid], targets)


def _predict(model, batch, use_memory, use_action):
    memory = batch.memory if use_memory else torch.zeros_like(batch.memory)
    actions = batch.own_actions if use_action else torch.zeros_like(batch.own_actions)
    return model(batch.categories, batch.features, memory, actions)


def fit_response_model(train, *, use_memory, use_action=True, epochs=30, seed=0):
    """Fit the auxiliary classifier without writing a policy or changing rewards."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = ArenaResponseModel()
    permutation = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        indices = torch.randperm(len(train.targets), generator=permutation)
        for chunk in indices.split(256):
            batch = train.select(chunk)
            loss = F.cross_entropy(_predict(model, batch, use_memory, use_action), batch.targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def score_response_model(model, heldout, *, use_memory, use_action=True):
    logits = torch.cat([
        _predict(model, heldout.select(indices), use_memory, use_action)
        for indices in torch.arange(len(heldout.targets)).split(256)
    ])
    targets = heldout.targets
    predictions = logits.argmax(dim=-1)
    with_onset = targets != NO_ONSET
    losses = F.cross_entropy(logits, targets, reduction="none")
    return {
        "windows": len(targets),
        "onset_windows": int(with_onset.sum()),
        "cross_entropy": float(losses.mean()),
        "accuracy": float((predictions == targets).float().mean()),
        "onset_cross_entropy": float(losses[with_onset].mean()) if with_onset.any() else None,
        "onset_accuracy": float((predictions[with_onset] == targets[with_onset]).float().mean())
        if with_onset.any() else None,
    }


def _load_split(root):
    directories = sorted(path.parent for path in root.glob("round-*/receipt.json")
                         if json.loads(path.read_bytes()).get("state") == "complete")
    if not directories:
        raise ValueError(f"No verified rounds in {root}")
    identities = {json.loads((path / "audit.json").read_bytes())["seed"] for path in directories}
    rounds = [load_response_round(path) for path in directories]
    batch = ResponseBatch(*(torch.cat([getattr(round_, field.name) for round_ in rounds])
                            for field in fields(ResponseBatch)))
    if not len(batch.targets) or not (batch.targets != NO_ONSET).any():
        raise ValueError(f"No valid opponent onsets in {root}")
    return batch, identities, len(rounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "validation", "directory"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("Expected at least one training epoch")
    torch.set_num_threads(1)
    train, train_ids, train_rounds = _load_split(args.training)
    heldout, validation_ids, validation_rounds = _load_split(args.validation)
    if train_ids & validation_ids:
        parser.error("A native round seed appears in both data splits")
    args.directory.mkdir(parents=True)
    result = {
        "training": str(args.training), "validation": str(args.validation),
        "train_rounds": train_rounds, "validation_rounds": validation_rounds,
        "target_guest_ms": _HORIZON_US // 1000, "seed": args.seed, "epochs": args.epochs,
        "arms": {},
    }
    for name, use_memory, use_action in (("full", True, True), ("no_memory", False, True),
                                        ("no_current_action", True, False)):
        model = fit_response_model(train, use_memory=use_memory, use_action=use_action,
                                   epochs=args.epochs, seed=args.seed)
        result["arms"][name] = score_response_model(model, heldout, use_memory=use_memory, use_action=use_action)
        if name == "full":
            torch.save({"version": 1, "model": model.state_dict()}, args.directory / "predictor.pt")
    (args.directory / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
