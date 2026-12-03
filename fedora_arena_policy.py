"""Warm-start a self-play policy with structured, player-observable arena objects."""

from copy import deepcopy
from enum import IntEnum

import torch
from torch import nn

from fedora_arena_round_memory import ROUND_MEMORY_WIDTH
from fedora_opponent_style import STYLE_WIDTH

from fedora_selfplay_policy import (
    ARENA_CONTROL_ACTIONS, ARENA_CONTROL_VERSION, BUTTONS, LEGACY_CONTROL_VERSION, _ActorCritic, _FEATURES, _HISTORY,
)


class ArenaKind(IntEnum):
    UNKNOWN = 0
    FIGHTER = 1
    ASSIST = 2
    CLONE = 3
    PROJECTILE = 4
    RUNE = 5
    TRAP = 6
    AREA_EFFECT = 7
    RUNE_COUNTER = 8
    SISTER_NETWORK_LEVEL = 9
    FIGHTER_HP_CHANGE = 10
    GUARD_CONTACT = 11
    ROUND_TIME = 12
    OD_SEGMENTS = 13
    HEAT_UP_LEVEL = 14
    ENERGY_BAR_EXTENT = 15
    ASSIST_READY = 16
    ITSUWA_MARK_ACTIVE = 17
    ASSIST_SCREEN_POSITION = 18
    CLONE_SCREEN_POSITION = 19
    CONTROL_UP = 20
    CONTROL_DOWN = 21
    CONTROL_LEFT = 22
    CONTROL_RIGHT = 23
    CONTROL_SQUARE = 24
    CONTROL_TRIANGLE = 25
    CONTROL_CROSS = 26
    CONTROL_CIRCLE = 27
    CONTROL_L = 28
    CONTROL_R = 29
    ORIGAMI_NORTH = 30
    ORIGAMI_WEST = 31
    ORIGAMI_SOUTH = 32
    ORIGAMI_EAST = 33
    ITSUWA_FIRE_MARK = 34
    ITSUWA_WATER_MARK = 35
    ITSUWA_WIND_MARK = 36
    ITSUWA_EARTH_MARK = 37

    # Registry object kinds occupy the reserved range starting at 65.
    MIKOTO_HOLD = 65
    MIKOTO_SHIELD = 66
    MIKOTO_ARROW = 67
    MIKOTO_SPEAR = 68
    MIKOTO_ELECTRIC_CONE = 69
    MIKOTO_ELECTRIC_CIRCLE = 70
    MIKOTO_IRON_SAND = 71
    MIKOTO_RAILGUN = 72
    STIYL_RUNE = RUNE
    STIYL_PRIMITIVE_FIRE = 74
    STIYL_FIRE_SWORD = 75
    STIYL_CROSS = 76
    STIYL_FIRE_MAELSTROM = 77
    STIYL_INNOCENTIUS = 78
    KANZAKI_SEVEN_FLASH = 79
    KANZAKI_FIRE = 80
    KANZAKI_WATER = 81
    ACCELERATOR_DEBRIS = 82
    ACCELERATOR_GUST = 83
    ACCELERATOR_QUAKE = 84
    ACCELERATOR_PLASMA = 85
    SISTER_RIFLE_BULLET = PROJECTILE
    SISTER_ELECTRIC_SPEAR = 87
    SISTER_ELECTRIC_FIELD = 88
    SISTER_GRENADE = 89
    SISTER_SNIPER_SHOT = 90
    SISTER_RESTRAINT = 91
    SISTER_FULL_BOOST = 92
    SISTER_CAT = 93
    KUROKO_DART = 94
    TSUCHIMIKADO_BULLET = 95
    TSUCHIMIKADO_BLACK_EFFECT = 96
    TSUCHIMIKADO_ORIGAMI = 97
    TSUCHIMIKADO_HAKKE = 98
    SASHA_SAW = 99
    SASHA_HAMMER = 100
    SASHA_VARIANT_TOOL = 101
    SASHA_PLIERS = 102
    SASHA_WATER_PILLAR = 103
    SASHA_WATER_PILLAR_WIDE = 104
    SASHA_WATER_PILLAR_RISING = 105
    SASHA_WATER_WAVE = 106
    SASHA_WATERFALL = 107
    SASHA_ICE_PILLAR = 108
    SASHA_WATER_WINGS = 109
    ORIANA_FIRE_SHOT = 110
    ORIANA_WATER_SHOT = 111
    ORIANA_EARTH_SHOT = 112
    ORIANA_WIND_SHOT = 113
    ORIANA_PLACED_TRAP = 114
    ORIANA_FIRE_TRAP = 115
    ORIANA_WATER_TRAP = 116
    ORIANA_EARTH_TRAP = 117
    ORIANA_WIND_TRAP = 118
    ORIANA_LIGHT = 119
    ITSUWA_WATER_MAGIC = 120
    ITSUWA_WIND_MAGIC = 121
    ITSUWA_SHICHIKYO = 122
    KAZAKIRI_FEATHER_TRAP = 123
    KAZAKIRI_FEATHER_PROJECTILE = 124
    KAZAKIRI_CARPET = 125
    KAZAKIRI_FLAPPING = 126
    KAZAKIRI_COCOON = 127
    KAZAKIRI_LIGHT_STREAM = 128
    ACQUA_ICE_JAVELIN = 129
    ACQUA_WATER_TAIL = 130
    ACQUA_WATER_HAMMER = 131
    ACQUA_WATER_DOME = 132
    MUGINO_SINGLE_BEAM = 133
    MUGINO_SILICON_DISK = 134
    MUGINO_SHIELD = 135
    MUGINO_DIFFUSION = 136
    MUGINO_WIDE_BEAM = 137
    INDEX_CAT = 138
    LAST_ORDER_CHARGE = 139
    LAST_ORDER_CATCH = 140
    LAST_ORDER_SURROUND = 141
    TSUCHIMIKADO_ORIGAMI_NORTH = 142
    TSUCHIMIKADO_ORIGAMI_WEST = 143
    TSUCHIMIKADO_ORIGAMI_SOUTH = 144
    TSUCHIMIKADO_ORIGAMI_EAST = 145
    KUROKO_CROSS_DART = 146

    AUDIO_BAND_FIRST = 160
    AUDIO_BAND_LAST = 171


class ArenaOwner(IntEnum):
    UNKNOWN = 0
    SELF = 1
    OPPONENT = 2
    NEUTRAL = 3


class ArenaPhase(IntEnum):
    UNKNOWN = 0
    IDLE = 1
    STARTUP = 2
    ACTIVE = 3
    RECOVERY = 4
    HIT = 5
    DISAPPEARING = 6
    SCREEN_OBSERVED = 7


class ArenaVisibility(IntEnum):
    UNKNOWN = 0
    VISIBLE = 1
    OCCLUDED = 2
    OFFSCREEN = 3
    REMOVED = 4


ARENA_ATTACHMENT_KIND_OFFSET = 64
ARENA_HISTORY = _HISTORY
ARENA_CATEGORY_FIELDS = ("kind", "owner", "phase", "visibility")
ARENA_CATEGORY_SIZES = (257, len(ArenaOwner), 257, len(ArenaVisibility))
ARENA_FEATURE_FIELDS = (
    "relative_x", "relative_y", "relative_z", "velocity_x", "velocity_y", "velocity_z", "radius", "quantity",
)
_EMBEDDING_WIDTHS = (12, 4, 8, 4)
_OBJECT_WIDTH = 48
_TEMPORAL_WIDTH = 48
_NUMERIC_WIDTH = 2 * len(ARENA_FEATURE_FIELDS)
_POOL_WIDTH = 2 * (_OBJECT_WIDTH + _NUMERIC_WIDTH) + 1
_CONTROL_INITIAL_GAP = 4.0


class ArenaActorCritic(nn.Module):
    """Learn arena-object contributions while keeping the base action interface."""

    def __init__(self, base: _ActorCritic, *, category_sizes=ARENA_CATEGORY_SIZES, freeze_base=True,
                 action_version=LEGACY_CONTROL_VERSION, uses_round_memory=False, uses_opponent_style=False):
        super().__init__()
        if len(category_sizes) != len(ARENA_CATEGORY_FIELDS) or any(
            type(size) is not int or size < 2 for size in category_sizes
        ):
            raise ValueError("Provide an unknown entry and at least one known entry per arena category")
        if type(action_version) is not int or action_version not in (LEGACY_CONTROL_VERSION, ARENA_CONTROL_VERSION):
            raise ValueError("Unknown arena control version")
        if uses_round_memory and action_version != ARENA_CONTROL_VERSION:
            raise ValueError("Round memory uses the Arena V2 controls")
        if uses_opponent_style and not uses_round_memory:
            raise ValueError("Opponent-style retrieval requires round memory")
        self.action_version = action_version
        self.uses_round_memory = uses_round_memory
        self.uses_opponent_style = uses_opponent_style

        self.base = deepcopy(base)
        if freeze_base:
            self.base.requires_grad_(False)

        self.object_embeddings = nn.ModuleList(
            nn.Embedding(size, width, padding_idx=0)
            for size, width in zip(category_sizes, _EMBEDDING_WIDTHS, strict=True)
        )
        self.object_encoder = nn.Sequential(
            nn.Linear(sum(_EMBEDDING_WIDTHS) + _NUMERIC_WIDTH, _OBJECT_WIDTH),
            nn.SiLU(),
            nn.Linear(_OBJECT_WIDTH, _OBJECT_WIDTH),
            nn.SiLU(),
        )
        base_output_size = base.actor.out_features + 1
        self.object_fusion = nn.Sequential(
            nn.Linear(_POOL_WIDTH + base_output_size + _FEATURES, _TEMPORAL_WIDTH),
            nn.SiLU(),
        )
        self.object_temporal = nn.GRU(_TEMPORAL_WIDTH, _TEMPORAL_WIDTH, batch_first=True)
        self.object_residual = nn.Linear(_TEMPORAL_WIDTH + _POOL_WIDTH, base_output_size)
        nn.init.zeros_(self.object_residual.weight)
        nn.init.zeros_(self.object_residual.bias)
        if action_version == ARENA_CONTROL_VERSION:
            self.control_head = nn.Linear(_TEMPORAL_WIDTH + _POOL_WIDTH, len(ARENA_CONTROL_ACTIONS) - len(BUTTONS))
            nn.init.zeros_(self.control_head.weight)
            nn.init.zeros_(self.control_head.bias)
        if uses_round_memory:
            self.round_memory = nn.Sequential(
                nn.Linear(ROUND_MEMORY_WIDTH, 64), nn.SiLU(),
                nn.Linear(64, len(ARENA_CONTROL_ACTIONS) + 1),
            )
            nn.init.zeros_(self.round_memory[-1].weight)
            nn.init.zeros_(self.round_memory[-1].bias)
        if uses_opponent_style:
            action_count = len(ARENA_CONTROL_ACTIONS)
            self.opponent_style = nn.Sequential(
                nn.Linear(STYLE_WIDTH + action_count + _FEATURES, 64), nn.SiLU(),
                nn.Linear(64, action_count + 1),
            )
            nn.init.zeros_(self.opponent_style[-1].weight)
            nn.init.zeros_(self.opponent_style[-1].bias)
            self.requires_grad_(False)
            self.opponent_style.requires_grad_(True)
        self.to(device=base.actor.weight.device, dtype=base.actor.weight.dtype)
        self.train(base.training)

    def _with_extended_controls(self, logits, context=None, has_objects=None):
        if self.action_version == LEGACY_CONTROL_VERSION:
            return logits
        prior = logits.detach().amax(dim=-1, keepdim=True) - _CONTROL_INITIAL_GAP
        if context is None:
            controls = prior.expand(-1, self.control_head.out_features)
        else:
            controls = torch.where(has_objects[:, None], prior + self.control_head(context), prior)
        return torch.cat((logits, controls), dim=-1)

    def _with_round_memory(self, logits, value, features, memory):
        if memory is None:
            return logits, value
        memory = memory.to(logits)
        residual = self.round_memory(memory[:, :ROUND_MEMORY_WIDTH])
        logits, value = logits + residual[:, :-1], value + residual[:, -1]
        if self.uses_opponent_style:
            style = memory[:, ROUND_MEMORY_WIDTH:]
            confidence = style[:, :1].clamp(0, 1)
            adjustment = self.opponent_style(torch.cat((style, logits, features[:, -1].to(logits)), dim=-1))
            logits = logits + confidence * adjustment[:, :-1]
            value = value + confidence[:, 0] * adjustment[:, -1]
        return logits, value

    def forward(
        self, categories: torch.Tensor, features: torch.Tensor,
        arena_categories: torch.Tensor | None = None, arena_features: torch.Tensor | None = None,
        arena_present: torch.Tensor | None = None, round_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate padded objects, eight numeric fields and presence over [B,T,N].

        Use oldest-first observations for up to four decisions. Owner IDs are
        unknown, self, opponent, neutral in that order. Visibility IDs are
        unknown, visible, occluded, offscreen, removed. Kind and phase IDs use
        ArenaKind and ArenaPhase, with room for producer-specific subtypes.
        World positions are relative to the observing fighter, in arena units.
        Screen-position kinds and SCREEN_OBSERVED attachment rows instead use
        normalized PSP pixel coordinates.
        Non-finite numeric fields mean unknown; a true mask entry may have
        unknown fields. Removed or last-seen objects can have true mask entries
        while they are explicitly observed or tracked. False entries are padding.
        """
        logits, value = self.base(categories, features)
        if self.uses_round_memory != (round_memory is not None):
            raise ValueError("Round memory must match the policy architecture")
        if round_memory is not None:
            width = ROUND_MEMORY_WIDTH + (STYLE_WIDTH if self.uses_opponent_style else 0)
            if round_memory.shape != (logits.shape[0], width) or not round_memory.is_floating_point():
                raise ValueError("Expected one round memory vector per decision")
        if arena_categories is None and arena_features is None and arena_present is None:
            return self._with_round_memory(self._with_extended_controls(logits), value, features, round_memory)

        if (
            arena_categories is None or arena_features is None or arena_present is None
            or arena_categories.ndim != 4 or arena_categories.shape[-1] != len(ARENA_CATEGORY_FIELDS)
            or arena_categories.dtype != torch.long or arena_categories.shape[0] != logits.shape[0]
            or not 1 <= arena_categories.shape[1] <= ARENA_HISTORY or arena_categories.shape[2] < 1
            or arena_features.shape != (*arena_categories.shape[:3], len(ARENA_FEATURE_FIELDS))
            or not arena_features.is_floating_point()
            or arena_present.shape != arena_categories.shape[:3] or arena_present.dtype != torch.bool
        ):
            raise ValueError("Expected matching arena object categories, numeric fields, and padding mask")

        present = arena_present.to(device=logits.device)
        category_ids = arena_categories.to(device=logits.device).masked_fill(~present[..., None], 0)
        numeric = arena_features.to(device=logits.device, dtype=logits.dtype)
        known = torch.isfinite(numeric) & present[..., None]
        geometry = torch.cat((numeric.masked_fill(~known, 0).asinh(), known.to(dtype=logits.dtype)), dim=-1)
        objects = self.object_encoder(torch.cat((
            *(embedding(category_ids[..., i]) for i, embedding in enumerate(self.object_embeddings)),
            geometry,
        ), dim=-1))
        # Preserve direct signed geometry alongside learned object and motion cues.
        objects = torch.cat((objects, geometry), dim=-1)

        counts = present.sum(dim=2, keepdim=True)
        mean = objects.masked_fill(~present[..., None], 0).sum(dim=2) / counts.clamp_min(1)
        maximum = objects.masked_fill(~present[..., None], torch.finfo(objects.dtype).min).amax(dim=2)
        maximum = maximum.masked_fill(counts == 0, 0)
        pooled = torch.cat((mean, maximum, counts.to(dtype=logits.dtype).log1p()), dim=-1)
        context = torch.cat((logits, value[:, None], features[:, -1]), dim=-1)
        context = context[:, None].expand(-1, present.shape[1], -1)
        frames = self.object_fusion(torch.cat((pooled, context), dim=-1))
        _, hidden = self.object_temporal(frames)
        updated_context = torch.cat((hidden[0], pooled[:, -1]), dim=-1)
        residual = self.object_residual(updated_context)

        has_objects = present.any(dim=(1, 2))
        logits = torch.where(has_objects[:, None], logits + residual[:, :-1], logits)
        logits = self._with_extended_controls(logits, updated_context, has_objects)
        value = torch.where(has_objects, value + residual[:, -1], value)
        return self._with_round_memory(logits, value, features, round_memory)
