"""
CropFM encoder backbone with mean pooling over tokens.

This file is self-contained: it defines the tokenizer, transformer encoder,
and a `CropFMBackbonePooled` module that:
  - takes a CropFM-style input batch,
  - runs it through tokenizer + encoder,
  - returns a global feature vector via mean pooling across tokens.

Usage:

    backbone = CropFMBackbonePooled(
        modalities_config=modalities_cfg,
        embedding_dim=256,
        encoder_depth=8,
        encoder_num_heads=8,
    )
    backbone.load_from_checkpoint("path/to/cropmae_checkpoint.ckpt")

    features = backbone(batch)   # (B, embedding_dim)
"""

import math
from typing import Dict, List, Optional, Any, Union
from loguru import logger

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import re
from collections import defaultdict

# ---------------------------------------------------------------------------
# Positional and week encodings
# ---------------------------------------------------------------------------


CROPFM_PRETRAINED_MODALITIES = {
    "sentinel2": [
        "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"
    ],
    "sentinel1": [
        "VV", "VH"
    ],
    "agera5": [
        "Precipitation_Flux", "Vapour_Pressure_Mean_24h", 
        "Temperature_Air_2m_Max_24h", "Temperature_Air_2m_Min_24h", "Temperature_Air_2m_Mean_24h", 
        "Solar_Radiation_Flux", "Wind_Speed_10m_Mean_24h", "Derived_Relative_Humidity_2m_Max_24h"
    ],
    "fapar": [
        'FAPAR', 'LAI'
    ],
    "soil": [
        "clay_0-5cm", "clay_5-15cm", "clay_15-30cm",
        "nitrogen_0-5cm", "nitrogen_5-15cm", "nitrogen_15-30cm",
        "phh20_0-5cm", "phh20_5-15cm", "phh20_15-30cm",
        "soc_0-5cm", "soc_5-15cm", "soc_15-30cm",
    ],
    "elevation": [
        "elevation", "slope"
    ],
    "encoded_coordinates": [
        "lon_sin", "lon_cos", "lat_sin", "lat_cos"
    ],
}


def lat_lon_degrees_to_encoded_coordinates_tensor(
    lat_deg: torch.Tensor, lon_deg: torch.Tensor
) -> torch.Tensor:
    """
    Latitude/longitude in degrees -> (lon_sin, lon_cos, lat_sin, lat_cos), matching
    ``CROPFM_PRETRAINED_MODALITIES['encoded_coordinates']`` channel order.
    """
    lat_rad = lat_deg * (math.pi / 180.0)
    lon_rad = lon_deg * (math.pi / 180.0)
    return torch.stack(
        [
            torch.sin(lon_rad),
            torch.cos(lon_rad),
            torch.sin(lat_rad),
            torch.cos(lat_rad),
        ],
        dim=-1,
    )


def gather_lat_lon_from_extras(
    extras: Any,
    lat_key: str,
    lon_key: str,
    batch_size: int,
    device: torch.device,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """
    Collect batched latitude/longitude (degrees) from extras.

    Supports ``extras`` as a dict of batched tensors (typical after default
    ``torch.utils.data.default_collate``) or a ``list[dict]`` of per-sample
    metadata (e.g. uncollated extras).
    """
    if extras is None:
        return None

    if isinstance(extras, list):
        if len(extras) != batch_size:
            logger.debug(
                "extras list length {} != batch size {}; skipping lat/lon from extras",
                len(extras),
                batch_size,
            )
            return None
        try:
            lats = [float(e[lat_key]) for e in extras]
            lons = [float(e[lon_key]) for e in extras]
        except (KeyError, TypeError, ValueError):
            return None
        lat_t = torch.tensor(lats, device=device, dtype=torch.float32)
        lon_t = torch.tensor(lons, device=device, dtype=torch.float32)
        return lat_t, lon_t

    if isinstance(extras, dict):
        if lat_key not in extras or lon_key not in extras:
            return None
        lat = extras[lat_key]
        lon = extras[lon_key]
        if isinstance(lat, torch.Tensor) and isinstance(lon, torch.Tensor):
            lat_t = lat.to(device=device, dtype=torch.float32).reshape(-1)
            lon_t = lon.to(device=device, dtype=torch.float32).reshape(-1)
        else:
            lat_t = torch.as_tensor(lat, dtype=torch.float32, device=device).reshape(-1)
            lon_t = torch.as_tensor(lon, dtype=torch.float32, device=device).reshape(-1)
        if lat_t.shape[0] != batch_size:
            logger.debug(
                "extras lat/lon length {} != batch size {}; skipping lat/lon from extras",
                lat_t.shape[0],
                batch_size,
            )
            return None
        return lat_t, lon_t

    return None


def get_sinusoid_encoding_table(
    positions: int | List[int],
    d_hid: int,
    T: int = 10000,
) -> torch.Tensor:
    if isinstance(positions, int):
        positions = list(range(positions))

    def cal_angle(position: int, hid_idx: int) -> float:
        return position / (T ** (2 * (hid_idx // 2) / d_hid))

    def get_posi_angle_vec(position: int) -> List[float]:
        return [cal_angle(position, hid_j) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_posi_angle_vec(pos_i) for pos_i in positions])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table)


def get_week_encoding_table(
    weeks: int | List[int],
    d_hid: int,
    num_weeks: int = 52,
) -> torch.Tensor:
    if isinstance(weeks, int):
        weeks = list(range(weeks))

    def get_week_angle_vec(week: int) -> List[float]:
        angle = 2 * math.pi * week / num_weeks
        vec: List[float] = []
        for hid_j in range(d_hid):
            if hid_j % 2 == 0:
                vec.append(math.sin(angle))
            else:
                vec.append(math.cos(angle))
        return vec

    week_table = np.array([get_week_angle_vec(week_i) for week_i in weeks])
    return torch.FloatTensor(week_table)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class ModalityTokenizer(nn.Module):
    def __init__(self, modality_dims: Dict[str, int], embedding_dim: int):
        super().__init__()
        self.modality_dims = modality_dims
        self.embedding_dim = embedding_dim

        self.tokenizers = nn.ModuleDict(
            {
                modality_name: nn.Linear(mod_dim, embedding_dim)
                for modality_name, mod_dim in modality_dims.items()
            }
        )
        self.non_valid_mask_tokens = nn.ParameterDict(
            {
                modality_name: nn.Parameter(torch.randn(1, embedding_dim) * 0.02)
                for modality_name in modality_dims.keys()
            }
        )

    def forward(
        self,
        x: Dict[str, torch.Tensor],
        valid_mask_dict: Dict[str, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        tokens: List[torch.Tensor] = []
        for modality_name, modality_data in x.items():
            if modality_name not in self.tokenizers:
                raise ValueError(f"Modality {modality_name} not found in tokenizers")

            B, T, D = modality_data.shape
            modality_flat = modality_data.reshape(B * T, D)
            modality_tokens = self.tokenizers[modality_name](modality_flat)
            modality_tokens = modality_tokens.reshape(B, T, self.embedding_dim)

            valid_mask = valid_mask_dict.get(modality_name, None)
            if valid_mask is not None and modality_name in self.non_valid_mask_tokens:
                if isinstance(valid_mask, np.ndarray):
                    valid_mask = torch.from_numpy(valid_mask).to(
                        device=modality_tokens.device,
                        dtype=torch.bool,
                    )
                if valid_mask.dim() == 1:
                    valid_mask = valid_mask.unsqueeze(0).expand(B, -1)

                invalid_mask = ~valid_mask
                invalid_mask_expanded = invalid_mask.unsqueeze(-1)
                mask_token = self.non_valid_mask_tokens[modality_name]
                mask_token_expanded = mask_token.view(1, 1, -1).expand(B, T, -1)

                modality_tokens = torch.where(
                    invalid_mask_expanded,
                    mask_token_expanded,
                    modality_tokens,
                )
            tokens.append(modality_tokens)

        return torch.cat(tokens, dim=1)


# ---------------------------------------------------------------------------
# Transformer components
# ---------------------------------------------------------------------------


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: type[nn.Module] = nn.GELU,
        bias: bool = True,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fast_attn = hasattr(F, "scaled_dot_product_attention")

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if self.fast_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Encoder and pooled backbone
# ---------------------------------------------------------------------------


class Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        max_sequence_length: int = 1000,
        use_pos_embedding: bool = True,
        num_modalities: int = 8,
        use_cls_token: bool = False,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_pos_embedding = use_pos_embedding
        self.use_cls_token = use_cls_token

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embedding_dim)

        if use_pos_embedding:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, max_sequence_length, embedding_dim),
                requires_grad=False,
            )
            pos_embed = get_sinusoid_encoding_table(
                self.pos_embed.shape[1],
                self.pos_embed.shape[-1],
            )
            self.pos_embed.data.copy_(pos_embed)

        self.week_embed = nn.Parameter(
            torch.zeros(52, embedding_dim),
            requires_grad=False,
        )
        week_embed = get_week_encoding_table(52, embedding_dim, num_weeks=52)
        self.week_embed.data.copy_(week_embed)

        self.modality_embed = nn.Embedding(num_modalities, embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        week_indices: Optional[torch.Tensor] = None,
        is_temporal: Optional[torch.Tensor] = None,
        modality_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape

        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
            if week_indices is not None:
                cls_week = torch.zeros(B, 1, dtype=week_indices.dtype, device=week_indices.device)
                week_indices = torch.cat((cls_week, week_indices), dim=1)
            if is_temporal is not None:
                cls_temporal = torch.zeros(B, 1, dtype=is_temporal.dtype, device=is_temporal.device)
                is_temporal = torch.cat((cls_temporal, is_temporal), dim=1)
            if modality_indices is not None:
                cls_mod = torch.zeros(B, 1, dtype=modality_indices.dtype, device=modality_indices.device)
                modality_indices = torch.cat((cls_mod, modality_indices), dim=1)
            
            N = x.shape[1]

        if self.use_pos_embedding:
            seq_len = N
            if seq_len <= self.pos_embed.shape[1]:
                pos_emb = self.pos_embed[:, :seq_len, :]
                if is_temporal is not None:
                    pos_emb = pos_emb * is_temporal.unsqueeze(-1).float()
                x = x + pos_emb

        if week_indices is not None:
            week_emb = self.week_embed[week_indices]
            if is_temporal is not None:
                week_emb = week_emb * is_temporal.unsqueeze(-1).float()
            x = x + week_emb

        if modality_indices is not None:
            modality_emb = self.modality_embed(modality_indices)
            x = x + modality_emb

        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class CropFMBackbonePooled(nn.Module):
    """
    Innovative CropFM Backbone with Pretrained Tokenizers and Metadata Handling.
    """

    def __init__(
        self,
        num_classes: int,
        modalities_config: Dict[str, Any],
        embedding_dim: int = 256,
        encoder_depth: int = 4,
        encoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_sequence_length: int = 512,
        use_pos_embedding: bool = True,
        finetune_method: str = "full", # or -> linear_probing, lora, rf, xgboost, full
        rf_n_estimators: int = 500,
        rf_max_samples: Optional[Union[int, float]] = 50000,
        rf_n_jobs: int = -1,
        **kwargs: Any,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.finetune_method = finetune_method
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_samples = rf_max_samples
        self.rf_n_jobs = rf_n_jobs

        # 1. Parse Modality Config
        self.modalities_config = modalities_config
        self.modality_dims = self.modalities_config["modality_dims"]

        self.modality_mapping = self.modalities_config["modality_mapping"] or {}
        self.temporal_modalities = self.modalities_config["temporal_modalities"] or [
            "agera5",
            "sentinel1",
            "sentinel2",
            "fapar",
        ]

        # Optional: feature-level alignment from downstream channel names to
        # pretrained channel names (enables partial variable matching).
        #
        # When provided for a downstream modality (e.g. "meteo"), we build a
        # pretrained-shaped vector using the pretrained channel order and
        # fill missing/unmatched downstream channels with 0. If nothing
        # matches, we can optionally skip the modality entirely.
        self.feature_mapping: Dict[str, Dict[str, str]] = (
            self.modalities_config.get("feature_mapping") or {}
        )
        self.downstream_features: Dict[str, List[str]] = (
            self.modalities_config.get("downstream_features") or {}
        )
        self.skip_modality_if_no_feature_matches: bool = bool(
            self.modalities_config.get("skip_modality_if_no_feature_matches", True)
        )

        # Optional: build ``encoded_coordinates`` from extras (e.g. latitude/longitude
        # fields on datasets that expose them in ``extras`` but not as ``x_dict``).
        self.extras_latlon_mapping: Optional[Dict[str, str]] = None
        _elm = self.modalities_config.get("extras_latlon_mapping")
        if _elm:
            self.extras_latlon_mapping = {
                "modality_name": str(_elm["modality_name"]),
                "latitude_key": str(_elm.get("latitude_key", "latitude")),
                "longitude_key": str(_elm.get("longitude_key", "longitude")),
            }

        # 2. Setup Tokenizer & Adapters
        # We define the tokenizers using PRETRAINED dimensions
        pretrained_dims = {
            "sentinel2": 12,
            "sentinel1": 2,
            "agera5": 8,
            "fapar": 2,
            "soil": 12,
            "elevation": 2,
            "encoded_coordinates": 4,
        }

        self.tokenizers = nn.ModuleDict()

        for finetune_name, in_dim in self.modality_dims.items():
            # Find which pretrained modality this maps to
            pretrain_name = self.modality_mapping.get(finetune_name, finetune_name)
            target_dim = pretrained_dims.get(pretrain_name, in_dim)

            # The base tokenizer layer (will load weights from checkpoint)
            self.tokenizers[pretrain_name] = nn.Linear(target_dim, embedding_dim)

        # 3. Encoder & Head
        self.modality_to_idx = {m: i for i, m in enumerate(pretrained_dims.keys())}
        self.encoder = Encoder(
            embedding_dim=embedding_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            max_sequence_length=max_sequence_length,
            use_pos_embedding=use_pos_embedding,
            num_modalities=len(pretrained_dims),
            use_cls_token=False,
        )
        self.head = nn.Linear(embedding_dim, num_classes)
        self._initialize_weights()

        if self.finetune_method == "lora":
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["qkv", "proj", "fc1", "fc2"],
                lora_dropout=0.1,
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, lora_config)
            self.freeze_all()
            for name, param in self.encoder.named_parameters():
                if "lora" in name:
                    param.requires_grad = True
            self.unfreeze_head()
            
        elif self.finetune_method == "linear_probing":
            self.freeze_all()
            self.unfreeze_head()
            
        elif self.finetune_method in ["rf", "xgboost"]:
            self.freeze_all()
            if self.finetune_method == "rf":
                rf_kwargs = {
                    "n_estimators": self.rf_n_estimators,
                    "max_features": 0.3,
                    "n_jobs": self.rf_n_jobs,
                }
                if self.rf_max_samples is not None:
                    rf_kwargs["max_samples"] = self.rf_max_samples
                    rf_kwargs["bootstrap"] = True

                if num_classes > 1:
                    from sklearn.ensemble import RandomForestClassifier
                    self._sklearn_head = RandomForestClassifier(**rf_kwargs)
                else:
                    from sklearn.ensemble import RandomForestRegressor
                    self._sklearn_head = RandomForestRegressor(**rf_kwargs)
            else:
                import xgboost as xgb
                if num_classes > 1:
                    self._sklearn_head = xgb.XGBClassifier()
                else:
                    self._sklearn_head = xgb.XGBRegressor()

    def _initialize_weights(self):
        # Standard xavier init for new layers (adapters/head)
        self.apply(
            lambda m: (
                nn.init.xavier_uniform_(m.weight) if isinstance(m, nn.Linear) else None
            )
        )

    def reinit_tokenizer(self) -> None:
        """
        Reinitialize tokenizer projections and mask tokens from scratch.

        Useful when loading a pretrained checkpoint whose tokenizer semantics
        (e.g. variables per modality) do not match the current task: the
        encoder can still reuse pretrained weights, while the tokenizer is
        reset for the new configuration.
        """
        for m in self.tokenizer.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        # non_valid_mask_tokens are learned embeddings per modality; match the
        # original initialization scheme (normal with std 0.02).
        for p in self.tokenizer.non_valid_mask_tokens.values():
            nn.init.normal_(p, mean=0.0, std=0.02)

    def debug_backbone(self, ckpt_path: str | None = None) -> None:
        """
        Print a high-level debug summary of:
        - modalities, mappings
        - tokenizers
        - parameter counts
        - (optionally) which parts were initialized from a checkpoint

        Assumes checkpoint keys are similar to original CropFM (may contain 'model.' / 'tokenizer.' prefixes).
        """

        logger.debug("========== CropFMBackbonePooled Debug ==========")

        # 1) Modalities + mapping
        logger.debug("[Modalities]")
        for name, dim in self.modality_dims.items():
            pretrain = self.modality_mapping.get(name, "None")
            logger.debug(
                f"  - {name:12s} -> pretrain='{pretrain:12s}', dim={dim}"
            )

        # 2) Feature mapping coverage
        logger.debug("[Feature mapping coverage]")
        for mod_name, _down_dim in self.modality_dims.items():
            pretrain_name = self.modality_mapping.get(mod_name, mod_name)
            pretrained_feature_order = CROPFM_PRETRAINED_MODALITIES.get(pretrain_name)
            if not pretrained_feature_order:
                logger.debug(
                    f"  - {mod_name:12s} -> pretrain='{pretrain_name:12s}': "
                    "unknown pretrained feature order (will be skipped if not implemented)"
                )
                continue

            explicit_map = self.feature_mapping.get(mod_name) or {}
            downstream_order = self.downstream_features.get(mod_name)
            pretrained_len = len(pretrained_feature_order)

            if explicit_map:
                mapped_pretrained = [
                    v for v in explicit_map.values() if v in pretrained_feature_order
                ]
                unique_mapped_pretrained = sorted(set(mapped_pretrained))

                if downstream_order:
                    matched_downstream = [
                        d
                        for d in downstream_order
                        if d in explicit_map
                        and explicit_map[d] in pretrained_feature_order
                    ]
                    likely_kept = len(matched_downstream) > 0
                    logger.debug(
                        f"  - {mod_name:12s} -> pretrain='{pretrain_name:12s}': "
                        f"explicit mapping keys={len(explicit_map)}, "
                        f"matched_downstream={matched_downstream} -> likely_kept={likely_kept}"
                    )
                else:
                    logger.debug(
                        f"  - {mod_name:12s} -> pretrain='{pretrain_name:12s}': "
                        f"explicit mapping keys={len(explicit_map)}, "
                        f"valid_pretrained_channels={unique_mapped_pretrained}"
                    )
            else:
                # No explicit mapping: we only keep if downstream channel count
                # equals pretrained channel count (positional alignment).
                likely_kept = _down_dim == pretrained_len
                logger.debug(
                    f"  - {mod_name:12s} -> pretrain='{pretrain_name:12s}': "
                    f"no feature_mapping; positional_kept={likely_kept} "
                    f"(down_dim={_down_dim}, pretrained_dim={pretrained_len})"
                )

        # 2) Tokenizers
        logger.debug("[Tokenizers]")
        for name, tok in self.tokenizers.items():
            w = tok.weight
            logger.debug(f"  - {name:12s}: Linear(in={w.shape[1]}, out={w.shape[0]})")

        # 3) Parameter counts
        def count_params(mod):
            return sum(p.numel() for p in mod.parameters())

        logger.debug("[Parameter counts]")
        logger.debug(f"  - encoder : {count_params(self.encoder):,}")
        logger.debug(f"  - head    : {count_params(self.head):,}")
        logger.debug(f"  - total   : {count_params(self):,}")

        # 5) Optional checkpoint-level summary
        if ckpt_path is not None:
            logger.debug(f"[Checkpoint comparison] {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            raw_state = ckpt.get("state_dict", ckpt)

            # Clean prefixes to line up with your model.load_from_cropfm_checkpoint
            cleaned = {}
            for k, v in raw_state.items():
                k_clean = k
                k_clean = k_clean.replace("model.", "")
                k_clean = k_clean.replace("tokenizer.", "")
                # optionally strip other known prefixes, e.g. "backbone."
                k_clean = k_clean.replace("backbone.", "")
                cleaned[k_clean] = v

            model_state = self.state_dict()

            # Helper: ignore biases if you don't use/store them for the encoder
            def is_encoder_bias(key: str) -> bool:
                return key.startswith("encoder.") and key.endswith(".bias")

            # Aggregate stats per top-level component
            stats = {
                "encoder": {"from_ckpt": 0, "total": 0},
                "head": {"from_ckpt": 0, "total": 0},
                "tokenizers": defaultdict(lambda: {"from_ckpt": 0, "total": 0}),
                "other": {"from_ckpt": 0, "total": 0},
            }

            for k, tensor in model_state.items():
                # classify key
                if k.startswith("encoder."):
                    group = "encoder"
                    if is_encoder_bias(k):
                        # if you truly never store encoder biases, skip counting them entirely
                        continue
                elif k.startswith("head."):
                    group = "head"
                elif k.startswith("tokenizers."):
                    # tokenizers.<name>.weight / bias
                    # extract tokenizer name between "tokenizers." and next "."
                    m = re.match(r"tokenizers\.([^\.]+)\.", k)
                    tok_name = m.group(1) if m else "<unknown>"
                    d = stats["tokenizers"][tok_name]
                    d["total"] += tensor.numel()
                    if k in cleaned and cleaned[k].shape == tensor.shape:
                        d["from_ckpt"] += tensor.numel()
                    # continue to next key
                    continue
                else:
                    group = "other"

                # aggregate for simple groups
                stats[group]["total"] += tensor.numel()
                if k in cleaned and cleaned[k].shape == tensor.shape:
                    stats[group]["from_ckpt"] += tensor.numel()

            # Print summary

            # Encoder
            enc = stats["encoder"]
            enc_pct = (
                100.0 * enc["from_ckpt"] / enc["total"] if enc["total"] > 0 else 0.0
            )
            logger.debug(
                f"  Encoder: {enc['from_ckpt']:,}/{enc['total']:,} params from ckpt ({enc_pct:.1f}%)"
            )

            # Head
            hd = stats["head"]
            hd_pct = 100.0 * hd["from_ckpt"] / hd["total"] if hd["total"] > 0 else 0.0
            logger.debug(
                f"  Head   : {hd['from_ckpt']:,}/{hd['total']:,} params from ckpt ({hd_pct:.1f}%)"
            )

            # Tokenizers: per pretrain modality
            logger.debug("Tokenizers:")
            if stats["tokenizers"]:
                for name, d in stats["tokenizers"].items():
                    pct = 100.0 * d["from_ckpt"] / d["total"] if d["total"] > 0 else 0.0
                    used = d["from_ckpt"] > 0
                    logger.debug(
                        f"    - {name:12s}: {d['from_ckpt']:,}/{d['total']:,} "
                        f"params from ckpt ({pct:.1f}%), used={used}"
                    )
            else:
                logger.debug("    (none)")

            # Optional: quickly show tokenizer names that exist in ckpt but not in this model
            ckpt_tokenizers = {
                k.split(".")[1]
                for k in cleaned.keys()
                if k.startswith("tokenizer.tokenizers.") or k.startswith("tokenizers.")
            }
            model_tokenizers = set(self.tokenizers.keys())
            unused_tok = sorted(ckpt_tokenizers - model_tokenizers)
            if unused_tok:
                logger.debug("Tokenizers present in ckpt but unused in this model:")
                for name in unused_tok:
                    logger.debug(f"    - {name}")

        logger.debug("=================================================\n")

    @torch.no_grad()
    def load_from_checkpoint(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_state = ckpt.get("state_dict", ckpt)
        model_state = self.state_dict()

        # Remap keys (e.g., model.tokenizer.tokenizers.agera5 -> tokenizers.agera5)
        new_state = {}
        for k, v in raw_state.items():
            k = k.replace("model.", "").replace("tokenizer.", "")
            if k in model_state and v.shape == model_state[k].shape:
                new_state[k] = v

        self.load_state_dict(new_state, strict=False)
        logger.debug(
            f"Loaded {len(new_state)} out of {len(raw_state)} tensors from {ckpt_path}"
        )

    # freezing / unfreezing

    def freeze_all(self) -> None:
        """Freeze tokenizer + encoder (useful for head-only warmup)."""
        for p in self.tokenizers.parameters():
            p.requires_grad = False
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze tokenizer + encoder."""
        for p in self.tokenizers.parameters():
            p.requires_grad = True
        for p in self.encoder.parameters():
            p.requires_grad = True

    def freeze_tokenizer(self) -> None:
        for p in self.tokenizers.parameters():
            p.requires_grad = False

    def unfreeze_tokenizer(self) -> None:
        for p in self.tokenizers.parameters():
            p.requires_grad = True

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = True

    def freeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = True

    def _extract_downstream_feature_order(
        self,
        mod_name: str,
        extras: Dict[str, Any],
        data_last_dim: int,
    ) -> Optional[List[str]]:
        """
        Best-effort extraction of downstream feature order.

        Priority:
          1) explicit `modalities_config.downstream_features[mod_name]`
          2) `extras["feature_groupings"][mod_name]` (if present)
        """
        if mod_name in self.downstream_features:
            order = self.downstream_features[mod_name]
            if len(order) != data_last_dim:
                logger.warning(
                    f"[feature_mapping] downstream_features['{mod_name}'] length "
                    f"({len(order)}) != tensor last-dim ({data_last_dim}). "
                    "Proceeding anyway based on name lookup."
                )
            return order

        fg = extras.get("feature_groupings")
        # Depending on DataLoader collation, this might be a dict or a list[dict].
        if isinstance(fg, dict) and mod_name in fg:
            return fg[mod_name]
        if isinstance(fg, list) and fg:
            if isinstance(fg[0], dict) and mod_name in fg[0]:
                return fg[0][mod_name]

        return None

    def _align_modality_features(
        self,
        mod_name: str,
        data: torch.Tensor,
        extras: Dict[str, Any],
    ) -> tuple[torch.Tensor, bool]:
        """
        Align downstream modality feature channels to pretrained channel order.

        Returns:
          - aligned: tensor shaped like (B, T, F_pretrained)
          - matched_any: whether at least one downstream channel matched a
            pretrained channel.
        """
        # Explicit mapping (downstream feature channel -> pretrained feature).
        # If a downstream variable doesn't appear in this mapping, we ignore it.
        explicit_feature_map = self.feature_mapping.get(mod_name) or {}

        pretrain_name = self.modality_mapping.get(mod_name, mod_name)
        pretrained_feature_order = CROPFM_PRETRAINED_MODALITIES.get(pretrain_name)
        if not pretrained_feature_order:
            return data, False

        pretrained_to_idx = {
            feat_name: i for i, feat_name in enumerate(pretrained_feature_order)
        }

        B, T, _ = data.shape
        aligned = torch.zeros(
            (B, T, len(pretrained_feature_order)),
            dtype=data.dtype,
            device=data.device,
        )

        downstream_feature_order = self._extract_downstream_feature_order(
            mod_name=mod_name,
            extras=extras,
            data_last_dim=data.shape[-1],
        )

        # If we can't determine the downstream channel names:
        # - allow only when channel counts match exactly (positional alignment)
        if not downstream_feature_order:
            if data.shape[-1] == len(pretrained_feature_order):
                return data, True
            return aligned, False

        # If no explicit mapping is provided:
        # - allow only when the modality already matches pretrained length.
        if not explicit_feature_map:
            if data.shape[-1] == len(pretrained_feature_order):
                return data, True
            return aligned, False

        matched_any = False
        for down_idx, down_feat_name in enumerate(downstream_feature_order):
            if down_feat_name not in explicit_feature_map:
                continue
            pre_feat_name = explicit_feature_map[down_feat_name]
            pre_idx = pretrained_to_idx.get(pre_feat_name)
            if pre_idx is None:
                continue
            aligned[..., pre_idx] = data[..., down_idx]
            matched_any = True

        return aligned, matched_any

    def _inject_encoded_coordinates_from_extras(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Any,
    ) -> Dict[str, torch.Tensor]:
        if self.extras_latlon_mapping is None:
            return x_dict
        cfg = self.extras_latlon_mapping
        mod_name = cfg["modality_name"]
        lat_key = cfg["latitude_key"]
        lon_key = cfg["longitude_key"]

        if not x_dict:
            return x_dict
        first = next(iter(x_dict.values()))
        B = first.shape[0]
        device = first.device

        gathered = gather_lat_lon_from_extras(extras, lat_key, lon_key, B, device)
        if gathered is None:
            return x_dict
        lats, lons = gathered
        enc = lat_lon_degrees_to_encoded_coordinates_tensor(lats, lons)
        enc = enc.to(dtype=first.dtype)
        out = dict(x_dict)
        out[mod_name] = enc
        return out

    def _build_sequence_metadata(self, data_dict, extras):
        B = next(iter(data_dict.values())).shape[0]
        N_total = sum([t.shape[1] for t in data_dict.values()])
        device = next(iter(data_dict.values())).device

        week_indices = torch.zeros(B, N_total, dtype=torch.long, device=device)
        is_temporal = torch.zeros(B, N_total, dtype=torch.bool, device=device)
        modality_indices = torch.zeros(B, N_total, dtype=torch.long, device=device)

        start = 0
        for mod_name, mod_data in data_dict.items():
            T = mod_data.shape[1]
            end = start + T

            pretrain_name = self.modality_mapping.get(mod_name, mod_name)
            modality_indices[:, start:end] = self.modality_to_idx.get(pretrain_name, 0)

            if mod_name in self.temporal_modalities:
                is_temporal[:, start:end] = True
                date_info = extras.get("date")
                # Support both a flat shared tensor (e.g. CropHarvest) and a
                # per-modality dict (e.g. CYBench: {"meteo": tensor, "fpar": tensor})
                if isinstance(date_info, dict):
                    date_info = date_info.get(mod_name)
                if date_info is not None:
                    dates = (
                        date_info
                        if isinstance(date_info, torch.Tensor)
                        else torch.as_tensor(date_info, device=device)
                    )
                    # YYYYMMDD -> Week Approx
                    month = (dates % 10000) // 100
                    day = dates % 100
                    day_of_year = (month - 1) * 30.5 + day
                    weeks = torch.clamp((day_of_year // 7).long(), 0, 51)
                    week_indices[:, start:end] = (
                        weeks if weeks.dim() > 1 else weeks.unsqueeze(0).expand(B, -1)
                    )

            start = end
        return week_indices, is_temporal, modality_indices

    def _permute_data(self, x_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        for mod_name, data in x_dict.items():
            if data.dim() == 3:
                x_dict[mod_name] = data.permute(0, 2, 1)
            elif data.dim() == 2:
                x_dict[mod_name] = data.unsqueeze(1)
            else:
                raise ValueError(
                    f"Data must be of shape (B, F, T) or (B, F), got {data.shape}"
                )
        return x_dict

    def encode(
        self, x_dict: Dict[str, torch.Tensor], extras: Any
    ) -> torch.Tensor:
        tokens_list: List[torch.Tensor] = []
        x_dict_used: Dict[str, torch.Tensor] = {}

        # --- added the following lines mainly for yieldsat. It has static modalities that have been repeated
        # --- across timesteps. hence we just choose one timestep
        x_dict = dict(x_dict)
        for mod_name in list(x_dict.keys()):
            data = x_dict[mod_name]
            if (
                mod_name not in self.temporal_modalities
                and data.dim() == 3
                and data.shape[2] > 1
            ):
                x_dict[mod_name] = data[:, :, 0:1]

        x_dict = self._inject_encoded_coordinates_from_extras(x_dict, extras)
        x_dict = self._permute_data(
            x_dict
        )  # permute data to (B, T, F) or (B, 1, F) - for temporal and static modalities respectively

        for mod_name, data in x_dict.items():
            data = torch.nan_to_num(data, nan=0.0)

            aligned, matched_any = self._align_modality_features(
                mod_name=mod_name, data=data, extras=extras
            )

            if not matched_any and self.skip_modality_if_no_feature_matches:
                continue

            pretrain_name = self.modality_mapping.get(mod_name, mod_name)
            if pretrain_name not in self.tokenizers:
                # Downstream modality is mapped to a pretrained modality we don't implement.
                continue

            mod_tokens = self.tokenizers[pretrain_name](aligned)
            x_dict_used[mod_name] = aligned
            tokens_list.append(mod_tokens)

        if not tokens_list:
            raise ValueError(
                "No modalities produced tokens. "
                "Check modalities_config.modality_mapping (and ensure at least one modality "
                "has downstream feature names that match the pretrained feature lists)."
            )

        tokens = torch.cat(tokens_list, dim=1)
        week_idx, is_temp, mod_idx = self._build_sequence_metadata(
            x_dict_used, extras
        )

        encoded = self.encoder(
            tokens, week_indices=week_idx, is_temporal=is_temp, modality_indices=mod_idx
        )

        ### testing purposes
        # return encoded[:, 0, :]
        return encoded.mean(dim=1)

    def forward(self, x_dict, extras):
        return self.head(self.encode(x_dict, extras))

    def fit_features(self, dm, device="cuda", cache_path=None):
        """Fit sklearn models using features extracted from a LightningDataModule.

        Args:
            dm: LightningDataModule with train_dataloader().
            device: Device to run the encoder on.
            cache_path: Optional path to a .npz file. If it exists, features are
                loaded from disk (encoder is skipped). If it does not exist, features
                are computed and saved there for future runs.
        """
        import numpy as np
        from pathlib import Path

        if self.finetune_method not in ["rf", "xgboost"]:
            raise ValueError(f"fit_features() is only meant for rf/xgboost, not {self.finetune_method}")

        # --- Cache hit ---
        if cache_path is not None and Path(cache_path).exists():
            logger.info(f"Loading train features from cache: {cache_path}")
            data = np.load(cache_path)
            X, Y = data["X"], data["Y"]
            self._sklearn_head.fit(X, Y)
            return

        # --- Compute features ---
        self.eval()
        self.to(device)
        train_loader = dm.train_dataloader()
        features, labels = [], []
        with torch.no_grad():
            from tqdm import tqdm
            for batch in tqdm(train_loader):
                x_dict, y, extras = batch
                x_dict_dev = {k: v.to(device) for k, v in x_dict.items()}
                feat = self.encode(x_dict_dev, extras).cpu().numpy()
                features.append(feat)
                labels.append(y.cpu().numpy())
        X = np.concatenate(features, axis=0)
        Y = np.concatenate(labels, axis=0)
        if Y.ndim > 1 and Y.shape[-1] == 1:
            Y = Y.squeeze(-1)

        # --- Save to cache ---
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, X=X, Y=Y)
            logger.info(f"Saved train features to cache: {cache_path}")

        # Ensure max_samples doesn't exceed dataset size for RF
        if self.finetune_method == "rf" and self.rf_max_samples is not None:
            if isinstance(self.rf_max_samples, int) and self.rf_max_samples > len(X):
                self._sklearn_head.set_params(max_samples=len(X))

        self._sklearn_head.fit(X, Y)

    def predict_features(self, dataloader, device="cuda", cache_path=None):
        """Predict using sklearn models on features extracted from a dataloader.

        Args:
            dataloader: DataLoader to extract features from.
            device: Device to run the encoder on.
            cache_path: Optional path to a .npz file. If it exists, features are
                loaded from disk (encoder is skipped). If it does not exist, features
                are computed and saved there for future runs.
        """
        import numpy as np
        from pathlib import Path

        if self.finetune_method not in ["rf", "xgboost"]:
            raise ValueError(f"predict_features() is only meant for rf/xgboost, not {self.finetune_method}")

        # --- Cache hit ---
        if cache_path is not None and Path(cache_path).exists():
            logger.info(f"Loading test features from cache: {cache_path}")
            data = np.load(cache_path)
            X, Y = data["X"], data["Y"]
        else:
            # --- Compute features ---
            self.eval()
            self.to(device)
            features, labels = [], []
            with torch.no_grad():
                for batch in dataloader:
                    x_dict, y, extras = batch
                    x_dict_dev = {k: v.to(device) for k, v in x_dict.items()}
                    feat = self.encode(x_dict_dev, extras).cpu().numpy()
                    features.append(feat)
                    labels.append(y.cpu().numpy())
            X = np.concatenate(features, axis=0)
            Y = np.concatenate(labels, axis=0)

            # --- Save to cache ---
            if cache_path is not None:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_path, X=X, Y=Y)
                logger.info(f"Saved test features to cache: {cache_path}")

        preds = self._sklearn_head.predict(X)
        if hasattr(self._sklearn_head, "predict_proba"):
            probs_raw = self._sklearn_head.predict_proba(X)
            # sklearn's classes_ might be a subset of range(num_classes)
            classes = self._sklearn_head.classes_
            
            if probs_raw.shape[1] < self.num_classes:
                # Pad with zeros for missing classes
                full_probs = np.zeros((probs_raw.shape[0], self.num_classes), dtype=probs_raw.dtype)
                for i, cls_idx in enumerate(classes):
                    if cls_idx < self.num_classes:
                        full_probs[:, cls_idx] = probs_raw[:, i]
                probs = full_probs
            else:
                probs = probs_raw
                
            return torch.tensor(preds), torch.tensor(Y), torch.tensor(probs)
        return torch.tensor(preds), torch.tensor(Y), None
