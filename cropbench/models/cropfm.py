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
    backbone.load_from_cropfm_checkpoint("path/to/cropmae_checkpoint.ckpt")

    features = backbone(batch)   # (B, embedding_dim)
"""

import math
from typing import Dict, List, Optional, Any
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
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.use_pos_embedding = use_pos_embedding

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


class TokenizerAdapter(nn.Module):
    """
    Residual Adapter for tokenizers.
    Projects new input dimension to pretrained dimension and adds a learnable delta.
    """

    def __init__(self, in_features: int, pretrained_features: int, embedding_dim: int):
        super().__init__()
        # 1. The Bridge: Maps your new variables (e.g. 7) to pretrained ones (e.g. 8)
        self.bridge = nn.Linear(in_features, pretrained_features)

        # 2. The Residual Adapter: Learns the "tiny change" in the data distribution
        self.adapter = nn.Sequential(
            nn.Linear(in_features, 32), nn.GELU(), nn.Linear(32, embedding_dim)
        )

        # Initialize adapter to ZERO so we start with 100% pretrained behavior
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(
        self, x: torch.Tensor, pretrained_tokenizer_layer: nn.Module
    ) -> torch.Tensor:
        # base_token uses pretrained frozen weights via the bridge
        base_token = pretrained_tokenizer_layer(self.bridge(x))
        # adapter_token adds the fine-tuning specific adjustment
        return base_token + self.adapter(x)


class CropFMBackbonePooled(nn.Module):
    """
    Innovative CropFM Backbone with Tokenizer Adapters and Metadata Handling.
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
        # Maps {finetune_name: pretrain_name}
        **kwargs: Any,
    ):
        super().__init__()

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
        self.adapters = nn.ModuleDict()

        for finetune_name, in_dim in self.modality_dims.items():
            # Find which pretrained modality this maps to
            pretrain_name = self.modality_mapping.get(finetune_name, finetune_name)
            target_dim = pretrained_dims.get(pretrain_name, in_dim)

            # The base tokenizer layer (will load weights from checkpoint)
            self.tokenizers[pretrain_name] = nn.Linear(target_dim, embedding_dim)

            # If dimensions mismatch, create an adapter
            if in_dim != target_dim:
                self.adapters[finetune_name] = TokenizerAdapter(
                    in_dim, target_dim, embedding_dim
                )
                # print(f"-> Created Adapter for {finetune_name} ({in_dim} -> {target_dim})")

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
        )
        self.head = nn.Linear(embedding_dim, num_classes)
        self._initialize_weights()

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
        - modalities, mappings, adapters
        - tokenizers
        - parameter counts
        - (optionally) which parts were initialized from a checkpoint

        Assumes checkpoint keys are similar to original CropFM (may contain 'model.' / 'tokenizer.' prefixes).
        """

        logger.debug("========== CropFMBackbonePooled Debug ==========")

        # 1) Modalities + mapping + adapters
        logger.debug("[Modalities]")
        for name, dim in self.modality_dims.items():
            pretrain = self.modality_mapping.get(name, "None")
            has_adapter = name in self.adapters
            logger.debug(
                f"  - {name:12s} -> pretrain='{pretrain:12s}', dim={dim}, adapter={has_adapter}"
            )

        # 2) Adapters
        if self.adapters:
            logger.debug("[Adapters]")
            for finetune_name, adapter in self.adapters.items():
                bridge = adapter.bridge
                logger.debug(
                    f"  - {finetune_name:12s}: "
                    f"bridge in_features={bridge.in_features}, "
                    f"pretrained_features={bridge.out_features}"
                )
        else:
            logger.debug("[Adapters] none")

        # 3) Tokenizers
        logger.debug("[Tokenizers]")
        for name, tok in self.tokenizers.items():
            w = tok.weight
            logger.debug(f"  - {name:12s}: Linear(in={w.shape[1]}, out={w.shape[0]})")

        # 4) Parameter counts
        def count_params(mod):
            return sum(p.numel() for p in mod.parameters())

        logger.debug("[Parameter counts]")
        logger.debug(f"  - encoder : {count_params(self.encoder):,}")
        logger.debug(f"  - head    : {count_params(self.head):,}")
        if self.adapters:
            logger.debug(f"  - adapters: {count_params(self.adapters):,}")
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
                "adapters": defaultdict(lambda: {"from_ckpt": 0, "total": 0}),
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
                elif k.startswith("adapters."):
                    m = re.match(r"adapters\.([^\.]+)\.", k)
                    ad_name = m.group(1) if m else "<unknown>"
                    d = stats["adapters"][ad_name]
                    d["total"] += tensor.numel()
                    if k in cleaned and cleaned[k].shape == tensor.shape:
                        d["from_ckpt"] += tensor.numel()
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

            # Adapters: usually new, but we still report
            logger.debug("Adapters:")
            if stats["adapters"]:
                for name, d in stats["adapters"].items():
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
    def load_from_cropfm_checkpoint(self, ckpt_path: str):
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
        for p in self.adapters.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze tokenizer + encoder."""
        for p in self.tokenizers.parameters():
            p.requires_grad = True
        for p in self.encoder.parameters():
            p.requires_grad = True
        for p in self.adapters.parameters():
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

    def freeze_adapters(self) -> None:
        for p in self.adapters.parameters():
            p.requires_grad = False

    def unfreeze_adapters(self) -> None:
        for p in self.adapters.parameters():
            p.requires_grad = True

    def freeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = True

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
        self, x_dict: Dict[str, torch.Tensor], extras: Dict[str, Any]
    ) -> torch.Tensor:
        tokens_list = []
        x_dict = self._permute_data(
            x_dict
        )  # permute data to (B, T, F) or (B, 1, F) - for temporal and static modalities respectively
        for mod_name, data in x_dict.items():
            data = torch.nan_to_num(data, nan=0.0)

            pretrain_name = self.modality_mapping.get(mod_name, mod_name)

            # Use adapter if mismatch exists, otherwise use base tokenizer
            if mod_name in self.adapters:
                mod_tokens = self.adapters[mod_name](
                    data, self.tokenizers[pretrain_name]
                )
            else:
                mod_tokens = self.tokenizers[pretrain_name](data)
            tokens_list.append(mod_tokens)

        tokens = torch.cat(tokens_list, dim=1)
        week_idx, is_temp, mod_idx = self._build_sequence_metadata(x_dict, extras)

        encoded = self.encoder(
            tokens, week_indices=week_idx, is_temporal=is_temp, modality_indices=mod_idx
        )
        return encoded.mean(dim=1)

    def forward(self, x_dict, extras):
        return self.head(self.encode(x_dict, extras))
