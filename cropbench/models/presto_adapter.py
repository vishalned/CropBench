from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from einops import repeat
from loguru import logger
from torch import nn

from .presto import Encoder as PrestoEncoder
from .presto import FinetuningHead, month_to_tensor, permute_data


def _lower(x: str) -> str:
    return x.lower().strip()


class TokenizerAdapter(nn.Module):
    """
    CropFM-style tokenizer adapter:
    - bridge input dim -> pretrained tokenizer input dim
    - add residual delta in embedding space
    """

    def __init__(self, in_features: int, pretrained_features: int, embedding_dim: int):
        super().__init__()
        self.bridge = nn.Linear(in_features, pretrained_features)
        self.adapter = nn.Sequential(
            nn.Linear(in_features, 32), nn.GELU(), nn.Linear(32, embedding_dim)
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, x: torch.Tensor, pretrained_tokenizer_layer: nn.Module) -> torch.Tensor:
        return pretrained_tokenizer_layer(self.bridge(x)) + self.adapter(x)


class PrestoAdapterEncoder(PrestoEncoder):
    """
    Simpler adapter encoder:
    - loops over downstream modalities (like CropFM)
    - mapped+matching dim: reuse pretrained projection
    - mapped+mismatch dim: use adapter over pretrained projection
    - unmapped modality: create and use new projection
    """

    def __init__(
        self,
        *,
        modalities_config: Dict[str, Any],
        embedding_size: int = 128,
        channel_embed_ratio: float = 0.25,
        month_embed_ratio: float = 0.25,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        num_heads: int = 8,
        max_sequence_length: int = 24,
    ):
        super().__init__(
            embedding_size=embedding_size,
            channel_embed_ratio=channel_embed_ratio,
            month_embed_ratio=month_embed_ratio,
            depth=depth,
            mlp_ratio=mlp_ratio,
            num_heads=num_heads,
            max_sequence_length=max_sequence_length,
        )
        self.embedding_size = embedding_size
        self.modality_dims: Dict[str, int] = modalities_config.get("modality_dims") or {}
        self.modality_mapping: Dict[str, str] = modalities_config.get("modality_mapping") or {}

        # Base pretrained projections to reuse by role.
        self.role_to_pretrained_tokenizer = nn.ModuleDict(
            {
                "sentinel2": self.eo_patch_embed["S2_RGB"],  # representative pretrained S2 projection
                "agera5": self.eo_patch_embed["ERA5"],
                "era5": self.eo_patch_embed["ERA5"],
                "meteo": self.eo_patch_embed["ERA5"],
                "srtm": self.eo_patch_embed["SRTM"],
                "soil": self.eo_patch_embed["SRTM"],
                "ndvi": self.eo_patch_embed["NDVI"],
                "sentinel1": self.eo_patch_embed["S1"],
                "s1": self.eo_patch_embed["S1"],
            }
        )

        # Modality-specific tokenizers/adapters.
        self.tokenizers = nn.ModuleDict()
        self.adapters = nn.ModuleDict()

        for mod_name, in_dim in self.modality_dims.items():
            mapped_role = _lower(self.modality_mapping.get(mod_name, mod_name))
            base_tok = (
                self.role_to_pretrained_tokenizer[mapped_role]
                if mapped_role in self.role_to_pretrained_tokenizer
                else None
            )

            if base_tok is None:
                # Unmapped / unknown role: create a new tokenizer.
                self.tokenizers[mod_name] = nn.Linear(in_dim, self.embedding_size)
                continue

            # Reuse pretrained tokenizer when possible.
            self.tokenizers[mod_name] = base_tok
            if in_dim != base_tok.in_features:
                self.adapters[mod_name] = TokenizerAdapter(
                    in_features=in_dim,
                    pretrained_features=base_tok.in_features,
                    embedding_dim=self.embedding_size,
                )

        # Modality embedding for downstream modalities + fallback bucket.
        self.modality_to_idx = {name: idx for idx, name in enumerate(self.modality_dims.keys())}
        self.modality_to_idx["_unknown_"] = len(self.modality_to_idx)
        channel_dim = self.channel_embed.embedding_dim
        self.downstream_modality_embed = nn.Embedding(len(self.modality_to_idx), channel_dim)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        month: int | torch.Tensor = 0,
        latlons: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_dict = permute_data(x_dict)  # (B,F,T)->(B,T,F), (B,F)->(B,1,F)
        first = next(iter(x_dict.values()))
        device = first.device
        B, T_ref = first.shape[0], first.shape[1]

        months = month_to_tensor(month, B, T_ref, device)
        month_embedding_ref = self.month_embed(months)
        positional_embedding_ref = repeat(
            self.pos_embed[:, :T_ref, :], "b t d -> (repeat b) t d", repeat=B
        )

        all_tokens = []
        for mod_name, data in x_dict.items():
            data = torch.nan_to_num(data, nan=0.0)
            Bm, Tm, _ = data.shape
            if Bm != B:
                raise ValueError(f"Batch mismatch for modality {mod_name}: {Bm} != {B}")

            if mod_name in self.adapters:
                tokens = self.adapters[mod_name](data, self.tokenizers[mod_name])
            elif mod_name in self.tokenizers:
                tokens = self.tokenizers[mod_name](data)
            else:
                # Modality was not in config; create a temporary projection-like behavior using zeros.
                # This keeps runtime robust while encouraging explicit config entries.
                logger.warning(f"Modality '{mod_name}' not found in modalities_config; ignoring.")
                continue

            mod_idx = self.modality_to_idx.get(mod_name, self.modality_to_idx["_unknown_"])
            channel_embedding = self.downstream_modality_embed(
                torch.tensor(mod_idx, device=device, dtype=torch.long)
            )
            channel_embedding = repeat(channel_embedding, "d -> b t d", b=B, t=Tm)

            month_embedding = month_embedding_ref[:, :Tm, :]
            pos_embedding = positional_embedding_ref[:, :Tm, :]
            tokens = tokens + torch.cat((month_embedding, channel_embedding, pos_embedding), dim=-1)
            all_tokens.append(tokens)

        if len(all_tokens) == 0:
            raise ValueError("No modalities produced tokens. Check modalities_config and input x_dict.")

        x = torch.cat(all_tokens, dim=1)

        if latlons is None:
            latlons = torch.zeros(B, 2, device=device)
        latlon_tokens = self.latlon_embed(self.cartesian(latlons)).unsqueeze(1)
        x = torch.cat((latlon_tokens, x), dim=1)

        for blk in self.blocks:
            x = blk(x)
        return self.norm(x.mean(dim=1))


class PrestoFineTuningAdapterModel(nn.Module):
    def __init__(
        self,
        *,
        encoder_embedding_size: int = 128,
        channel_embed_ratio: float = 0.25,
        month_embed_ratio: float = 0.25,
        encoder_depth: int = 2,
        mlp_ratio: float = 4.0,
        encoder_num_heads: int = 8,
        decoder_embedding_size: int = 128,
        decoder_depth: int = 2,
        decoder_num_heads: int = 8,
        max_sequence_length: int = 24,
        num_classes: int = 1,
        modalities_config: Dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.modality_dims = modalities_config.get("modality_dims") or {}
        self.modality_mapping = modalities_config.get("modality_mapping") or {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = PrestoAdapterEncoder(
            modalities_config=modalities_config,
            embedding_size=encoder_embedding_size,
            channel_embed_ratio=channel_embed_ratio,
            month_embed_ratio=month_embed_ratio,
            depth=encoder_depth,
            mlp_ratio=mlp_ratio,
            num_heads=encoder_num_heads,
            max_sequence_length=max_sequence_length,
        )
        self.encoder.pos_embed.requires_grad_(False)
        self.encoder.month_embed.requires_grad_(False)
        self.head = FinetuningHead(hidden_size=encoder_embedding_size, num_classes=num_classes)

    def debug_backbone(self, ckpt_path: str | None = None) -> None:
        logger.debug("========== PrestoFineTuningAdapterModel Debug ==========")
        logger.debug("[Modalities]")
        for name, dim in self.modality_dims.items():
            mapped = self.modality_mapping.get(name, name)
            has_adapter = name in self.encoder.adapters
            mapped_role = _lower(mapped)
            uses_pretrained = mapped_role in self.encoder.role_to_pretrained_tokenizer
            source = "pretrained" if uses_pretrained else "new"
            logger.debug(
                f"  - {name:16s} dim={dim:2d} mapped_to={mapped:10s} "
                f"adapter={has_adapter} source={source}"
            )
        if self.encoder.adapters:
            logger.debug("[Adapters]")
            for mod_name, adapter in self.encoder.adapters.items():
                logger.debug(
                    f"  - {mod_name:16s}: bridge in={adapter.bridge.in_features}, "
                    f"pretrained_in={adapter.bridge.out_features}"
                )
        else:
            logger.debug("[Adapters] none")
        logger.debug("[Tokenizer usage]")
        for name in self.modality_dims.keys():
            if name in self.encoder.tokenizers:
                tok = self.encoder.tokenizers[name]
                if isinstance(tok, nn.Linear):
                    logger.debug(
                        f"  - {name:16s}: Linear(in={tok.in_features}, out={tok.out_features})"
                    )
                else:
                    logger.debug(f"  - {name:16s}: {tok.__class__.__name__}")
        logger.debug("[Trainable params]")

        def count_params(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        def count_trainable(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        logger.debug(
            f"  - encoder : {count_trainable(self.encoder):,}/{count_params(self.encoder):,}"
        )
        logger.debug(
            f"  - adapters: {count_trainable(self.encoder.adapters):,}/{count_params(self.encoder.adapters):,}"
        )
        logger.debug(
            f"  - head    : {count_trainable(self.head):,}/{count_params(self.head):,}"
        )
        logger.debug(
            f"  - total   : {count_trainable(self):,}/{count_params(self):,}"
        )

        if ckpt_path is not None:
            logger.debug(f"[Checkpoint comparison] {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            raw_state = ckpt.get("state_dict", ckpt)

            cleaned = {}
            for k, v in raw_state.items():
                k_clean = k.replace("model.", "").replace("tokenizer.", "").replace("backbone.", "")
                cleaned[k_clean] = v

            model_state = self.state_dict()
            loaded = 0
            total = 0
            for k, tensor in model_state.items():
                total += tensor.numel()
                if k in cleaned and cleaned[k].shape == tensor.shape:
                    loaded += tensor.numel()
            pct = 100.0 * loaded / total if total > 0 else 0.0
            logger.debug(f"  matched params from ckpt: {loaded:,}/{total:,} ({pct:.1f}%)")
        if ckpt_path is not None:
            logger.debug(f"[Checkpoint loaded from] {ckpt_path}")
        logger.debug("========================================================")

    @torch.no_grad()
    def load_from_checkpoint(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_state = ckpt.get("state_dict", ckpt)
        model_state = self.state_dict()

        # CropFM-style filtered loading: only keys that exist and match in shape.
        new_state = {}
        for k, v in raw_state.items():
            k_clean = k.replace("model.", "").replace("tokenizer.", "").replace("backbone.", "")
            if k_clean in model_state and v.shape == model_state[k_clean].shape:
                new_state[k_clean] = v

        self.load_state_dict(new_state, strict=False)
        logger.debug(
            f"Loaded {len(new_state)} out of {len(raw_state)} tensors from {ckpt_path}"
        )

    def freeze_all(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def freeze_adapters(self) -> None:
        for p in self.encoder.adapters.parameters():
            p.requires_grad = False

    def unfreeze_adapters(self) -> None:
        for p in self.encoder.adapters.parameters():
            p.requires_grad = True

    def freeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = True

    def encode(self, x: Dict[str, torch.Tensor], extras: Dict[str, Any]) -> torch.Tensor:
        _ = extras  # kept for interface compatibility
        return self.encoder(x_dict=x, month=0, latlons=None)

    def forward(self, x: Dict[str, torch.Tensor], extras: Dict[str, Any]) -> torch.Tensor:
        return self.head(self.encode(x, extras))