"""
Self-contained CropFM finetuning backbone (no other CropBench ``cropfm`` / ``single_script`` modules).

:class:`CropFMBackboneFT` is decoder-free (external ``cropfm`` ``ModalityTokenizer`` +
``EncoderWithCLS``), supports MAE vs contrastive checkpoints, CLS/mean pooling, and checkpoint
loading.

**Config modes**

- **Standard** (``modality_list`` or flat modality dict): tokenizer input sizes come from config,
  same as the old ``single_script_ft`` flow.
- **Pretrain-aligned** (config includes ``modality_dims``): tokenizer input widths use the same
  fixed ``PRETRAINED_DIMS`` table as ``cropfm.py``; optional ``modality_mapping``,
  ``feature_mapping`` / ``downstream_features``, and ``extras_latlon_mapping`` match
  ``cropbench.models.cropfm``-style finetuning.

External dependency: ``cropfm`` package (``cropfm.models.arch.mae``, ``mae_worldcereal_dual``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from loguru import logger
from omegaconf import DictConfig
from torch import nn

from cropfm.models.arch.mae import ModalityTokenizer
from cropfm.models.arch.mae_worldcereal_dual import EncoderWithCLS

# ---------------------------------------------------------------------------
# Pretrained channel order (feature alignment) and fixed tokenizer widths
# ---------------------------------------------------------------------------

CROPFM_PRETRAINED_MODALITIES: Dict[str, List[str]] = {
    "sentinel2": [
        "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"
    ],
    "sentinel1": ["VV", "VH"],
    "agera5": [
        "Precipitation_Flux",
        "Vapour_Pressure_Mean_24h",
        "Temperature_Air_2m_Max_24h",
        "Temperature_Air_2m_Min_24h",
        "Temperature_Air_2m_Mean_24h",
        "Solar_Radiation_Flux",
        "Wind_Speed_10m_Mean_24h",
        "Derived_Relative_Humidity_2m_Max_24h",
    ],
    "fapar": ["FAPAR", "LAI"],
    "soil": [
        "clay_0-5cm",
        "clay_5-15cm",
        "clay_15-30cm",
        "nitrogen_0-5cm",
        "nitrogen_5-15cm",
        "nitrogen_15-30cm",
        "phh20_0-5cm",
        "phh20_5-15cm",
        "phh20_15-30cm",
        "soc_0-5cm",
        "soc_5-15cm",
        "soc_15-30cm",
    ],
    "elevation": ["elevation", "slope"],
    "encoded_coordinates": ["lon_sin", "lon_cos", "lat_sin", "lat_cos"],
}

# Same table as ``cropbench.models.cropfm`` CropFMBackbonePooled ``pretrained_dims`` (lines 522–530).
PRETRAINED_DIMS: Dict[str, int] = {
    "sentinel2": 12,
    "sentinel1": 2,
    "agera5": 8,
    "fapar": 2,
    "soil": 12,
    "elevation": 2,
    "encoded_coordinates": 4,
}


def lat_lon_degrees_to_encoded_coordinates_tensor(
    lat_deg: torch.Tensor, lon_deg: torch.Tensor
) -> torch.Tensor:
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


class CropFMBackboneFT(nn.Module):
    """
    Finetuning backbone for multiple CropFM pretraining variants (decoder-free).

    Use **standard** ``modality_list`` / flat modality config, or **pretrain-aligned** config
    with ``modality_dims`` + ``modality_mapping`` (see module docstring).
    """

    DEFAULT_TEMPORAL_MODALITIES = ["agera5", "sentinel1", "sentinel2", "fapar"]
    DEFAULT_STATIC_MODALITIES = [
        "soil",
        "elevation",
        "worldcereal_cropmask",
        "worldcereal_cropcalendar",
        "encoded_coordinates",
    ]

    def __init__(
        self,
        modalities_config: Dict[str, Any],
        model_family: str = "mae",
        pooling: str = "cls",
        embedding_dim: int = 256,
        encoder_depth: int = 6,
        encoder_num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_sequence_length: int = 1000,
        use_pos_embedding: bool = True,
        encoder_attention: DictConfig | None = None,
        temporal_modalities: Optional[List[str]] = None,
        static_modalities: Optional[List[str]] = None,
        exclude_modalities: Optional[List[str]] = None,
        include_projection_head: bool = False,
        projection_dim: int = 256,
    ):
        super().__init__()

        self.model_family = model_family
        self.pooling = pooling
        self.include_projection_head = include_projection_head

        if self.pooling not in {"cls", "mean"}:
            raise ValueError(f"Unsupported pooling '{self.pooling}'. Use 'cls' or 'mean'.")
        if self.model_family not in {"mae", "no_mae_contrastive"}:
            raise ValueError(
                f"Unsupported model_family '{self.model_family}'. "
                "Use 'mae' or 'no_mae_contrastive'."
            )

        self.temporal_modalities = self.modalities_config["temporal_modalities"] or [
            "agera5",
            "sentinel1",
            "sentinel2",
            "fapar",
        ]

        self.static_modalities = static_modalities or self.DEFAULT_STATIC_MODALITIES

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
            pretrain_name = self.modality_mapping.get(finetune_name, finetune_name)
            target_dim = pretrained_dims.get(pretrain_name, in_dim)
            self.tokenizers[pretrain_name] = nn.Linear(target_dim, embedding_dim)

        self.modality_to_idx = {m: i for i, m in enumerate(pretrained_dims.keys())}
        
        self.encoder = EncoderWithCLS(
            embedding_dim=embedding_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            max_sequence_length=max_sequence_length,
            use_pos_embedding=use_pos_embedding,
            num_modalities=len(pretrained_dims),
            attention_config=encoder_attention,
            use_cls_token=(self.pooling == "cls"),
        )
        self.visual_proj = (
            nn.Linear(embedding_dim, projection_dim) if self.include_projection_head else None
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        def _init(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0.0)
                nn.init.constant_(m.weight, 1.0)

        self.apply(_init)

    @staticmethod
    def _get_state_dict(
        ckpt_path: str, map_location: str | torch.device = "cpu"
    ) -> Dict[str, torch.Tensor]:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        return ckpt.get("state_dict", ckpt)

    @torch.no_grad()
    def load_from_cropfm_checkpoint(
        self,
        ckpt_path: str,
        map_location: str | torch.device = "cpu",
        strict: bool = False,
        load_projection_head: bool = False,
    ) -> None:
        state_dict = self._get_state_dict(ckpt_path=ckpt_path, map_location=map_location)

        allowed_prefixes = ["tokenizer.", "encoder."]
        if load_projection_head and self.visual_proj is not None:
            allowed_prefixes.append("visual_proj.")

        candidate_state: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                k = k[len("model.") :]
            if any(k.startswith(prefix) for prefix in allowed_prefixes):
                candidate_state[k] = v

        model_state = self.state_dict()
        filtered: Dict[str, torch.Tensor] = {}
        skipped_missing: List[str] = []
        skipped_shape: Dict[str, Tuple[torch.Size, torch.Size]] = {}

        for k, v in candidate_state.items():
            if k not in model_state:
                skipped_missing.append(k)
                continue
            if v.shape != model_state[k].shape:
                skipped_shape[k] = (v.shape, model_state[k].shape)
                continue
            filtered[k] = v

        self.load_state_dict(filtered, strict=strict)

        print(
            f"[CropFMBackboneFT] Loaded {len(filtered)} keys from checkpoint "
            f"({ckpt_path})."
        )
        if skipped_missing:
            print(
                f"[CropFMBackboneFT] Skipped {len(skipped_missing)} keys not present "
                f"in model (example: {skipped_missing[:5]})."
            )
        if skipped_shape:
            examples = list(skipped_shape.items())[:5]
            detail = "\n".join(
                f"  - {k}: ckpt {s_ckpt} vs model {s_model}"
                for k, (s_ckpt, s_model) in examples
            )
            print(
                f"[CropFMBackboneFT] Skipped {len(skipped_shape)} keys due to shape mismatch:\n"
                f"{detail}"
            )

    def _extract_downstream_feature_order(
        self, mod_name: str, extras: Dict[str, Any]
    ) -> Optional[List[str]]:
        if mod_name in self.downstream_features:
            return self.downstream_features[mod_name]
        fg = extras.get("feature_groupings") if isinstance(extras, dict) else None
        if isinstance(fg, dict) and mod_name in fg:
            return fg[mod_name]
        if isinstance(fg, list) and fg and isinstance(fg[0], dict) and mod_name in fg[0]:
            return fg[0][mod_name]
        return None

    def _align_modality_features(
        self,
        mod_name: str,
        data: torch.Tensor,
        extras: Dict[str, Any],
    ) -> Tuple[torch.Tensor, bool]:
        explicit_feature_map = self.feature_mapping.get(mod_name) or {}
        pretrain_name = self.modality_mapping.get(mod_name, mod_name)
        pretrained_feature_order = CROPFM_PRETRAINED_MODALITIES.get(pretrain_name)
        if not pretrained_feature_order:
            return data, False

        pretrained_to_idx = {feat: i for i, feat in enumerate(pretrained_feature_order)}
        B, T, _ = data.shape
        aligned = torch.zeros(
            B, T, len(pretrained_feature_order), dtype=data.dtype, device=data.device
        )

        downstream_feature_order = self._extract_downstream_feature_order(mod_name, extras)

        if not downstream_feature_order:
            if data.shape[-1] == len(pretrained_feature_order):
                return data, True
            return aligned, False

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
        batch_tensors: Dict[str, torch.Tensor],
        extras: Any,
    ) -> Dict[str, torch.Tensor]:
        if not self._finetune_modality_dims or self._extras_latlon_mapping is None:
            return batch_tensors
        cfg = self._extras_latlon_mapping
        mod_name = cfg["modality_name"]
        lat_key = cfg["latitude_key"]
        lon_key = cfg["longitude_key"]
        if not batch_tensors:
            return batch_tensors
        first = next(iter(batch_tensors.values()))
        B = first.shape[0]
        device = first.device
        gathered = gather_lat_lon_from_extras(extras, lat_key, lon_key, B, device)
        if gathered is None:
            return batch_tensors
        lats, lons = gathered
        enc = lat_lon_degrees_to_encoded_coordinates_tensor(lats, lons).to(dtype=first.dtype)
        out = dict(batch_tensors)
        out[mod_name] = enc
        return out

    def _prepare_inputs(
        self,
        batch: Dict[str, Dict[str, Any]],
        extras: Optional[Any] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        if not self._finetune_modality_dims:
            data_dict: Dict[str, torch.Tensor] = {}
            valid_mask_dict: Dict[str, Optional[torch.Tensor]] = {}
            for modality, m_dict in batch.items():
                if modality not in self.modality_to_idx:
                    continue
                data = m_dict["data"]
                if data.dim() == 2:
                    data = data.unsqueeze(1)
                data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
                data_dict[modality] = data
                valid_mask = m_dict.get("valid_mask", None)
                if valid_mask is not None and valid_mask.dim() == 1:
                    valid_mask = valid_mask.unsqueeze(0).expand(data.shape[0], -1)
                valid_mask_dict[modality] = valid_mask
            if len(data_dict) == 0:
                raise ValueError("No usable modalities found in batch for this backbone.")
            return data_dict, valid_mask_dict

        extras_dict: Dict[str, Any] = extras if isinstance(extras, dict) else {}
        data_dict = {}
        valid_mask_dict = {}

        for down_name, m_dict in batch.items():
            if down_name not in self._finetune_modality_dims:
                continue
            data = m_dict["data"]
            if data.dim() == 3:
                data = data.permute(0, 2, 1)
            elif data.dim() == 2:
                data = data.unsqueeze(1)
            else:
                raise ValueError(f"Expected (B,F,T) or (B,F), got {data.shape}")
            data = torch.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
            aligned, matched_any = self._align_modality_features(down_name, data, extras_dict)
            if not matched_any and self.skip_modality_if_no_feature_matches:
                continue
            pre_name = self.modality_mapping.get(down_name, down_name)
            if pre_name not in self.modality_to_idx:
                continue
            if pre_name in data_dict:
                raise ValueError(
                    f"Multiple downstream modalities map to pretrain '{pre_name}'. "
                    "Use one downstream per pretrain name."
                )
            data_dict[pre_name] = aligned
            valid_mask = m_dict.get("valid_mask", None)
            if valid_mask is not None and valid_mask.dim() == 1:
                valid_mask = valid_mask.unsqueeze(0).expand(aligned.shape[0], -1)
            valid_mask_dict[pre_name] = valid_mask

        data_dict = self._inject_encoded_coordinates_from_extras(data_dict, extras)
        if len(data_dict) == 0:
            raise ValueError(
                "No usable modalities after alignment. Check modality_mapping and feature_mapping."
            )
        return data_dict, valid_mask_dict

    def _build_sequence_metadata(
        self,
        data_dict: Dict[str, torch.Tensor],
        batch_dict: Dict[str, Dict[str, Any]],
        extras: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = next(iter(data_dict.values())).shape[0]
        device = next(iter(data_dict.values())).device
        N_total = sum(t.shape[1] for t in data_dict.values())

        week_indices = torch.zeros(B, N_total, dtype=torch.long, device=device)
        is_temporal = torch.zeros(B, N_total, dtype=torch.bool, device=device)
        modality_indices = torch.zeros(B, N_total, dtype=torch.long, device=device)

        if not self._finetune_modality_dims:
            start = 0
            for modality, modality_data in data_dict.items():
                T = modality_data.shape[1]
                end = start + T
                mod_idx = self.modality_to_idx.get(modality, 0)
                modality_indices[:, start:end] = mod_idx
                if modality in self.temporal_modalities:
                    is_temporal[:, start:end] = True
                    week_info = batch_dict.get(modality, {}).get("week_indices", None)
                    if week_info is not None:
                        if isinstance(week_info, torch.Tensor):
                            w = week_info
                        else:
                            w = torch.as_tensor(week_info, device=device)
                        if w.dim() == 1:
                            w = w.unsqueeze(0).expand(B, -1)
                        elif w.shape[0] != B:
                            w = w[:B]
                        week_indices[:, start:end] = w.to(device)
                start = end
            return week_indices, is_temporal, modality_indices

        pre_to_down: Dict[str, List[str]] = {}
        for dn, pn in self.modality_mapping.items():
            pre_to_down.setdefault(pn, []).append(dn)
        for dn in self._finetune_modality_dims:
            pn = self.modality_mapping.get(dn, dn)
            pre_to_down.setdefault(pn, []).append(dn)

        extras_dict = extras if isinstance(extras, dict) else {}
        date_info = extras_dict.get("date")
        start = 0
        for modality, modality_data in data_dict.items():
            T = modality_data.shape[1]
            end = start + T
            modality_indices[:, start:end] = self.modality_to_idx.get(modality, 0)

            if modality in self._pretrain_temporal:
                is_temporal[:, start:end] = True
                week_info = None
                for dn in pre_to_down.get(modality, [modality]):
                    if dn in batch_dict and batch_dict[dn].get("week_indices") is not None:
                        week_info = batch_dict[dn]["week_indices"]
                        break
                if week_info is not None:
                    if isinstance(week_info, torch.Tensor):
                        w = week_info
                    else:
                        w = torch.as_tensor(week_info, device=device)
                    if w.dim() == 1:
                        w = w.unsqueeze(0).expand(B, -1)
                    elif w.shape[0] != B:
                        w = w[:B]
                    week_indices[:, start:end] = w.to(device)
                elif date_info is not None:
                    dates = (
                        date_info
                        if isinstance(date_info, torch.Tensor)
                        else torch.as_tensor(date_info, device=device)
                    )
                    month = (dates % 10000) // 100
                    day = dates % 100
                    day_of_year = (month - 1) * 30.5 + day
                    weeks = torch.clamp((day_of_year // 7).long(), 0, 51)
                    week_indices[:, start:end] = (
                        weeks if weeks.dim() > 1 else weeks.unsqueeze(0).expand(B, -1)
                    )
            start = end

        return week_indices, is_temporal, modality_indices

    def forward_features(
        self,
        batch: Dict[str, Dict[str, Any]],
        extras: Optional[Any] = None,
    ) -> torch.Tensor:
        data_dict, valid_mask_dict = self._prepare_inputs(batch, extras=extras)
        tokens = self.tokenizer(data_dict, valid_mask_dict)
        week_indices, is_temporal, modality_indices = self._build_sequence_metadata(
            data_dict=data_dict,
            batch_dict=batch,
            extras=extras,
        )
        encoded = self.encoder(
            tokens,
            week_indices=week_indices,
            is_temporal=is_temporal,
            modality_indices=modality_indices,
        )
        if self.pooling == "cls":
            return encoded[:, 0, :]
        return encoded.mean(dim=1)

    def forward(
        self,
        batch: Dict[str, Any],
        extras: Optional[Any] = None,
    ) -> torch.Tensor:
        first = next(iter(batch.values()), None)
        if first is not None and isinstance(first, dict) and "data" in first:
            return self.forward_features(batch, extras=extras)
        nested = {k: {"data": v} for k, v in batch.items() if isinstance(v, torch.Tensor)}
        return self.forward_features(nested, extras=extras)

    def forward_projected(
        self,
        batch: Dict[str, Any],
        extras: Optional[Any] = None,
    ) -> torch.Tensor:
        if self.visual_proj is None:
            raise RuntimeError(
                "Projection head is disabled. Set include_projection_head=True."
            )
        return self.visual_proj(self.forward(batch, extras=extras))

    def freeze_all(self) -> None:
        for p in self.tokenizer.parameters():
            p.requires_grad = False
        for p in self.encoder.parameters():
            p.requires_grad = False
        if self.visual_proj is not None:
            for p in self.visual_proj.parameters():
                p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.tokenizer.parameters():
            p.requires_grad = True
        for p in self.encoder.parameters():
            p.requires_grad = True
        if self.visual_proj is not None:
            for p in self.visual_proj.parameters():
                p.requires_grad = True

    def freeze_tokenizer(self) -> None:
        for p in self.tokenizer.parameters():
            p.requires_grad = False

    def freeze_encoder(self) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
