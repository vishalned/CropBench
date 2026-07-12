"""
Galileo encoder backbone for CropBench.

Self-contained model file that:
  - Loads the pretrained Galileo encoder from a folder (via single_file_galileo.py).
  - Provides a ``GalileoInputMapper`` that converts a CropBench ``x_dict`` +
    ``extras`` into the 4-stream input format expected by Galileo.
  - Exposes ``GalileoBackbone``, which mirrors the interface of
    ``CropFMBackbonePooled`` (encode, forward, fit_features, predict_features,
    freeze_all / unfreeze_all / freeze_head / unfreeze_head) so that
    ``trainer_fm.py`` and ``FMLightningModule`` work unchanged.

Galileo's 4 input streams:
  - space_time  [B, H, W, T, len(SPACE_TIME_BANDS)]:  S1, S2, NDVI
  - time        [B, T, len(TIME_BANDS)]:               ERA5, TC, VIIRS
  - space       [B, H, W, len(SPACE_BANDS)]:           SRTM, DW, WC
  - static      [B, len(STATIC_BANDS)]:                LandScan, location

For non-spatial datasets (e.g. CYBench, CropHarvest) we use H=W=1, patch_size=1.
"""

import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

# ---------------------------------------------------------------------------
# Make single_file_galileo importable without installing the galileo package.
# We add the external_code directory to sys.path at import time.
# ---------------------------------------------------------------------------
_GALILEO_SINGLE_FILE = (
    Path(__file__).resolve().parents[2]  # CropBench root
    / "external_code"
    / "galileo"
    / "single_file_galileo.py"
)

if not _GALILEO_SINGLE_FILE.exists():
    raise ImportError(
        f"single_file_galileo.py not found at {_GALILEO_SINGLE_FILE}. "
        "Please clone the Galileo repo into external_code/galileo first:\n"
        "  git clone https://github.com/nasaharvest/galileo external_code/galileo"
    )

# Dynamically import single_file_galileo as a module
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("single_file_galileo", _GALILEO_SINGLE_FILE)
_sfg = _ilu.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_sfg)  # type: ignore[union-attr]

# Alias frequently-used symbols
GalileoEncoder = _sfg.Encoder
BASE_GSD = _sfg.BASE_GSD

# Band name lists (copied from single_file_galileo for convenience)
SPACE_TIME_BANDS: List[str] = _sfg.SPACE_TIME_BANDS
TIME_BANDS: List[str] = _sfg.TIME_BANDS
SPACE_BANDS: List[str] = _sfg.SPACE_BANDS
STATIC_BANDS: List[str] = _sfg.STATIC_BANDS

SPACE_TIME_BANDS_GROUPS_IDX: "OrderedDict[str, List[int]]" = _sfg.SPACE_TIME_BANDS_GROUPS_IDX
TIME_BAND_GROUPS_IDX: "OrderedDict[str, List[int]]" = _sfg.TIME_BAND_GROUPS_IDX
SPACE_BAND_GROUPS_IDX: "OrderedDict[str, List[int]]" = _sfg.SPACE_BAND_GROUPS_IDX
STATIC_BAND_GROUPS_IDX: "OrderedDict[str, List[int]]" = _sfg.STATIC_BAND_GROUPS_IDX

S1_BANDS: List[str] = _sfg.S1_BANDS
S2_BANDS: List[str] = _sfg.S2_BANDS
ERA5_BANDS: List[str] = _sfg.ERA5_BANDS
TC_BANDS: List[str] = _sfg.TC_BANDS
VIIRS_BANDS: List[str] = _sfg.VIIRS_BANDS
SRTM_BANDS: List[str] = _sfg.SRTM_BANDS
DW_BANDS: List[str] = _sfg.DW_BANDS
WC_BANDS: List[str] = _sfg.WC_BANDS
LANDSCAN_BANDS: List[str] = _sfg.LANDSCAN_BANDS
LOCATION_BANDS: List[str] = _sfg.LOCATION_BANDS

# Default month index (0-indexed; 5 = June) used when no date info is found
DEFAULT_MONTH = 5


# ---------------------------------------------------------------------------
# Pretraining normalization stats (sourced from Galileo's normalization.json)
# Keyed by last-dimension size of the tensor to normalise.
# ---------------------------------------------------------------------------
PRETRAINING_NORMALIZING_DICT: Dict[str, Any] = {
    "13": {  # space_time: len(SPACE_TIME_BANDS) = 13
        "mean": [
            -11.728724389184965, -18.85558188024017,
            1395.3408730676722, 1338.4026921784578, 1343.09883810357,
            1543.8607982512297, 2186.2022069512263, 2525.0932853316694,
            2410.3377187373408, 2750.2854646886753, 2234.911100061487,
            1474.5311266077113, 0.2892116502999044,
        ],
        "std": [
            4.887145774840316, 5.730270320384293,
            917.7041440370853, 913.2988423581528, 1092.678723527555,
            1047.2206083460424, 1048.0101611156767, 1143.6903026819996,
            1098.979177731649, 1204.472755085893, 1145.9774063078878,
            980.2429840007796, 0.2720939024500081,
        ],
    },
    "6": {  # time: len(TIME_BANDS) = 6
        "mean": [
            271.5674963541667, 0.08554303677156568,
            657.3181260091111, 692.1291795806885, 562.781331880633, 1.5647115934036673,
        ],
        "std": [
            79.80828940314429, 0.11669547098151486,
            704.0008695557707, 925.0116126406431, 453.2434022278578, 7.513020170832818,
        ],
    },
    "16": {  # space: len(SPACE_BANDS) = 16
        "mean": [
            673.0152819503361, 5.930092668915115,
            0.10470439140978786, 0.23965913270066183, 0.08158044385860364,
            0.04246976254259546, 0.11304392863520317, 0.17329647890362473,
            0.0698981691616277, 0.12130267132802142, 0.04671318615236216,
            10.973119802517362, 1.0927069179958768, 1.6991394232855903,
            0.03720594618055555, 1.3671352688259548,
        ],
        "std": [
            983.0697298296237, 8.167406789813247,
            0.18771647977504985, 0.2368313455675914, 0.08024268534756586,
            0.04045374496146404, 0.11350342472061795, 0.1279898111718168,
            0.12042341550438586, 0.13602408145504347, 0.043971116096060345,
            31.255340146970997, 10.395974878206689, 12.92380617159917,
            1.9285254295940466, 11.612179775408928,
        ],
    },
    "18": {  # static: len(STATIC_BANDS) = 18
        "mean": [
            188.20315880851746, 0.2804946561574936,
            0.11371652073860168, 0.058778801321983334, 0.10474256777763366,
            0.2396918488264084, 0.08152248692512512, 0.04248040814399719,
            0.11303179881572724, 0.17326324067115784, 0.06998309404850006,
            0.12122812910079957, 0.04671641788482666, 10.98456594619751,
            1.0968475807189941, 1.6947754135131836, 0.03320046615600586,
            1.3602827312469483,
        ],
        "std": [
            1154.5919128300602, 0.5276998078079327,
            0.7021637331734328, 0.36528892213195063, 0.17470213191865785,
            0.20411195416718833, 0.0660782470089761, 0.03380702424871257,
            0.09809195568521663, 0.11292471052124119, 0.09720748930233268,
            0.12912217763726777, 0.0399973913151906, 23.725471823867462,
            5.715238079725388, 9.030481416228312, 0.9950220242487364,
            7.754123862099,
        ],
    },
}


def _apply_normalization(x: torch.Tensor) -> torch.Tensor:
    """Normalize a tensor using the Galileo pretraining stats (inferred from last dim)."""
    key = str(x.shape[-1])
    if key not in PRETRAINING_NORMALIZING_DICT:
        return x
    stats = PRETRAINING_NORMALIZING_DICT[key]
    mean = torch.tensor(stats["mean"], dtype=x.dtype, device=x.device)
    std = torch.tensor(stats["std"], dtype=x.dtype, device=x.device)
    std = std.clamp(min=1e-6)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# GalileoInputMapper
# ---------------------------------------------------------------------------

class GalileoInputMapper:
    """
    Maps a CropBench ``x_dict`` + ``extras`` to Galileo's 4-stream input.

    Configuration (``modalities_config`` dict):
    - ``feature_mapping``: downstream_modality -> {downstream_feat: galileo_band or null}
      e.g. {"meteo": {"tavg": "temperature_2m", "prec": "total_precipitation_sum"}}
    - ``temporal_modalities``: list of modality names that are temporal (shape B,F,T)
    - ``normalize``: bool (default False). If True, applies Galileo pretraining normalization.
    - ``default_month``: int (default 5). Used when no date info found in extras.
    - ``space_time_modalities``: optional list of modality names mapped to space_time stream
    - ``space_modalities``: optional list of modality names mapped to space stream
    - ``time_modalities``: optional list of modality names mapped to time stream
    - ``static_modalities``: optional list of modality names mapped to static stream
    """

    # Map Galileo band names → which list they belong to
    _BAND_TO_STREAM: Dict[str, str] = {
        **{b: "space_time" for b in SPACE_TIME_BANDS},
        **{b: "time" for b in TIME_BANDS},
        **{b: "space" for b in SPACE_BANDS},
        **{b: "static" for b in STATIC_BANDS},
    }

    def __init__(self, modalities_config: Dict[str, Any], max_sequence_length: int = 24):
        self.feature_mapping: Dict[str, Dict[str, Optional[str]]] = (
            modalities_config.get("feature_mapping") or {}
        )
        self.temporal_modalities: List[str] = (
            modalities_config.get("temporal_modalities") or []
        )
        self.normalize: bool = bool(modalities_config.get("normalize", False))
        self.default_month: int = int(modalities_config.get("default_month", DEFAULT_MONTH))
        self.downstream_features: Dict[str, List[str]] = (
            modalities_config.get("downstream_features") or {}
        )
        self.max_sequence_length: int = max_sequence_length

    def _get_downstream_feature_order(
        self, mod_name: str, data_last_dim: int, extras: Any
    ) -> Optional[List[str]]:
        """Return the list of feature names for the last axis of mod_name's tensor."""
        if mod_name in self.downstream_features:
            return self.downstream_features[mod_name]
        fg = extras.get("feature_groupings") if isinstance(extras, dict) else None
        if isinstance(fg, dict) and mod_name in fg:
            return fg[mod_name]
        if isinstance(fg, list) and fg and isinstance(fg[0], dict) and mod_name in fg[0]:
            return fg[0][mod_name]
        return None

    def _extract_months_from_extras(
        self, extras: Any, T: int, device: torch.device, B: int
    ) -> torch.Tensor:
        """
        Extract month indices (0-indexed) from extras["date"].
        Supports YYYYMMDD integer format. Falls back to default_month if unavailable.
        """
        date_info = None
        if isinstance(extras, dict):
            date_info = extras.get("date")
        elif isinstance(extras, list) and extras and isinstance(extras[0], dict):
            date_info = extras[0].get("date")

        if isinstance(date_info, dict):
            # Try to find a temporal modality's dates
            for mod in self.temporal_modalities:
                if mod in date_info:
                    date_info = date_info[mod]
                    break
            else:
                date_info = next(iter(date_info.values()), None)

        if date_info is not None:
            if isinstance(date_info, torch.Tensor):
                dates = date_info
            else:
                try:
                    dates = torch.as_tensor(date_info, dtype=torch.long, device=device)
                except Exception:
                    dates = None

            if dates is not None:
                # Handle both (B, T) and (T,) shapes
                if dates.dim() == 1 and dates.shape[0] == T:
                    # Shape (T,) — same dates for all samples
                    month_raw = (dates % 10000) // 100  # 1-indexed month
                    months = (month_raw - 1).clamp(0, 11).long()  # 0-indexed
                    months = months.unsqueeze(0).expand(B, -1).to(device)
                    return months
                elif dates.dim() == 2 and dates.shape[1] == T:
                    # Shape (B, T)
                    month_raw = (dates % 10000) // 100
                    months = (month_raw - 1).clamp(0, 11).long()
                    return months.to(device)

        # Fallback: constant month
        return torch.full((B, T), self.default_month, dtype=torch.long, device=device)

    def build_galileo_input(
        self,
        x_dict: Dict[str, torch.Tensor],
        extras: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
               torch.Tensor]:
        """
        Convert x_dict (B, F, T) / (B, F) tensors into Galileo's input format.

        x_dict is expected in (B, F, T) layout for temporal modalities (last axis = time)
        and (B, F) for static modalities.

        Returns:
            s_t_x  [B, H, W, T, len(SPACE_TIME_BANDS)]
            sp_x   [B, H, W, len(SPACE_BANDS)]
            t_x    [B, T, len(TIME_BANDS)]
            st_x   [B, len(STATIC_BANDS)]
            s_t_m  [B, H, W, T, len(SPACE_TIME_BANDS_GROUPS_IDX)]  (0=visible, 1=masked)
            sp_m   [B, H, W, len(SPACE_BAND_GROUPS_IDX)]
            t_m    [B, T, len(TIME_BAND_GROUPS_IDX)]
            st_m   [B, len(STATIC_BAND_GROUPS_IDX)]
            months [B, T]
        """
        # Infer batch size and device from x_dict
        first_tensor = next(iter(x_dict.values()))
        B = first_tensor.shape[0]
        device = first_tensor.device
        dtype = first_tensor.dtype

        # Infer T: use the first temporal modality found in x_dict
        T = 1
        for mod_name in self.temporal_modalities:
            if mod_name in x_dict:
                t = x_dict[mod_name]
                # t is (B, F, T)
                if t.dim() == 3:
                    T = t.shape[2]
                break

        # Cap T to the encoder's max_sequence_length to avoid pos-embed overflows
        if T > self.max_sequence_length:
            logger.debug(
                f"[Galileo] Truncating T={T} to max_sequence_length={self.max_sequence_length}. "
                "Use monthly aggregation (T=12) to avoid this."
            )
            T = self.max_sequence_length
            # Truncate time axis of all temporal tensors
            x_dict = {
                k: (v[:, :, -T:] if v.dim() == 3 else v)
                for k, v in x_dict.items()
            }

        H = W = 1  # non-spatial datasets

        # --- Initialise output tensors (all zeros) with full masks (all masked=1) ---
        s_t_x = torch.zeros((B, H, W, T, len(SPACE_TIME_BANDS)), dtype=dtype, device=device)
        s_t_m = torch.ones((B, H, W, T, len(SPACE_TIME_BANDS_GROUPS_IDX)), dtype=dtype, device=device)

        sp_x = torch.zeros((B, H, W, len(SPACE_BANDS)), dtype=dtype, device=device)
        sp_m = torch.ones((B, H, W, len(SPACE_BAND_GROUPS_IDX)), dtype=dtype, device=device)

        t_x = torch.zeros((B, T, len(TIME_BANDS)), dtype=dtype, device=device)
        t_m = torch.ones((B, T, len(TIME_BAND_GROUPS_IDX)), dtype=dtype, device=device)

        st_x = torch.zeros((B, len(STATIC_BANDS)), dtype=dtype, device=device)
        st_m = torch.ones((B, len(STATIC_BAND_GROUPS_IDX)), dtype=dtype, device=device)

        # Pre-compute index maps for fast lookup
        s_t_band_to_idx = {b: i for i, b in enumerate(SPACE_TIME_BANDS)}
        t_band_to_idx = {b: i for i, b in enumerate(TIME_BANDS)}
        sp_band_to_idx = {b: i for i, b in enumerate(SPACE_BANDS)}
        st_band_to_idx = {b: i for i, b in enumerate(STATIC_BANDS)}
        s_t_grp_to_idx = {g: i for i, g in enumerate(SPACE_TIME_BANDS_GROUPS_IDX.keys())}
        t_grp_to_idx = {g: i for i, g in enumerate(TIME_BAND_GROUPS_IDX.keys())}
        sp_grp_to_idx = {g: i for i, g in enumerate(SPACE_BAND_GROUPS_IDX.keys())}
        st_grp_to_idx = {g: i for i, g in enumerate(STATIC_BAND_GROUPS_IDX.keys())}

        # Helper: given a galileo band name, return (stream, band_idx, group_idx)
        def _lookup_band(gal_band: str):
            if gal_band in s_t_band_to_idx:
                # find which group this band belongs to
                grp = next(
                    g for g, idxs in SPACE_TIME_BANDS_GROUPS_IDX.items()
                    if s_t_band_to_idx[gal_band] in idxs
                )
                return "space_time", s_t_band_to_idx[gal_band], s_t_grp_to_idx[grp]
            if gal_band in t_band_to_idx:
                grp = next(
                    g for g, idxs in TIME_BAND_GROUPS_IDX.items()
                    if t_band_to_idx[gal_band] in idxs
                )
                return "time", t_band_to_idx[gal_band], t_grp_to_idx[grp]
            if gal_band in sp_band_to_idx:
                grp = next(
                    g for g, idxs in SPACE_BAND_GROUPS_IDX.items()
                    if sp_band_to_idx[gal_band] in idxs
                )
                return "space", sp_band_to_idx[gal_band], sp_grp_to_idx[grp]
            if gal_band in st_band_to_idx:
                grp = next(
                    g for g, idxs in STATIC_BAND_GROUPS_IDX.items()
                    if st_band_to_idx[gal_band] in idxs
                )
                return "static", st_band_to_idx[gal_band], st_grp_to_idx[grp]
            return None, None, None

        # --- Fill in data from x_dict ---
        for mod_name, data in x_dict.items():
            data = torch.nan_to_num(data, nan=0.0)

            feat_map = self.feature_mapping.get(mod_name) or {}
            if not feat_map:
                # No mapping defined for this modality → skip
                continue

            is_temporal = mod_name in self.temporal_modalities

            # data: (B, F, T) for temporal, (B, F) for static
            if is_temporal and data.dim() == 3:
                # (B, F, T) → we iterate over feature axis
                n_feats = data.shape[1]
            elif data.dim() == 2:
                n_feats = data.shape[1]
            else:
                logger.warning(f"[Galileo] Unexpected shape for modality '{mod_name}': {data.shape}")
                continue

            # Get downstream feature order
            feat_order = self._get_downstream_feature_order(mod_name, n_feats, extras)

            for down_idx, (down_feat, gal_band) in enumerate(feat_map.items()):
                if gal_band is None:
                    continue  # explicitly unmapped

                stream, band_idx, grp_idx = _lookup_band(gal_band)
                if stream is None:
                    logger.warning(f"[Galileo] Band '{gal_band}' not found in any Galileo stream; skipping.")
                    continue

                # Find which index in data corresponds to down_feat
                if feat_order is not None:
                    if down_feat not in feat_order:
                        continue
                    data_feat_idx = feat_order.index(down_feat)
                else:
                    data_feat_idx = down_idx

                if data_feat_idx >= n_feats:
                    continue

                # Extract the feature values
                if is_temporal and data.dim() == 3:
                    # vals: (B, T)
                    vals = data[:, data_feat_idx, :]  # (B, T)
                else:
                    vals = data[:, data_feat_idx]  # (B,)

                # Write into the appropriate tensor and unmask the group
                if stream == "space_time":
                    if is_temporal and vals.dim() == 2:
                        # s_t_x: [B, H=1, W=1, T, C] → fill band_idx channel
                        s_t_x[:, 0, 0, :, band_idx] = vals  # (B, T)
                        s_t_m[:, 0, 0, :, grp_idx] = 0.0
                    else:
                        s_t_x[:, 0, 0, :, band_idx] = vals.unsqueeze(-1).expand(-1, T)
                        s_t_m[:, 0, 0, :, grp_idx] = 0.0

                elif stream == "time":
                    if is_temporal and vals.dim() == 2:
                        t_x[:, :, band_idx] = vals  # (B, T)
                        t_m[:, :, grp_idx] = 0.0
                    else:
                        t_x[:, :, band_idx] = vals.unsqueeze(-1).expand(-1, T)
                        t_m[:, :, grp_idx] = 0.0

                elif stream == "space":
                    # Static spatial band — use the first timestep value
                    if vals.dim() == 2:
                        sp_x[:, 0, 0, band_idx] = vals[:, 0]
                    else:
                        sp_x[:, 0, 0, band_idx] = vals
                    sp_m[:, 0, 0, grp_idx] = 0.0

                elif stream == "static":
                    if vals.dim() == 2:
                        st_x[:, band_idx] = vals[:, 0]
                    else:
                        st_x[:, band_idx] = vals
                    st_m[:, grp_idx] = 0.0

        # Apply Galileo pretraining normalization (optional)
        if self.normalize:
            s_t_x = _apply_normalization(s_t_x)
            t_x = _apply_normalization(t_x)
            sp_x = _apply_normalization(sp_x)
            st_x = _apply_normalization(st_x)

        months = self._extract_months_from_extras(extras, T, device, B)

        return s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months


# ---------------------------------------------------------------------------
# GalileoBackbone
# ---------------------------------------------------------------------------

class GalileoBackbone(nn.Module):
    """
    Galileo-based backbone for CropBench.

    Mirrors the interface of ``CropFMBackbonePooled`` so it can be used
    transparently with ``trainer_fm.py`` and ``FMLightningModule``.

    Parameters
    ----------
    num_classes:
        Output dimension (1 for regression, N for classification).
    model_folder:
        Path to a Galileo model folder (must contain ``config.json`` and
        ``encoder.pt``). Defaults to the nano model bundled in external_code.
    modalities_config:
        Dict controlling how CropBench modalities are mapped to Galileo bands.
        Keys:
          - ``feature_mapping``: {mod_name: {downstream_feat: galileo_band_or_null}}
          - ``temporal_modalities``: [mod_name, ...]
          - ``downstream_features``: {mod_name: [feat, ...]}  (optional)
          - ``normalize``: bool (apply Galileo pretraining normalization)
          - ``default_month``: int (0-indexed; default 5 = June)
    finetune_method:
        One of "full", "linear_probing", "rf", "xgboost".
    patch_size:
        Patch size passed to the Galileo encoder. For non-spatial (H=W=1) datasets
        use patch_size=1 (default).
    rf_n_estimators, rf_max_samples, rf_n_jobs:
        Random Forest settings (used when finetune_method="rf").
    """

    def __init__(
        self,
        num_classes: int,
        model_folder: Optional[str] = None,
        modalities_config: Optional[Dict[str, Any]] = None,
        finetune_method: str = "rf",
        patch_size: int = 1,
        rf_n_estimators: int = 500,
        rf_max_samples: Optional[Union[int, float]] = 50000,
        rf_n_jobs: int = -1,
        **kwargs: Any,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.finetune_method = finetune_method
        self.patch_size = patch_size
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_samples = rf_max_samples
        self.rf_n_jobs = rf_n_jobs

        if modalities_config is None:
            modalities_config = {}

        # Resolve model folder
        if model_folder is None:
            model_folder = str(
                Path(__file__).resolve().parents[2]
                / "external_code"
                / "galileo"
                / "data"
                / "models"
                / "nano"
            )
        self.model_folder = Path(model_folder)

        # Load Galileo encoder
        logger.info(f"Loading Galileo encoder from {self.model_folder}")
        self.encoder: GalileoEncoder = GalileoEncoder.load_from_folder(
            self.model_folder, device=torch.device("cpu")
        )
        self.embedding_size: int = self.encoder.embedding_size

        # Prediction head
        self.head = nn.Linear(self.embedding_size, num_classes)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Input mapper — pass encoder's max_sequence_length so T is always safe
        _max_seq_len = getattr(self.encoder, "max_sequence_length", 24)
        self.mapper = GalileoInputMapper(modalities_config, max_sequence_length=_max_seq_len)

        # Sklearn head (for rf / xgboost)
        self._sklearn_head = None

        # Set up finetuning
        self._setup_finetune(num_classes)

    def _setup_finetune(self, num_classes: int) -> None:
        if self.finetune_method == "full":
            self.unfreeze_all()
        elif self.finetune_method == "linear_probing":
            self.freeze_all()
            self.unfreeze_head()
        elif self.finetune_method in ["rf", "xgboost"]:
            self.freeze_all()
            if self.finetune_method == "rf":
                rf_kwargs: Dict[str, Any] = {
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

    # ------------------------------------------------------------------
    # Freeze / Unfreeze helpers
    # ------------------------------------------------------------------

    def freeze_all(self) -> None:
        """Freeze the entire encoder (projections + transformer blocks)."""
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        """Unfreeze the encoder."""
        for p in self.encoder.parameters():
            p.requires_grad = True

    def freeze_encoder(self) -> None:
        self.freeze_all()

    def unfreeze_encoder(self) -> None:
        self.unfreeze_all()

    def freeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_head(self) -> None:
        for p in self.head.parameters():
            p.requires_grad = True

    # Aliases expected by FMLightningModule / trainer_fm
    def freeze_tokenizer(self) -> None:
        pass  # Galileo doesn't expose tokenizers separately from the encoder

    def unfreeze_tokenizer(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Load from checkpoint (compatibility with trainer_fm)
    # ------------------------------------------------------------------

    def load_from_checkpoint(self, ckpt_path: str) -> None:
        """
        Load a Galileo encoder checkpoint.
        Supports:
          - A folder path (containing config.json + encoder.pt): reloads via load_from_folder.
          - A direct .pt state dict file.
        """
        p = Path(ckpt_path)
        if p.is_dir():
            logger.info(f"[Galileo] Reloading encoder from folder: {p}")
            self.encoder = GalileoEncoder.load_from_folder(p, device=torch.device("cpu"))
        elif p.is_file():
            state = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            missing, unexpected = self.encoder.load_state_dict(state, strict=False)
            logger.info(f"[Galileo] Loaded encoder from {p}. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        else:
            logger.warning(f"[Galileo] load_from_checkpoint: path not found: {ckpt_path}")

    def debug_backbone(self, ckpt_path: Optional[str] = None) -> None:
        """Print a brief summary (compatible with trainer_fm expectations)."""
        n_enc = sum(p.numel() for p in self.encoder.parameters())
        n_head = sum(p.numel() for p in self.head.parameters())
        logger.debug("========== GalileoBackbone Debug ==========")
        logger.debug(f"  Encoder parameters : {n_enc:,}")
        logger.debug(f"  Head parameters    : {n_head:,}")
        logger.debug(f"  Total              : {n_enc + n_head:,}")
        logger.debug(f"  embedding_size     : {self.embedding_size}")
        logger.debug(f"  finetune_method    : {self.finetune_method}")
        logger.debug(f"  patch_size         : {self.patch_size}")
        logger.debug(f"  model_folder       : {self.model_folder}")
        logger.debug(f"  Feature mapping    : {self.mapper.feature_mapping}")
        logger.debug(f"  Temporal modalities: {self.mapper.temporal_modalities}")
        logger.debug("==========================================\n")

    # ------------------------------------------------------------------
    # Core encode / forward
    # ------------------------------------------------------------------

    def encode(self, x_dict: Dict[str, torch.Tensor], extras: Any) -> torch.Tensor:
        """
        Encode a batch of CropBench x_dict into a fixed-size feature vector.

        Args:
            x_dict: {mod_name: tensor(B, F, T) or (B, F)}
            extras: batch extras dict (may contain 'date', 'feature_groupings', etc.)

        Returns:
            Tensor of shape (B, embedding_size) — the mean of all unmasked encoder tokens.
        """
        # Build Galileo inputs
        s_t_x, sp_x, t_x, st_x, s_t_m, sp_m, t_m, st_m, months = (
            self.mapper.build_galileo_input(x_dict, extras)
        )

        # Check that at least one modality is unmasked
        any_visible = (
            (s_t_m.min() < 1).item()
            or (sp_m.min() < 1).item()
            or (t_m.min() < 1).item()
            or (st_m.min() < 1).item()
        )
        if not any_visible:
            logger.warning(
                "[Galileo] All input tokens are fully masked. "
                "The encoded output will be zeros. Check your feature_mapping."
            )

        # Run the Galileo encoder
        (
            s_t_out, sp_out, t_out, st_out,
            s_t_m_out, sp_m_out, t_m_out, st_m_out,
            _months,
        ) = self.encoder(
            s_t_x=s_t_x,
            sp_x=sp_x,
            t_x=t_x,
            st_x=st_x,
            s_t_m=s_t_m,
            sp_m=sp_m,
            t_m=t_m,
            st_m=st_m,
            months=months,
            patch_size=self.patch_size,
            input_resolution_m=BASE_GSD,
        )

        # Average unmasked tokens → (B, embedding_size)
        features = self.encoder.average_tokens(
            s_t_out, sp_out, t_out, st_out,
            s_t_m_out, sp_m_out, t_m_out, st_m_out,
        )
        return features  # (B, embedding_size)

    def forward(self, x_dict: Dict[str, torch.Tensor], extras: Any) -> torch.Tensor:
        return self.head(self.encode(x_dict, extras))

    # ------------------------------------------------------------------
    # RF / XGBoost fit_features / predict_features (mirrors CropFM)
    # ------------------------------------------------------------------

    def fit_features(self, dm, device: str = "cuda", cache_path=None) -> None:
        """Fit the sklearn head using features extracted from the training dataloader."""
        if self.finetune_method not in ["rf", "xgboost"]:
            raise ValueError(
                f"fit_features() is only for rf/xgboost, not {self.finetune_method}"
            )

        from pathlib import Path as _Path

        # Cache hit
        if cache_path is not None and _Path(cache_path).exists():
            logger.info(f"Loading train features from cache: {cache_path}")
            data = np.load(cache_path)
            X, Y = data["X"], data["Y"]
            self._sklearn_head.fit(X, Y)
            return

        self.eval()
        self.to(device)
        train_loader = dm.train_dataloader()
        features, labels = [], []
        with torch.no_grad():
            from tqdm import tqdm
            for batch in tqdm(train_loader, desc="Extracting train features"):
                x_dict, y, extras = batch
                x_dict_dev = {k: v.to(device) for k, v in x_dict.items()}
                feat = self.encode(x_dict_dev, extras).cpu().numpy()
                features.append(feat)
                labels.append(y.cpu().numpy())

        X = np.concatenate(features, axis=0)
        Y = np.concatenate(labels, axis=0)
        if Y.ndim > 1 and Y.shape[-1] == 1:
            Y = Y.squeeze(-1)

        if cache_path is not None:
            _Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, X=X, Y=Y)
            logger.info(f"Saved train features to cache: {cache_path}")

        if self.finetune_method == "rf" and self.rf_max_samples is not None:
            if isinstance(self.rf_max_samples, int) and self.rf_max_samples > len(X):
                self._sklearn_head.set_params(max_samples=len(X))

        self._sklearn_head.fit(X, Y)

    def predict_features(
        self, dataloader, device: str = "cuda", cache_path=None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Predict using the sklearn head on features extracted from a dataloader."""
        if self.finetune_method not in ["rf", "xgboost"]:
            raise ValueError(
                f"predict_features() is only for rf/xgboost, not {self.finetune_method}"
            )

        from pathlib import Path as _Path

        if cache_path is not None and _Path(cache_path).exists():
            logger.info(f"Loading test features from cache: {cache_path}")
            data = np.load(cache_path)
            X, Y = data["X"], data["Y"]
        else:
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

            if cache_path is not None:
                _Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez(cache_path, X=X, Y=Y)
                logger.info(f"Saved test features to cache: {cache_path}")

        preds = self._sklearn_head.predict(X)

        probs = None
        if hasattr(self._sklearn_head, "predict_proba"):
            probs_raw = self._sklearn_head.predict_proba(X)
            classes = self._sklearn_head.classes_
            if probs_raw.shape[1] < self.num_classes:
                full_probs = np.zeros(
                    (probs_raw.shape[0], self.num_classes), dtype=probs_raw.dtype
                )
                for i, cls_idx in enumerate(classes):
                    if cls_idx < self.num_classes:
                        full_probs[:, cls_idx] = probs_raw[:, i]
                probs = full_probs
            else:
                probs = probs_raw

        return (
            torch.tensor(preds),
            torch.tensor(Y),
            torch.tensor(probs) if probs is not None else None,
        )
