"""Tests for cropbench.transforms (compute_dataset_stats, NormalizedDataset)."""

import json
import numpy as np
import pytest
import torch

from cropbench.transforms import (
    NormalizedDataset,
    compute_dataset_stats,
    load_dataset_stats,
)


class _FakeTimeSeriesDataset:
    """Minimal (x, y, extras) dataset. x shape (T, F) - time first, feature last."""

    def __init__(self, n_samples=20, T=5, F=4, with_seq_length=False):
        self.n_samples = n_samples
        self.T = T
        self.F = F
        self.with_seq_length = with_seq_length
        self._X = torch.randn(n_samples, T, F).float()
        self._y = torch.randint(0, 3, (n_samples,))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self._X[idx]
        y = self._y[idx]
        extras = {}
        if self.with_seq_length:
            extras["seq_length"] = max(1, self.T - (idx % 3))
        return x, y, extras

    @property
    def num_classes(self):
        return 3

    @property
    def sequence_length(self):
        return self.T

    @property
    def num_features(self):
        return self.F


def test_compute_dataset_stats_single_tensor(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=15, T=4, F=3, with_seq_length=False)
    stats_file = tmp_path / "norm_stats.json"
    compute_dataset_stats(ds, stats_file, feature_axis=-1)
    assert stats_file.is_file()
    data = load_dataset_stats(stats_file)
    assert "mean" in data and "std" in data
    assert len(data["mean"]) == 3
    assert len(data["std"]) == 3
    assert data["eps"] == 1e-8


def test_compute_dataset_stats_single_tensor_variable_T(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=12, T=5, F=2, with_seq_length=False)
    stats_file = tmp_path / "norm_var.json"
    compute_dataset_stats(ds, stats_file, feature_axis=-1)
    assert stats_file.is_file()
    data = load_dataset_stats(stats_file)
    assert "mean" in data and "std" in data
    assert len(data["mean"]) == 2


def test_compute_dataset_stats_skip_if_exists(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=5, T=2, F=2)
    stats_file = tmp_path / "norm_cached.json"
    compute_dataset_stats(ds, stats_file, feature_axis=-1)
    with open(stats_file) as f:
        first = json.load(f)
    compute_dataset_stats(ds, stats_file, feature_axis=-1)
    with open(stats_file) as f:
        second = json.load(f)
    assert first["mean"] == second["mean"]


def test_normalized_dataset(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=8, T=3, F=4)
    stats_file = tmp_path / "norm_stats.json"
    compute_dataset_stats(ds, stats_file, feature_axis=-1)
    wrapped = NormalizedDataset(ds, stats_file)
    assert len(wrapped) == len(ds)
    assert wrapped.num_classes == ds.num_classes
    assert wrapped.sequence_length == ds.sequence_length
    assert wrapped.num_features == ds.num_features
    x, y, extras = wrapped[0]
    assert x.shape == (3, 4)
    assert isinstance(x, torch.Tensor)
    all_x = torch.stack([wrapped[i][0] for i in range(len(wrapped))])
    np.testing.assert_allclose(all_x.mean(dim=(0, 1)).numpy(), 0.0, atol=1e-5)
    np.testing.assert_allclose(all_x.std(dim=(0, 1)).numpy(), 1.0, atol=0.03)


def test_normalized_dataset_dict_x(tmp_path):
    class _FakeDictDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 10

        def __getitem__(self, idx):
            x = {"a": torch.randn(4, 6).float(), "b": torch.randn(2).float()}
            return x, torch.tensor(0), {}

    ds = _FakeDictDataset()
    stats_file = tmp_path / "dict_stats.json"
    compute_dataset_stats(ds, stats_file, feature_axis=0)
    data = load_dataset_stats(stats_file)
    assert "keys" in data and "stats" in data
    assert set(data["keys"]) == {"a", "b"}
    assert len(data["stats"]["a"]["mean"]) == 4
    assert len(data["stats"]["b"]["mean"]) == 2
    wrapped = NormalizedDataset(ds, stats_file)
    x, y, extras = wrapped[0]
    assert "a" in x and "b" in x
    assert x["a"].shape == (4, 6)
    assert x["b"].shape == (2,)


def test_load_dataset_stats_missing_raises():
    with pytest.raises(FileNotFoundError, match="not found"):
        load_dataset_stats("/nonexistent/path/stats.json")
