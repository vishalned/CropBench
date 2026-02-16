"""Tests for cropbench.transforms (normalization and wrapper)."""

import numpy as np
import pytest
import torch

from cropbench.transforms import (
    TimeSeriesFeatureNormalizer,
    fit_normalizer_from_dataset,
    NormalizedDataset,
)


class _FakeTimeSeriesDataset:
    """Minimal (x, y, extras) dataset with x shape (T, F)."""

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
            extras["seq_length"] = max(1, self.T - (idx % 3))  # variable length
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


def test_normalizer_fit_transform_ndarray():
    normalizer = TimeSeriesFeatureNormalizer(eps=1e-8)
    X = np.random.randn(10, 5, 4).astype(np.float32)
    normalizer.fit(X)
    Y = normalizer.transform(X)
    assert Y.shape == X.shape
    np.testing.assert_allclose(Y.mean(axis=(0, 1)), 0.0, atol=1e-6)
    np.testing.assert_allclose(Y.std(axis=(0, 1)), 1.0, atol=1e-6)


def test_normalizer_fit_transform_tensor():
    normalizer = TimeSeriesFeatureNormalizer(eps=1e-8)
    X = torch.randn(10, 5, 4)
    normalizer.fit(X)
    Y = normalizer.transform(X)
    assert Y.shape == X.shape
    assert isinstance(Y, torch.Tensor)
    np.testing.assert_allclose(Y.mean(dim=(0, 1)).numpy(), 0.0, atol=1e-5)
    # PyTorch .std() uses ddof=1; normalizer uses population std (ddof=0), so sample std ~1.01
    np.testing.assert_allclose(Y.std(dim=(0, 1)).numpy(), 1.0, atol=0.02)


def test_normalizer_fit_list_of_arrays():
    normalizer = TimeSeriesFeatureNormalizer(eps=1e-8)
    X_list = [np.random.randn(5, 4).astype(np.float32) for _ in range(10)]
    normalizer.fit(X_list)
    out = normalizer.transform(X_list[0])
    assert out.shape == (5, 4)


def test_normalizer_fit_with_seq_lengths():
    normalizer = TimeSeriesFeatureNormalizer(eps=1e-8)
    N, T, F = 8, 6, 4
    X = np.random.randn(N, T, F).astype(np.float32)
    seq_lengths = np.array([3, 4, 2, 6, 1, 5, 4, 3])
    normalizer.fit(X, seq_lengths=seq_lengths)
    Y = normalizer.transform(X)
    assert Y.shape == X.shape
    # Stats were computed only on valid steps; full Y includes padded positions, so mean over
    # full Y need not be 0. Check that valid positions (concatenated) have ~0 mean, ~1 std.
    valid = np.concatenate([Y[i, : seq_lengths[i], :] for i in range(N)], axis=0)
    np.testing.assert_allclose(valid.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(valid.std(axis=0), 1.0, atol=0.02)


def test_normalizer_not_fitted_raises():
    normalizer = TimeSeriesFeatureNormalizer()
    with pytest.raises(RuntimeError, match="not fitted"):
        normalizer.transform(np.random.randn(5, 4))


def test_normalizer_get_set_state():
    normalizer = TimeSeriesFeatureNormalizer(eps=1e-6)
    X = np.random.randn(7, 3, 4).astype(np.float32)
    normalizer.fit(X)
    state = normalizer.get_state()
    assert "mean" in state and "std" in state and state["fitted"]
    other = TimeSeriesFeatureNormalizer().set_state(state)
    Y1 = normalizer.transform(X)
    Y2 = other.transform(X)
    np.testing.assert_array_almost_equal(Y1, Y2)


def test_fit_normalizer_from_dataset(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=15, T=4, F=3, with_seq_length=False)
    cache_file = tmp_path / "norm_ds.npz"
    normalizer = fit_normalizer_from_dataset(ds, max_samples=10, cache_path=cache_file)
    x, y, extras = ds[0]
    x_np = x.numpy()
    out = normalizer.transform(x_np)
    assert out.shape == x_np.shape


def test_fit_normalizer_from_dataset_with_seq_length(tmp_path):
    ds = _FakeTimeSeriesDataset(n_samples=12, T=5, F=2, with_seq_length=True)
    cache_file = tmp_path / "norm_seq.npz"
    # First call: fits and writes to cache
    normalizer = fit_normalizer_from_dataset(ds, seq_length_key="seq_length", cache_path=cache_file)
    x, y, extras = ds[0]
    out = normalizer.transform(x.numpy())
    assert out.shape == (5, 2)

    # Second call: should load from cache (no fitting needed)
    normalizer2 = fit_normalizer_from_dataset(ds, seq_length_key="seq_length", cache_path=cache_file)
    out2 = normalizer2.transform(x.numpy())
    np.testing.assert_allclose(out, out2)


def test_normalized_dataset():
    ds = _FakeTimeSeriesDataset(n_samples=8, T=3, F=4)
    normalizer = TimeSeriesFeatureNormalizer()
    normalizer.fit(torch.stack([ds._X[i] for i in range(len(ds))]))
    wrapped = NormalizedDataset(ds, normalizer)
    assert len(wrapped) == len(ds)
    assert wrapped.num_classes == ds.num_classes
    assert wrapped.sequence_length == ds.sequence_length
    assert wrapped.num_features == ds.num_features
    x, y, extras = wrapped[0]
    assert x.shape == (3, 4)
    assert isinstance(x, torch.Tensor)
    # Single-sample mean/std need not be 0/1; check that the full wrapped set has ~0 mean, ~1 std
    # PyTorch .std() uses ddof=1; with 8*3=24 points, sample std ≈ sqrt(24/23) ≈ 1.02
    all_x = torch.stack([wrapped[i][0] for i in range(len(wrapped))])
    np.testing.assert_allclose(all_x.mean(dim=(0, 1)).numpy(), 0.0, atol=1e-5)
    np.testing.assert_allclose(all_x.std(dim=(0, 1)).numpy(), 1.0, atol=0.03)
