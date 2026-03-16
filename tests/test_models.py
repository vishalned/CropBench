"""Tests for cropbench.models (Random Forest, LSTM, Transformer baselines)."""

import numpy as np
import torch

from cropbench.models import RandomForestBaseline, LSTMBaseline, TransformerBaseline


def test_random_forest_regression():
    np.random.seed(42)
    X = np.random.randn(50, 10, 4).astype(np.float32)
    y = np.random.randn(50).astype(np.float32)
    rf = RandomForestBaseline(num_classes=1, n_estimators=10, random_state=0)
    rf.fit(X, y)
    pred = rf.predict(X[:5])
    assert pred.shape == (5,)
    assert pred.dtype == np.float64 or pred.dtype == np.float32


def test_random_forest_classification():
    np.random.seed(42)
    X = np.random.randn(50, 10, 4).astype(np.float32)
    y = np.random.randint(0, 3, size=50)
    rf = RandomForestBaseline(num_classes=3, n_estimators=10, random_state=0)
    rf.fit(X, y)
    pred = rf.predict(X[:5])
    assert pred.shape == (5,)
    assert np.all((pred >= 0) & (pred <= 2))


def test_lstm_forward_regression():
    B, T, F = 4, 8, 6
    model = LSTMBaseline(input_size=F, hidden_size=16, num_layers=1, num_classes=1)
    x = torch.randn(B, T, F)
    out = model(x)
    assert out.shape == (B,)


def test_lstm_forward_classification():
    B, T, F = 4, 8, 6
    model = LSTMBaseline(input_size=F, hidden_size=16, num_layers=1, num_classes=5)
    x = torch.randn(B, T, F)
    out = model(x)
    assert out.shape == (B, 5)


def test_lstm_forward_with_lengths():
    B, T, F = 4, 8, 6
    model = LSTMBaseline(input_size=F, hidden_size=16, num_layers=1, num_classes=1)
    x = torch.randn(B, T, F)
    lengths = torch.tensor([8, 5, 3, 7], dtype=torch.long)
    out = model(x, lengths=lengths)
    assert out.shape == (B,)


def test_transformer_forward_regression():
    B, T, F = 4, 8, 6
    model = TransformerBaseline(
        input_size=F, d_model=32, nhead=2, num_encoder_layers=1, num_classes=1
    )
    x = torch.randn(B, T, F)
    out = model(x)
    assert out.shape == (B,)


def test_transformer_forward_classification():
    B, T, F = 4, 8, 6
    model = TransformerBaseline(
        input_size=F, d_model=32, nhead=2, num_encoder_layers=1, num_classes=5
    )
    x = torch.randn(B, T, F)
    out = model(x)
    assert out.shape == (B, 5)


def test_transformer_forward_with_lengths():
    B, T, F = 4, 8, 6
    model = TransformerBaseline(
        input_size=F, d_model=32, nhead=2, num_encoder_layers=1, num_classes=1
    )
    x = torch.randn(B, T, F)
    lengths = torch.tensor([8, 5, 3, 7], dtype=torch.long)
    out = model(x, lengths=lengths)
    assert out.shape == (B,)
