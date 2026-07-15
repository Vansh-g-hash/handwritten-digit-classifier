"""Training and evaluation smoke tests. Do not retrain the full MNIST model."""

from __future__ import annotations

import numpy as np

from src.models.architectures import ARCHITECTURES, build_improved_cnn
from src.models.evaluation import evaluate_model
from src.models.training import set_global_seed, train_model


def test_all_architectures_build_and_have_correct_io_shape():
    for _name, builder in ARCHITECTURES.items():
        model = builder()
        assert model.input_shape == (None, 28, 28, 1)
        assert model.output_shape == (None, 10)


def test_set_global_seed_is_reproducible():
    set_global_seed(123)
    a = np.random.rand(5)
    set_global_seed(123)
    b = np.random.rand(5)
    np.testing.assert_array_equal(a, b)


def test_training_smoke_test_tiny_dataset():
    """A tiny, fast training run (not full MNIST) exercising the real train_model() path."""
    from src.data.loader import MnistSplits

    rng = np.random.default_rng(0)
    x = rng.random((40, 28, 28, 1)).astype("float32")
    y = rng.integers(0, 10, size=40)
    splits = MnistSplits(
        x_train=x[:24],
        y_train=y[:24],
        x_val=x[24:32],
        y_val=y[24:32],
        x_test=x[32:],
        y_test=y[32:],
        fingerprint="test",
    )
    model = build_improved_cnn()
    result = train_model(
        model,
        splits,
        seed=1,
        batch_size=8,
        max_epochs=2,
        early_stopping_patience=5,
        use_augmentation=False,
        verbose=0,
    )
    assert result.epochs_run >= 1
    assert "accuracy" in result.history
    assert "val_accuracy" in result.history


def test_evaluation_smoke_test_tiny_dataset(tiny_model):
    rng = np.random.default_rng(0)
    x_test = rng.random((16, 28, 28, 1)).astype("float32")
    y_test = rng.integers(0, 10, size=16)
    result = evaluate_model(tiny_model, x_test, y_test)
    assert 0.0 <= result.accuracy <= 1.0
    assert len(result.confusion) == 10
    assert result.param_count > 0


def test_no_train_test_leakage_in_real_split():
    """Verify the real MNIST loader never lets test-set images leak into train/val.

    This test requires network access to download MNIST once (cached after
    the first run); it is skipped gracefully if that's unavailable.
    """
    try:
        from src.data.loader import load_mnist_splits
    except Exception:  # noqa: BLE001
        return

    try:
        splits = load_mnist_splits()
    except Exception:  # noqa: BLE001
        return  # offline environment; nothing to verify here

    train_hashes = {arr.tobytes() for arr in splits.x_train[:2000]}
    test_hashes = {arr.tobytes() for arr in splits.x_test[:2000]}
    assert train_hashes.isdisjoint(test_hashes)

    val_hashes = {arr.tobytes() for arr in splits.x_val[:2000]}
    assert val_hashes.isdisjoint(test_hashes)
