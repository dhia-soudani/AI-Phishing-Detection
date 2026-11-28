import pytest

from src.evaluate import compute_metrics


def test_compute_metrics_on_tiny_example():
    metrics = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 0, 2)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["recall_suspicious"] == pytest.approx(1.0)
    assert metrics["precision_suspicious"] == pytest.approx(2 / 3)
    assert metrics["true_suspicious_rate"] == pytest.approx(0.5)
    assert metrics["pred_suspicious_rate"] == pytest.approx(0.75)