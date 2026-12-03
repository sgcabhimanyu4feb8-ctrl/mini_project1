import numpy as np

from app.models.training import _metrics


def test_held_out_metrics_include_specificity_calibration_and_curves():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([.1, .8, .7, .9])

    result = _metrics(y, probabilities)

    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["recall_sensitivity"] == 1.0
    assert result["specificity"] == .5
    assert 0 <= result["brier_score"] <= 1
    assert result["roc_curve"]["fpr"]
    assert result["pr_curve"]["precision"]
    assert result["calibration_curve"]["observed_fraction"]
