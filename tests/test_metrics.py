import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score

from emotion.metrics import classification_metrics, mean_std, summarize


def test_classification_metrics_hand_computed():
    y_true = [0, 0, 0, 0, 1, 1, 2, 3]
    y_pred = [0, 0, 0, 1, 1, 0, 2, 2]
    m = classification_metrics(y_true, y_pred)
    assert m["wa"] == pytest.approx(5 / 8)
    # recalls: ang 3/4, hap 1/2, neu 1, sad 0 -> UA = 0.5625
    assert m["ua"] == pytest.approx((0.75 + 0.5 + 1 + 0) / 4)
    assert m["ua"] == pytest.approx(balanced_accuracy_score(y_true, y_pred))
    # F1: ang 2*.75*.75/1.5=.75, hap 2*.5*.5/1=.5, neu 2*.5*1/1.5=2/3, sad 0
    assert m["macro_f1"] == pytest.approx((0.75 + 0.5 + 2 / 3 + 0) / 4)
    assert m["confusion_matrix"] == [[3, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]
    assert m["per_class_recall"]["sad"] == 0.0 and m["support"]["ang"] == 4


def test_mean_std_and_summary():
    stats = mean_std([0.5, 0.7])
    assert stats["mean"] == pytest.approx(0.6) and stats["std"] == pytest.approx(np.std([0.5, 0.7], ddof=1))
    assert mean_std([0.3])["std"] == 0.0
    a = classification_metrics([0, 1], [0, 1])
    b = classification_metrics([0, 1], [1, 1])
    s = summarize([a, b])
    assert s["n_folds"] == 2 and s["wa"]["mean"] == pytest.approx(0.75)
    assert s["confusion_matrix_sum"][0][:2] == [1, 1]


def test_metrics_reject_empty():
    with pytest.raises(ValueError):
        classification_metrics([], [])
