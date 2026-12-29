"""Unit tests for locked analysis helpers in analyze.py (synthetic data only)."""

from collections import Counter
import numpy as np

from analyze import (
    compute_metrics,
    check_group_disjoint,
    fit_predict,
    build_pipeline,
    make_group_bootstrap_indices,
    overlap_heavily,
    intervals_overlap,
    category_only_predictions,
    a_features,
)


def main():
    # 1. Metric math on a hand-counted example:
    # y = [1,1,1,0,0] (1 = wrong), p = [0.9, 0.4, 0.8, 0.7, 0.1]
    # pred wrong = [1,0,1,1,0] -> caught=2, missed=1, false alarms=1.
    # precision = 2/3, recall = 2/3, F1 = 2/3.
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.8, 0.7, 0.1])
    m = compute_metrics(y, p)
    assert m["wrong_caught"] == 2 and m["wrong_missed"] == 1 and m["false_alarms"] == 1, m
    assert abs(m["precision"] - 2 / 3) < 1e-9 and abs(m["recall"] - 2 / 3) < 1e-9, m
    assert abs(m["f1"] - 2 / 3) < 1e-9, m

    # Zero division convention: flags nothing -> precision 0, recall 0, f1 0.
    m_zero = compute_metrics(y, np.zeros_like(p))
    assert m_zero["wrong_caught"] == 0 and m_zero["false_alarms"] == 0
    assert m_zero["precision"] == 0 and m_zero["recall"] == 0 and m_zero["f1"] == 0

    # AUROC of perfect ranking is 1, reversed is 0, constant is 0.5.
    assert compute_metrics(y, np.array([0.9, 0.8, 0.7, 0.2, 0.1]))["auroc"] == 1.0
    assert compute_metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))["auroc"] == 0.0
    assert compute_metrics(y, np.zeros_like(p))["auroc"] == 0.5

    # 2. Group bootstrap keeps groups whole: counts per group are exact multiples of group size.
    groups = np.array(["g1"] * 3 + ["g2"] * 3 + ["g3"] * 2)
    boots = make_group_bootstrap_indices(groups, n_bootstrap=200, seed=123)
    assert len(boots) == 200
    for idx in boots:
        c = Counter(groups[idx])
        assert set(c.keys()) <= {"g1", "g2", "g3"}
        assert c["g1"] % 3 == 0 and c["g2"] % 3 == 0 and c["g3"] % 2 == 0, c
        assert len(idx) > 0
    # Reproducible seed and identical resamples across calls.
    boots2 = make_group_bootstrap_indices(groups, n_bootstrap=200, seed=123)
    assert all(np.array_equal(a, b) for a, b in zip(boots, boots2))

    # 3. Group disjointness check.
    groups6 = np.array(["a", "a", "b", "b", "c", "c"])
    good_splits = [(np.array([0, 1, 2, 3]), np.array([4, 5]))]
    bad_splits = [(np.array([0, 2, 4]), np.array([1, 3, 5]))]  # group 'a' 0 in train, 1 in test
    check_group_disjoint(good_splits, groups6)
    leaked = False
    try:
        check_group_disjoint(bad_splits, groups6)
    except SystemExit:
        leaked = True
    assert leaked, "Should have raised SystemExit on group leakage"

    # 4. StandardScaler inside fit_predict pipeline is fit on training data only.
    X_train = np.array([[100.0, 200.0], [102.0, 204.0], [98.0, 196.0], [101.0, 202.0]])
    y_train = np.array([0, 1, 0, 1])
    X_test = np.array([[0.0, 0.0], [300.0, 600.0]])
    probs = fit_predict(X_train, y_train, X_test)
    assert len(probs) == 2 and all(0.0 <= pr <= 1.0 for pr in probs)
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    scaler = pipe.named_steps["standardscaler"]
    assert np.allclose(scaler.mean_, X_train.mean(axis=0)), scaler.mean_

    # 5. Interval overlap helpers.
    assert overlap_heavily([0.5, 0.8], [0.55, 0.85])  # overlap 0.25 > 0.5*0.3 (0.15)
    assert not overlap_heavily([0.5, 0.6], [0.7, 0.9])  # disjoint
    assert not overlap_heavily([0.5, 0.9], [0.88, 0.95])  # overlap 0.02 <= 0.5*0.07? (0.02 < 0.035)
    assert intervals_overlap([0.5, 0.6], [0.6, 0.7])
    assert not intervals_overlap([0.5, 0.59], [0.6, 0.7])

    # 6. A features: mean, min, first, last.
    recs = [{"tokens": [{"prob": 0.5}, {"prob": 0.2}, {"prob": 0.8}]}]
    af = a_features(recs)
    assert af.shape == (1, 4)
    assert np.allclose(af[0], [(0.5 + 0.2 + 0.8) / 3, 0.2, 0.5, 0.8])

    # 7. Category-only predictor uses only training folds (test label yw[3]=1 is ignored).
    cats = np.array(["x", "x", "y", "y"])
    yw = np.array([1, 0, 0, 1])
    splits = [(np.array([0, 2]), np.array([1, 3]))]
    # Train rows are 0 (cat x, wrong) and 2 (cat y, correct).
    # Test row 1 is cat x -> gets train cat-x rate 1.0. Test row 3 is cat y -> gets train cat-y rate 0.0.
    pc = category_only_predictions(cats, yw, splits)
    assert np.allclose(pc, [0.0, 1.0, 0.0, 0.0]), pc

    print("All 7 analysis helper test groups passed.")


if __name__ == "__main__":
    main()
