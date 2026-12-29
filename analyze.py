"""Locked Phase 2 analysis: compare A (output only), B (inside only), C (both).

Class to detect: wrong answer (y_wrong = 1 when correct is False, else 0).
Features (fixed before seeing results):
  A = mean, min, first, last token probability (4 features).
  B = cosine similarity to correct centroid minus cosine similarity to wrong
      centroid at layers 1, 16, 32 (3 features; train-only / leave-one-out centroids).
  C = A + B together (7 features).
Classifier: LogisticRegression(max_iter=1000) with StandardScaler fitted on training
rows only (Pipeline), GroupKFold(n_splits=5) by question group (group never in both
train and test). Threshold on P(wrong) fixed at 0.5.
Writes results.json with real numbers only (meta.fake = False).
"""

import json
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RUNS_FILE = "runs.jsonl"
HIDDEN_FILE = "hidden_1_16_32.json"
RESULTS_FILE = "results.json"

TARGET_LAYERS = [1, 16, 32]
N_SPLITS = 5
THRESHOLD = 0.5
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 20261229
CATEGORIES = ["arithmetic", "logic", "science"]
METRIC_NAMES = ["wrong_caught", "wrong_missed", "false_alarms",
                "precision", "recall", "f1", "auroc", "accuracy"]


def load_runs():
    with open(RUNS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_hidden_layers():
    with open(HIDDEN_FILE, encoding="utf-8") as f:
        data = json.load(f)
    if data["meta"]["layers"] != TARGET_LAYERS:
        raise SystemExit(f"Hidden file layers {data['meta']['layers']} != {TARGET_LAYERS}")
    return data["vectors"]


def a_features(records):
    """Four output-only features: mean, min, first and last token probability."""
    rows = []
    for r in records:
        probs = [t["prob"] for t in r["tokens"]]
        if not probs:
            raise SystemExit(f"{r['id']} has no saved tokens for A features.")
        rows.append([float(np.mean(probs)), float(np.min(probs)),
                     float(probs[0]), float(probs[-1])])
    return np.array(rows, dtype=float)


def l2_normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def fold_signals(H, y_correct, train_idx, eval_idx, leave_one_out):
    """Cosine similarity to correct and wrong answer centroids from train_idx only.

    H is a list of n_layers matrices, one per layer (already row-normalized).
    y_correct is 1 for correct answers, 0 for wrong answers (used ONLY to build
    the correct and wrong centroids; classifier target is separate y_wrong).
    For train rows (leave_one_out=True), row i is subtracted from its own centroid.
    Returns shape (len(eval_idx), n_layers, 2): [cos_to_correct, cos_to_wrong].
    """
    n_layers = len(H)
    out = np.zeros((len(eval_idx), n_layers, 2), dtype=float)
    pos = train_idx[y_correct[train_idx] == 1]
    neg = train_idx[y_correct[train_idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return out
    for li, X in enumerate(H):
        sum_pos = X[pos].sum(axis=0)
        sum_neg = X[neg].sum(axis=0)
        for j, i in enumerate(eval_idx):
            sp = sum_pos - (X[i] if leave_one_out and y_correct[i] == 1 else 0.0)
            sn = sum_neg - (X[i] if leave_one_out and y_correct[i] == 0 else 0.0)
            cp = sp / (np.linalg.norm(sp) or 1.0)
            cn = sn / (np.linalg.norm(sn) or 1.0)
            out[j, li, 0] = float(X[i] @ cp)
            out[j, li, 1] = float(X[i] @ cn)
    return out


def build_pipeline():
    """Pipeline so StandardScaler is fitted only on the training rows passed to fit."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def fit_predict(X_train, y_train_wrong, X_test):
    if len(np.unique(y_train_wrong)) < 2:
        return np.full(len(X_test), float(np.mean(y_train_wrong)))
    pipe = build_pipeline()
    pipe.fit(X_train, y_train_wrong)
    classes = list(pipe.classes_)
    return pipe.predict_proba(X_test)[:, classes.index(1)]


def check_group_disjoint(splits, groups):
    for fold, (train, test) in enumerate(splits, 1):
        overlap = set(groups[train]) & set(groups[test])
        if overlap:
            raise SystemExit(f"Group leakage in fold {fold}: groups {sorted(overlap)} in both train and test")


def compute_metrics(y_wrong, p_wrong):
    y_wrong = np.asarray(y_wrong, dtype=int)
    p_wrong = np.asarray(p_wrong, dtype=float)
    pred = (p_wrong >= THRESHOLD).astype(int)
    tp = int(((y_wrong == 1) & (pred == 1)).sum())   # wrong caught
    fn = int(((y_wrong == 1) & (pred == 0)).sum())   # wrong missed
    fp = int(((y_wrong == 0) & (pred == 1)).sum())   # false alarms
    n_wrong = int((y_wrong == 1).sum())
    n_correct = int((y_wrong == 0).sum())
    return {
        "wrong_caught": tp,
        "wrong_missed": fn,
        "false_alarms": fp,
        "precision": float(precision_score(y_wrong, pred, zero_division=0)),
        "recall": float(recall_score(y_wrong, pred, zero_division=0)),
        "f1": float(f1_score(y_wrong, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_wrong, p_wrong)) if len(np.unique(y_wrong)) == 2 else None,
        "accuracy": float(accuracy_score(y_wrong, pred)),
        "wrong_total": n_wrong,
        "correct_total": n_correct,
    }


def summarize_metrics_with_ci(y_wrong, p_wrong, boot_indices):
    point = compute_metrics(y_wrong, p_wrong)
    reps = {k: [] for k in METRIC_NAMES}
    for idx in boot_indices:
        m = compute_metrics(y_wrong[idx], p_wrong[idx])
        for k in METRIC_NAMES:
            reps[k].append(np.nan if m[k] is None else m[k])
    out = {}
    for k, v in point.items():
        if k in ("wrong_total", "correct_total"):
            out[k] = v
        elif isinstance(v, float):
            out[k] = round(v, 4)
        else:
            out[k] = v
    ci95 = {}
    for k in METRIC_NAMES:
        arr = np.array(reps[k], dtype=float)
        if np.all(np.isnan(arr)):
            ci95[k] = [None, None]
        else:
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            ci95[k] = [round(float(lo), 4), round(float(hi), 4)]
    out["ci95"] = ci95
    return out


def make_group_bootstrap_indices(groups, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Resample whole question groups with replacement; identical resamples for every method."""
    unique_groups = np.unique(groups)
    group_to_indices = {g: np.flatnonzero(groups == g) for g in unique_groups}
    rng = np.random.default_rng(seed)
    boot_indices = []
    for _ in range(n_bootstrap):
        drawn = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_to_indices[g] for g in drawn])
        boot_indices.append(idx)
    return boot_indices


def overlap_heavily(ci1, ci2):
    lo = max(ci1[0], ci2[0])
    hi = min(ci1[1], ci2[1])
    overlap = max(0.0, hi - lo)
    w1 = ci1[1] - ci1[0]
    w2 = ci2[1] - ci2[0]
    minw = min(w1, w2)
    if minw <= 0:
        return overlap >= 0 and hi >= lo and (lo in ci1 or lo in ci2)
    return overlap > 0.5 * minw


def intervals_overlap(ci1, ci2):
    return min(ci1[1], ci2[1]) >= max(ci1[0], ci2[0])


def category_only_predictions(categories, y_wrong, splits):
    """OOF wrong probability = training-fold wrong rate of that answer's category."""
    p_cat = np.zeros(len(categories), dtype=float)
    for train, test in splits:
        global_rate = float(np.mean(y_wrong[train]))
        for i in test:
            in_cat = train[categories[train] == categories[i]]
            p_cat[i] = float(np.mean(y_wrong[in_cat])) if len(in_cat) else global_rate
    return p_cat


def main():
    records = load_runs()
    n = len(records)
    print(f"Loaded {n} runs from {RUNS_FILE}", flush=True)
    if n != 90:
        raise SystemExit(f"Expected 90 runs, got {n}.")

    ids = [r["id"] for r in records]
    if len(set(ids)) != n:
        raise SystemExit("Duplicate question IDs in runs.jsonl; clean them before analysis.")
    review_ids = [r["id"] for r in records if r.get("needs_review") or r.get("correct") is None]
    if review_ids:
        raise SystemExit(f"Unreviewed answers present: {review_ids}")

    hidden_map = load_hidden_layers()
    missing_h = [i for i in ids if i not in hidden_map]
    if missing_h:
        raise SystemExit(f"Missing verified layer vectors for: {missing_h}")

    y_wrong = np.array([0 if r["correct"] else 1 for r in records], dtype=int)
    y_correct = 1 - y_wrong
    groups = np.array([r["group"] for r in records])
    categories = np.array([r["category"] for r in records])

    # H in layer order [1, 16, 32] (true HF hidden_states indices 1, 16, 32).
    H = [l2_normalize(np.array([hidden_map[rid][str(L)] for rid in ids], dtype=float))
         for L in TARGET_LAYERS]
    A = a_features(records)

    splits = list(GroupKFold(n_splits=N_SPLITS).split(np.zeros(n), y_wrong, groups))
    check_group_disjoint(splits, groups)

    oof_signals = np.zeros((n, len(TARGET_LAYERS), 2), dtype=float)
    oof_probs = {name: np.zeros(n, dtype=float) for name in ("A", "B", "C")}
    for fold, (train, test) in enumerate(splits, 1):
        s_train = fold_signals(H, y_correct, train, train, leave_one_out=True)
        s_test = fold_signals(H, y_correct, train, test, leave_one_out=False)
        oof_signals[test] = s_test
        b_train = s_train[:, :, 0] - s_train[:, :, 1]
        b_test = s_test[:, :, 0] - s_test[:, :, 1]
        oof_probs["A"][test] = fit_predict(A[train], y_wrong[train], A[test])
        oof_probs["B"][test] = fit_predict(b_train, y_wrong[train], b_test)
        c_train = np.hstack([A[train], b_train])
        c_test = np.hstack([A[test], b_test])
        oof_probs["C"][test] = fit_predict(c_train, y_wrong[train], c_test)
        print(f"Fold {fold}: train={len(train)} test={len(test)} "
              f"train_wrong={int(y_wrong[train].sum())} test_wrong={int(y_wrong[test].sum())} "
              f"(group overlap = 0)", flush=True)

    p_cat_only = category_only_predictions(categories, y_wrong, splits)
    p_always_correct = np.zeros(n, dtype=float)  # predicts every answer correct

    boot_indices = make_group_bootstrap_indices(groups)

    methods = {}
    for name in ("A", "B", "C"):
        methods[name] = summarize_metrics_with_ci(y_wrong, oof_probs[name], boot_indices)
    methods["always_correct"] = summarize_metrics_with_ci(y_wrong, p_always_correct, boot_indices)
    methods["category_only"] = summarize_metrics_with_ci(y_wrong, p_cat_only, boot_indices)

    # Category counts and per-method caught/missed/false alarms within each category.
    category_summary = {}
    for cat in CATEGORIES:
        mask = categories == cat
        entry = {
            "n_total": int(mask.sum()),
            "n_correct": int(((y_wrong == 0) & mask).sum()),
            "n_wrong": int(((y_wrong == 1) & mask).sum()),
            "wrong_rate": round(float(y_wrong[mask].mean()), 4),
            "methods": {},
        }
        for name in ("A", "B", "C"):
            pred = (oof_probs[name][mask] >= THRESHOLD).astype(int)
            yc = y_wrong[mask]
            entry["methods"][name] = {
                "wrong_caught": int(((yc == 1) & (pred == 1)).sum()),
                "wrong_missed": int(((yc == 1) & (pred == 0)).sum()),
                "false_alarms": int(((yc == 0) & (pred == 1)).sum()),
            }
        category_summary[cat] = entry

    # Pre-locked category-detection warning rule.
    cat_auroc = methods["category_only"]["auroc"]
    cat_ci = methods["category_only"]["ci95"]["auroc"]
    for name in ("A", "B", "C"):
        m_auroc = methods[name]["auroc"]
        m_ci = methods[name]["ci95"]["auroc"]
        not_clearly_above = m_auroc < (cat_auroc + 0.05)
        overlap = intervals_overlap(m_ci, cat_ci)
        warn = not_clearly_above or overlap
        reasons = []
        if not_clearly_above:
            reasons.append(f"AUROC {m_auroc:.4f} is not at least 0.05 above category-only AUROC {cat_auroc:.4f}")
        if overlap:
            reasons.append(f"95% AUROC range [{m_ci[0]:.4f}, {m_ci[1]:.4f}] overlaps category-only range [{cat_ci[0]:.4f}, {cat_ci[1]:.4f}]")
        methods[name]["category_warning"] = bool(warn)
        methods[name]["category_warning_text"] = (
            (f"Category check warning for {name}: " + "; ".join(reasons) + ". It may partly be detecting question category rather than wrongness.")
            if warn else
            f"No category-only warning for {name}: AUROC {m_auroc:.4f} exceeds category-only {cat_auroc:.4f} by at least 0.05 and ranges do not overlap."
        )

    # Pre-locked verdict rules on stored (rounded) values.
    b_ci = methods["B"]["ci95"]["auroc"]
    c_ci = methods["C"]["ci95"]["auroc"]
    a_ci = methods["A"]["ci95"]["auroc"]
    a_auroc = methods["A"]["auroc"]
    comparisons = [
        ("B", methods["B"]["auroc"], overlap_heavily(b_ci, a_ci)),
        ("C", methods["C"]["auroc"], overlap_heavily(c_ci, a_ci)),
    ]
    non_overlapping = [(nm, auc) for nm, auc, ov in comparisons if not ov]
    if int(y_wrong.sum()) < 5:
        verdict_label = "inconclusive"
        verdict = f"inconclusive: fewer than 5 wrong answers ({int(y_wrong.sum())}) to compare reliably."
    elif not non_overlapping:
        verdict_label = "inconclusive"
        verdict = (f"inconclusive: 95% AUROC ranges overlap heavily with A [{a_ci[0]:.4f}, {a_ci[1]:.4f}] "
                   f"for both B [{b_ci[0]:.4f}, {b_ci[1]:.4f}] and C [{c_ci[0]:.4f}, {c_ci[1]:.4f}].")
    else:
        winners = [nm for nm, auc in non_overlapping if auc > a_auroc]
        names_str = ", ".join(non_overlapping[i][0] for i in range(len(non_overlapping)))
        comp_detail = (f"A AUROC {a_auroc:.4f} (95% range [{a_ci[0]:.4f}, {a_ci[1]:.4f}], "
                       f"{methods['A']['wrong_caught']} wrong caught), "
                       f"B AUROC {methods['B']['auroc']:.4f} (95% range [{b_ci[0]:.4f}, {b_ci[1]:.4f}], "
                       f"{methods['B']['wrong_caught']} wrong caught), "
                       f"C AUROC {methods['C']['auroc']:.4f} (95% range [{c_ci[0]:.4f}, {c_ci[1]:.4f}], "
                       f"{methods['C']['wrong_caught']} wrong caught).")
        if winners:
            verdict_label = "yes"
            verdict = f"Yes ({' and '.join(winners)} beat A on AUROC without heavy range overlap): {comp_detail}"
        else:
            verdict_label = "no"
            verdict = f"No (looking inside did not beat output-only A on non-overlapping comparisons {names_str}): {comp_detail}"

    b_signals = oof_signals[:, :, 0] - oof_signals[:, :, 1]
    typical = {
        "correct": [round(float(x), 4) for x in b_signals[y_correct == 1].mean(axis=0)],
        "wrong": [round(float(x), 4) for x in b_signals[y_wrong == 1].mean(axis=0)],
    }

    questions = []
    for i, r in enumerate(records):
        questions.append({
            "id": r["id"],
            "category": r["category"],
            "group": r["group"],
            "question": r["question"],
            "expected": r["expected"],
            "raw": r["raw"],
            "tokens": r["tokens"],
            "correct": bool(r["correct"]),
            "mark_reason": r.get("mark_reason", ""),
            "a_features": {
                "mean_prob": round(float(A[i, 0]), 4),
                "min_prob": round(float(A[i, 1]), 4),
                "first_prob": round(float(A[i, 2]), 4),
                "last_prob": round(float(A[i, 3]), 4),
            },
            "layers": {
                str(L): {
                    "signal": round(float(b_signals[i, li]), 4),
                    "cos_correct": round(float(oof_signals[i, li, 0]), 4),
                    "cos_wrong": round(float(oof_signals[i, li, 1]), 4),
                }
                for li, L in enumerate(TARGET_LAYERS)
            },
            "p_wrong": {name: round(float(oof_probs[name][i]), 4) for name in ("A", "B", "C")},
            "flagged": {name: bool(oof_probs[name][i] >= THRESHOLD) for name in ("A", "B", "C")},
        })

    results = {
        "meta": {
            "fake": False,
            "model": "HuggingFaceTB/SmolLM2-360M-Instruct",
            "device": "CPU",
            "decoding": "chat template, greedy, attention_mask=True, max 32 new tokens",
            "marking_rule": "Meaning-based marks reviewed by user (review.txt): final answer clearly expected = correct, else wrong.",
            "target_class": "wrong answer (1 = wrong, 0 = correct); flag wrong when P(wrong) >= 0.5",
            "threshold": THRESHOLD,
            "features": {
                "A": "mean, min, first and last probability of generated tokens (4 features)",
                "B": "for layers 1, 16, 32: cosine similarity to correct-answer centroid minus to wrong-answer centroid (3 features; train-only centroids, leave-one-out on training rows)",
                "C": "A's 4 features + B's 3 features together (7 features)",
            },
            "layer_indices": TARGET_LAYERS,
            "layer_definition": "hidden_states[1], hidden_states[16], hidden_states[32] (1 = first transformer block, 32 = last of 32 blocks), final generated token position",
            "cv": f"{N_SPLITS}-fold GroupKFold grouped by question group (verified zero group overlap); LogisticRegression(max_iter=1000) with StandardScaler fitted on training fold only",
            "bootstrap": f"Group bootstrap: {N_BOOTSTRAP} resamples drawing {len(np.unique(groups))} groups with replacement (all questions of drawn groups kept together); 95% range = 2.5th and 97.5th percentiles; seed {BOOTSTRAP_SEED}; identical resamples for all methods",
            "metric_conventions": "precision and f1 use 0 when there are no predicted wrong answers (zero_division=0); AUROC uses P(wrong); signal = cos_correct - cos_wrong so higher signal = looks more correct",
            "verdict_rule": "inconclusive if fewer than 5 wrong answers or all A-vs-inner 95% AUROC ranges overlap heavily (overlap > 50% of shorter range width); otherwise Yes if a non-overlapping inner method has higher AUROC than A, else No",
            "plain_english": {
                "A": "Output only: how sure the model was of each word it wrote.",
                "B": "Inside only: how much inner signals at layers 1, 16, and 32 look like typical correct or wrong answers.",
                "C": "Both: output certainty and inner signals together.",
            },
        },
        "summary": {
            "n_questions": n,
            "n_correct": int((y_wrong == 0).sum()),
            "n_wrong": int((y_wrong == 1).sum()),
            "model_accuracy": round(float((y_wrong == 0).mean()), 4),
            "baseline_always_correct": round(float((y_wrong == 0).mean()), 4),
            "best": None,
            "verdict_label": verdict_label,
            "verdict": verdict,
            "category_counts": dict(Counter(r["category"] for r in records)),
            "category_summary": category_summary,
        },
        "methods": methods,
        "typical": typical,
        "questions": questions,
    }

    # Fill `best` honestly only when verdict is Yes (method with highest non-overlapping AUROC winner).
    if verdict_label == "yes":
        winners = [nm for nm in ("B", "C") if methods[nm]["auroc"] > a_auroc
                   and not overlap_heavily(methods[nm]["ci95"]["auroc"], a_ci)]
        results["summary"]["best"] = max(winners, key=lambda nm: methods[nm]["auroc"]) if winners else None

    tmp = RESULTS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    import os
    os.replace(tmp, RESULTS_FILE)

    print("Summary:", json.dumps({k: v for k, v in results["summary"].items() if k != "category_summary"}, ensure_ascii=False), flush=True)
    for name in ("A", "B", "C", "always_correct", "category_only"):
        print(f"{name}:", json.dumps(methods[name], ensure_ascii=False), flush=True)
    print("Category summary:", json.dumps(category_summary, ensure_ascii=False), flush=True)
    print(f"Wrote real {RESULTS_FILE} (fake={results['meta']['fake']})", flush=True)


if __name__ == "__main__":
    main()
