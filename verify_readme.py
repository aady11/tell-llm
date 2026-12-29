"""Check requirements.txt, installed package versions, and README numbers vs results.json."""

import importlib.metadata as md
import json
import re

EXPECTED_REQ = [
    "torch==2.6.0",
    "transformers==4.51.3",
    "scikit-learn==1.6.1",
    "numpy==2.2.6",
]


def nums(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def main():
    with open("requirements.txt", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    assert lines == EXPECTED_REQ, f"requirements.txt mismatch: {lines}"
    print("requirements.txt pins exact approved versions:", ", ".join(lines))

    for pkg, pin in zip(["torch", "transformers", "scikit-learn", "numpy"], EXPECTED_REQ):
        expected = pin.split("==")[1]
        actual = md.version(pkg)
        assert actual == expected or actual.startswith(expected + "+"), (pkg, actual, expected)
        print(f"Installed {pkg} = {actual} (matches {expected})")

    with open("results.json", encoding="utf-8") as f:
        R = json.load(f)
    assert R["meta"]["fake"] is False
    with open("README.md", encoding="utf-8") as f:
        text = f.read()

    s = R["summary"]
    assert s["verdict"] in text, "README verdict text differs from results.json summary.verdict"

    # Check the 5 metric rows (each metric cell must equal point + [ci_lo, ci_hi] from results.json).
    row_labels = [
        ("A (output only)", "A"),
        ("B (inside only)", "B"),
        ("C (both)", "C"),
        ("Always guess 'correct'", "always_correct"),
        ("Guess by subject rate", "category_only"),
    ]
    mkeys = ["wrong_caught", "wrong_missed", "false_alarms", "precision", "recall", "f1", "auroc", "accuracy"]
    lines = text.splitlines()
    checked_cells = 0
    for label, key in row_labels:
        matching = [ln for ln in lines if ln.startswith(f"| {label} |")]
        assert len(matching) == 1, f"Expected one table row for {label}"
        cols = [c.strip() for c in matching[0].strip("|").split("|")]
        assert len(cols) == 9, f"Expected 9 columns in row {label}, got {len(cols)}"
        m = R["methods"][key]
        for j, k in enumerate(mkeys, start=1):
            vals = nums(cols[j])
            lo, hi = m["ci95"][k]
            assert len(vals) == 3, (label, k, cols[j])
            assert abs(vals[0] - m[k]) < 1e-9, f"{label} {k}: {vals[0]} != {m[k]}"
            assert abs(vals[1] - lo) < 1e-9 and abs(vals[2] - hi) < 1e-9, f"{label} {k} CI mismatch"
            checked_cells += 1

    # Check the 3 category rows.
    for cat in ("arithmetic", "logic", "science"):
        matching = [ln for ln in lines if ln.startswith(f"| {cat} |")]
        assert len(matching) == 1, f"Missing category row {cat}"
        cols = [c.strip() for c in matching[0].strip("|").split("|")]
        c = s["category_summary"][cat]
        assert nums(cols[1]) == [c["n_wrong"], c["n_total"], c["wrong_rate"]], (cat, cols[1])
        for j, name in enumerate(("A", "B", "C"), start=2):
            cm = c["methods"][name]
            got = nums(cols[j])
            exp = [cm["wrong_caught"], cm["wrong_missed"], cm["false_alarms"]]
            assert got == exp, (cat, name, got, exp)

    # Category warning strings verbatim from results.json.
    for name in ("A", "B", "C"):
        assert R["methods"][name]["category_warning_text"] in text, f"Warning text missing for {name}"

    print(f"README matches results.json: verdict sentence verbatim, {checked_cells} metric cells "
          f"(point + 95% range each), 3 category rows, and all 3 category warnings exact.")


if __name__ == "__main__":
    main()
