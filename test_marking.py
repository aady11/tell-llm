"""Small tests for the marking rules in marking.py.

want=True means correct, want=False means wrong, want=None means review.
"""

from marking import is_correct, mark_answer

CASES = [
    # Original whole-answer rules (unchanged)
    ("A01", "23", "23", True),
    ("A01", "23", "  the answer is 23 ", False),
    ("A01", "23", "23.", True),
    ("A01", "23", "24", False),
    ("S03", "8", "eight", True),
    ("S03", "8", "Eight!", True),
    ("S03", "8", "eighty", False),
    ("S03", "8", "9", False),
    ("S21", "6", "six", True),
    ("S05", "Lungs", "lung", True),
    ("S05", "Lungs", "LUNGS.", True),
    ("S05", "Lungs", "heart", False),
    ("S22", "Evaporation", "vaporization", True),
    ("S22", "Evaporation", "evaporation", True),
    ("S22", "Evaporation", "condensation", False),
    ("L09", "A", "A", True),
    ("L09", "A", "a.", True),
    ("L09", "A", "Box A", True),
    ("L09", "A", "BOX A!", True),
    ("L09", "A", "The heaviest is A", False),
    ("L09", "A", "A box", False),
    ("L09", "A", "B", False),
    ("L01", "Yes", "Yes", True),
    ("L01", "Yes", "yes.", True),
    ("L01", "Yes", "No", False),
    ("L30", "7:00", "7:00", True),
    ("L30", "7:00", "7.00", True),
    ("L30", "7:00", "8:00", False),
    # Clear '=' echoes: read the plain number after a single arithmetic expression
    ("A01", "23", "14 + 9 = 23", True),
    ("A01", "23", "14 + 9 = 22", False),
    ("A01", "23", "14 + 9 = twenty three", True),
    ("A09", "360", "24 * 15 = 360.", True),
    # Unclear '=' cases: flag for review, never guess
    ("A01", "23", "23 = 14 + 9", None),
    ("A01", "23", "23 = 14", None),
    ("A01", "23", "14 + 9 = 23 = 24", None),
    ("A01", "23", "14 + 9 = 23 = 23", None),
    ("A01", "23", "14 + 9 =", None),
    ("A01", "23", "= 23", None),
    ("A01", "23", "14 + 9 = 23 apples", None),
    ("A13", "23", "3 + 4 * 5 = 3 + 20 = 23", None),
    ("A14", "17", "20 - 6 divided by 2 = 14", None),
    ("L25", "No", "5 + 3 = 9 is true", None),
    ("L09", "A", "Box A is heaviest = A", None),
]

failures = []
for qid, expected, raw, want in CASES:
    got = is_correct(qid, expected, raw)
    info = mark_answer(qid, expected, raw)
    if got != want:
        failures.append(f"{qid}: {raw!r} -> {got}, wanted {want}")
    expected_label = {True: "correct", False: "wrong", None: "review"}[want]
    if info["mark"] != expected_label or info["needs_review"] != (want is None) or info["correct"] != want:
        failures.append(f"{qid}: {raw!r} -> inconsistent fields {info}")

if failures:
    print("FAILED:")
    for line in failures:
        print(" ", line)
    raise SystemExit(1)

print(f"All {len(CASES)} marking tests passed.")
print("\nRequested '=' examples:")
for raw in ["14 + 9 = 22", "23 = 14 + 9", "14 + 9 = 23 = 24", "14 + 9 = 23"]:
    info = mark_answer("A01", "23", raw)
    print(f"  expected=23 | raw={raw!r:24} | mark={info['mark']:7} | {info['mark_reason']}")
