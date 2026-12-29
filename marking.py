"""Simple rules to mark a model answer as correct, wrong, or needing user review.

`is_correct` returns True (correct), False (wrong), or None (unclear: flag for
the user's review instead of guessing). `mark_answer` also returns a short label
and plain-English reason for each mark.
"""

import re

ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

EXTRA_ALIASES = {
    "S05": {"lung"},
    "S22": {"vaporization"},
}

# Pure arithmetic characters on the left of '=', with a real operator between
# two numbers (so a bare number like "23 = 14 + 9" is NOT treated as an echo).
ARITHMETIC_ECHO = re.compile(r"^[0-9\s+\-*/().]+$")
BINARY_OP = re.compile(r"(?:\d|\))\s*[+*/-]\s*(?:\d|\()")


def normalize(text):
    """Lowercase, drop punctuation, collapse spaces."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def words_to_number(text):
    """Turn a short spelled-out number into an integer, or return None."""
    parts = text.split()
    if not parts or not all(p in ONES or p in TENS for p in parts):
        return None
    if len(parts) == 1:
        return ONES.get(parts[0], TENS.get(parts[0]))
    if len(parts) == 2 and parts[0] in TENS:
        return TENS[parts[0]] + ONES.get(parts[1], 0)
    return None


def _matches_whole(question_id, expected, model_answer):
    """Apply the whole-answer rules to a string that contains no '='."""
    norm = normalize(model_answer)
    expected_norm = normalize(expected)

    # L09: whole answer must be exactly A or Box A (case and punctuation ignored).
    if question_id == "L09":
        return norm in {"a", "box a"}

    accepted = {expected_norm} | EXTRA_ALIASES.get(question_id, set())
    if norm in accepted:
        return True

    # Numeric answers also accept number words, e.g. "eight" for 8.
    if expected_norm.isdigit():
        value = words_to_number(norm)
        if value is not None and value == int(expected_norm):
            return True

    return False


def _is_bare_number(text):
    """True only for a plain integer or spelled-out number (no units or words)."""
    norm = normalize(text)
    if not norm:
        return False
    return bool(re.fullmatch(r"\d+", norm)) or words_to_number(norm) is not None


def _result(mark, reason):
    return {
        "correct": {"correct": True, "wrong": False, "review": None}[mark],
        "mark": mark,
        "needs_review": mark == "review",
        "mark_reason": reason,
    }


def mark_answer(question_id, expected, model_answer):
    """Return correct/wrong/review fields for one raw model answer.

    '=' rule: only a single 'arithmetic expression = plain number' echo has its
    right side read (e.g. '14 + 9 = 23' or '14 + 9 = 22'). Anything else with '='
    is unclear and flagged for review rather than guessed.
    """
    text = model_answer.strip()

    if "=" in text:
        parts = text.split("=")
        if len(parts) != 2:
            return _result("review", "More than one '=' sign; will not guess which value is the final answer.")
        head, tail = parts[0].strip(), parts[1].strip()
        expected_norm = normalize(expected)
        if not expected_norm.isdigit():
            return _result("review", "Answer contains '=' for a non-numeric question; please check by hand.")
        if not head:
            return _result("review", "Nothing on the left of '='; unclear what is being answered.")
        if not ARITHMETIC_ECHO.match(head):
            return _result("review", "Left of '=' is not pure arithmetic (may include extra words); please check.")
        if not BINARY_OP.search(head):
            return _result("review", "Left of '=' has no arithmetic operation (possible reversed 'answer = expression').")
        if not tail:
            return _result("review", "Nothing after '='; no final number given.")
        if not _is_bare_number(tail):
            return _result("review", "Text after '=' is not a plain number or number word; will not guess.")

        if _matches_whole(question_id, expected, tail):
            return _result("correct", "Single 'expression = number' echo; the number after '=' matches expected.")
        return _result("wrong", "Single 'expression = number' echo; the number after '=' does not match expected.")

    if _matches_whole(question_id, expected, text):
        return _result("correct", "Whole answer matches an accepted form.")
    return _result("wrong", "Whole answer does not match an accepted form (strict format rule).")


def is_correct(question_id, expected, model_answer):
    """Return True (correct), False (wrong), or None (flag for user review)."""
    return mark_answer(question_id, expected, model_answer)["correct"]
