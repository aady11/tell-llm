# tell-llm

## The question

When `HuggingFaceTB/SmolLM2-360M-Instruct` gives a wrong answer that sounds right, can looking inside the model (its hidden layers) catch wrong answers better than looking only at its output (how sure it was of each word)?

"No" or "inconclusive" are valid answers. The real result here is **no**. This page and repository report only real model outputs and real analysis (`results.json`); placeholder preview data are never used.

## Method

- **Model and decoding:** `HuggingFaceTB/SmolLM2-360M-Instruct` on CPU, chat template, greedy decoding (`do_sample=False`), `attention_mask=True`, max 32 new tokens. Each question was run once; answers are never re-sampled for a better result.
- **Questions:** 90 questions — 30 arithmetic, 30 logic, 30 science — in 30 groups of 3 similar questions (`group`). `questions_*.json` holds the questions and expected answers.
- **Labels:** user-approved **meaning-based** marks in `runs.jsonl` (`correct`), with one reason per answer in `review.txt`: **54 correct, 36 wrong, 0 review** (model accuracy `0.6`). See [Marking rules changed before analysis](#marking-rules-changed-before-analysis).
- **Fixed features (never changed after seeing scores):**
  - **A (output only, 4 features):** mean, minimum, first, and last generated-token probability.
  - **B (inside only, 3 features):** for true transformer layers **1, 16, and 32** (`hidden_states[1]`, `[16]`, `[32]` at the final generated token), cosine similarity to the correct-answer centroid minus cosine similarity to the wrong-answer centroid. Centroids are built only from training-fold answers (leave-one-out on training rows). Higher signal = leans more like correct answers.
  - **C (both together, 7 features):** A's 4 features plus B's 3 features.
  - *Layer note:* `run_model.py` saved vectors under keys `"8"`, `"16"`, `"29"` (read from `hidden_states[9]`, `[17]`, `[30]`). `extract_layers.py` extracts and verifies true layers 1, 16, and 32 into `hidden_1_16_32.json` without generating new text, checking every saved token probability and old hidden vector on a full-sequence forward pass. It never edits `runs.jsonl`. Both `runs.jsonl` and `hidden_1_16_32.json` are included in this repository.
- **Classifier and cross-validation:** `LogisticRegression(max_iter=1000)` with `StandardScaler` fitted on training rows only (`Pipeline`), `GroupKFold(n_splits=5)` by `group` (zero group overlap between training and test folds, asserted in code). Target is `1` = wrong answer; an answer is flagged wrong when estimated `P(wrong) >= 0.5` (fixed threshold).
- **95% ranges and pre-locked rules:** 95% group-bootstrap ranges (`ci95`) from 1,000 resamples of whole groups with replacement (seed `20261229`, identical resamples for all methods; percentile interpolation can give fractional count endpoints such as `26.025`). Precision and F1 are `0` when nothing is flagged (`zero_division=0`). Verdict rule: `inconclusive` if fewer than 5 wrong answers or A-vs-inner 95% AUROC ranges overlap heavily (> 50% of the shorter range width); otherwise `yes` only if a non-overlapping inner method has higher AUROC than A, else `no`. Category-warning rule checks whether a method's AUROC could partly come from subject difficulty rates (`category_only` baseline).

## Marking rules changed before analysis

- **First-pass strict rule:** `run_model.py` initially marked each answer with `marking.py`, a simple strict whole-answer string rule. Under that strict rule, the same 90 model answers scored **31 correct, 56 wrong, and 3 marked as needing review (`correct: null`)**.
- **Changed before any analysis ran:** **before `analyze.py` was run — before any logistic regression scores, AUROCs, or bootstrap ranges were computed or looked at** — the answers were reviewed by meaning and relabelled with user-approved marks (`mark_rule` = `"meaning-based (user approved)"` in `runs.jsonl`, one reason per answer in `review.txt`). Approved equivalences included `lung` for S05, number words such as `eight` for numeric answers, `vaporization` for S22, and `A` or `Box A` as the whole answer for L09; answers giving the right final result in an equation or sentence (for example `14 + 9 = 23` when the strict rule wanted only `23`) were marked by meaning.
- **What changed numerically:** **24 of the 90 labels changed from the strict rule** (each is flagged by `"changed_from_strict": true` in `runs.jsonl`), producing the final **54 correct / 36 wrong / 0 review** split.
- **What did not change after seeing results:** the questions, the features, the chosen layers (1, 16, 32), the 0.5 threshold, the cross-validation and bootstrap settings, `analyze.py`, and the verdict/category-warning rules were locked and never tuned after results were seen. `analyze.py` reads `correct` from `runs.jsonl` and never calls `marking.py`. `marking.py` and `test_marking.py` are kept here as the original strict first-pass rule and its unit tests. Human-reviewed meaning marks can carry human judgement; that is listed under [Limitations](#limitations).

## Real results

**Verdict (`verdict_label` = `no`):**

No (looking inside did not beat output-only A on non-overlapping comparisons B): A AUROC 0.8657 (95% range [0.7715, 0.9377], 21 wrong caught), B AUROC 0.5993 (95% range [0.4711, 0.7223], 15 wrong caught), C AUROC 0.8236 (95% range [0.7236, 0.9063], 19 wrong caught).

Out-of-fold scores on all 90 questions (`value [95% low, 95% high]`) straight from `results.json`:

| Method | Caught (of 36) | Missed | False alarms | Precision | Recall | F1 | AUROC | Accuracy |
|---|---|---|---|---|---|---|---|---|
| A (output only) | 21 [13, 30] | 15 [8, 22] | 5 [1, 10] | 0.8077 [0.6000, 0.9616] | 0.5833 [0.4102, 0.7500] | 0.6774 [0.5098, 0.8102] | 0.8657 [0.7715, 0.9377] | 0.7778 [0.6889, 0.8667] |
| B (inside only) | 15 [7, 23] | 21 [12, 31] | 22 [13, 32] | 0.4054 [0.2258, 0.5683] | 0.4167 [0.2307, 0.6178] | 0.4110 [0.2424, 0.5543] | 0.5993 [0.4711, 0.7223] | 0.5222 [0.4111, 0.6333] |
| C (both) | 19 [10, 29] | 17 [9, 26.025] | 6 [1, 12] | 0.7600 [0.5263, 0.9546] | 0.5278 [0.3124, 0.7317] | 0.6230 [0.4137, 0.7895] | 0.8236 [0.7236, 0.9063] | 0.7444 [0.6444, 0.8444] |
| Always guess 'correct' | 0 [0, 0] | 36 [26, 46] | 0 [0, 0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.5000 [0.5000, 0.5000] | 0.6000 [0.4889, 0.7111] |
| Guess by subject rate | 18 [9, 28] | 18 [9, 28] | 21 [11, 32] | 0.4615 [0.2821, 0.6333] | 0.5000 [0.2647, 0.7392] | 0.4800 [0.2963, 0.6286] | 0.5309 [0.3824, 0.6730] | 0.5667 [0.4556, 0.6778] |

**Wrong-answer counts:**

- **36 of 90 answers are wrong** (54 correct): **11** wrong in arithmetic, **18** in logic, **7** in science.
- **A caught 21** of the 36 wrong answers, missed 15, and raised 5 false alarms on correct answers.
- **B caught 15**, missed 21, and raised 22 false alarms (accuracy 0.5222, below simply always saying "correct" at 0.6000).
- **C caught 19**, missed 17, and raised 6 false alarms — also below A on wrong answers caught (19 vs 21) and on AUROC (0.8236 vs 0.8657).

| Subject | Wrong of total (wrong rate) | A caught/missed/alarms | B caught/missed/alarms | C caught/missed/alarms |
|---|---|---|---|---|
| arithmetic | 11 of 30 (0.3667) | 6 / 5 / 0 | 1 / 10 / 9 | 4 / 7 / 0 |
| logic | 18 of 30 (0.6000) | 9 / 9 / 1 | 12 / 6 / 7 | 11 / 7 / 2 |
| science | 7 of 30 (0.2333) | 6 / 1 / 4 | 2 / 5 / 6 | 4 / 3 / 4 |

Category check outputs from `results.json`:

- `A`: No category-only warning for A: AUROC 0.8657 exceeds category-only 0.5309 by at least 0.05 and ranges do not overlap.
- `B`: Category check warning for B: 95% AUROC range [0.4711, 0.7223] overlaps category-only range [0.3824, 0.6730]. It may partly be detecting question category rather than wrongness.
- `C`: No category-only warning for C: AUROC 0.8236 exceeds category-only 0.5309 by at least 0.05 and ranges do not overlap.

## Limitations

- **One small model, 90 questions:** one 360M-parameter model, CPU greedy decoding, 90 questions, 36 wrong answers, 30 groups of similar questions. Results may not transfer to other models, temperatures, or tasks.
- **Only simple, fixed inner features tested:** B and C use only centroid-cosine signals at layers 1, 16, and 32 with logistic regression. Trained linear or nonlinear probes on other layers or token positions were not tried, so this does not show that hidden states contain no usable signal.
- **"No" does not mean zero inner signal:** B's AUROC (0.5993) is above chance (0.5000) but weak, noisy, and not clearly better than the subject-rate-only baseline (0.5309, overlapping ranges).
- **Wide 95% uncertainty ranges:** 30 groups give wide bootstrap intervals; A and C ranges overlap heavily, and count ranges can have fractional bounds such as `26.025` from percentile interpolation.
- **Human labels after review:** final marks are reviewed meaning-based human judgements rather than a pure string rule (though they were fixed before analysis and never changed after seeing scores). A separate fresh run of `run_model.py` on different hardware or versions would produce the same greedy text on the same model weights, but reproducing the exact published labels requires the reviewed `runs.jsonl` in this repository.
- **Real B signals are small:** raw signal values in `results.json` are near zero (on the order of hundredths); the page plots them on a shared symmetric scale with the fixed floor `0.2` and multiplies by `1.15` padding, and never rescales the displayed numbers.

## How to run

Only four Python packages are used, pinned to exact versions in `requirements.txt`: `torch==2.6.0` (CPU build `2.6.0+cpu`), `transformers==4.51.3`, `scikit-learn==1.6.1`, and `numpy==2.2.6`. Run commands in the project folder (the folder containing `README.md`). On Windows, replace `.venv/Scripts/python.exe` below with `.venv\Scripts\python.exe` if you prefer backslashes; on macOS/Linux the interpreter is `.venv/bin/python`.

**1. Create `.venv` and install the four packages:**

```sh
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

(On macOS/Linux use `.venv/bin/python -m pip install ...`. On Windows if `python` is not Python 3.11, use `py -3.11 -m venv .venv` for the first line.)

**2. View the page** (plain HTML/CSS/JS — it only reads `results.json` and local `fonts/`, so it needs **no Python packages and no model download**):

```sh
python -m http.server 8000
```

Open `http://localhost:8000`. Use a local HTTP server rather than opening `index.html` via `file://`, because the page loads `results.json` with `fetch`. The page is also static-host friendly (for example GitHub Pages) because the fonts are self-hosted in `fonts/` with system fallbacks.

**3. Re-run the locked analysis on the included real answers and reviewed marks** (reads `runs.jsonl` and `hidden_1_16_32.json`, writes `results.json` deterministically with seed `20261229`, takes seconds on CPU, no model download):

```sh
.venv/Scripts/python.exe -u analyze.py
```

To re-extract and re-verify the layer 1, 16, and 32 hidden vectors from the model first (CPU forward passes, a few minutes on a small laptop, resumable via `hidden_layers_checkpoint.jsonl`, never edits `runs.jsonl`):

```sh
.venv/Scripts/python.exe -u extract_layers.py
.venv/Scripts/python.exe -u analyze.py
```

**4. To generate fresh model answers from scratch** (optional, downloads the model from Hugging Face, slow on CPU):

`run_model.py` skips question IDs already present in its output file, so writing into the existing `runs.jsonl` without care will mix or skip runs. Write to a separate file instead:

```sh
.venv/Scripts/python.exe -u run_model.py --out runs_new.jsonl
```

Fresh runs use the strict `marking.py` rule for their initial labels. To reproduce the published numbers, use the reviewed `runs.jsonl` and `hidden_1_16_32.json` included here with `analyze.py` rather than unreviewed fresh marks.

**5. Run the tests and page checks:**

```sh
.venv/Scripts/python.exe test_marking.py      # 43 checks of strict marking.py rules
.venv/Scripts/python.exe test_analyze.py      # analysis math, CV grouping, scaling, bootstrap, verdict rules
.venv/Scripts/python.exe verify_readme.py     # README numbers and pins vs results.json and requirements.txt
node verify_page.js                          # page values vs results.json (needs Node.js)
.venv/Scripts/python.exe verify_edge.py --screenshots
```

`verify_edge.py` needs a local server on port `http://localhost:8000` and Microsoft Edge installed locally. It checks layout, text overlaps, fonts, and font sizes at **1366px, 768px, and 375px** widths and saves full-page screenshots to `screenshots_local/` (git-ignored, for human visual review). All verification scripts install zero packages.

### Files in this repository

- `index.html`, `style.css`, `app.js`, `fonts/`: static page and self-hosted Source Serif 4 / IBM Plex Sans fonts (SIL Open Font License 1.1) with system fallbacks. Official license texts are included at `fonts/OFL-IBM-Plex-Sans.txt` and `fonts/OFL-Source-Serif-4.txt`.
- `results.json`: real analysis output read by the page (written by `analyze.py`).
- `runs.jsonl`, `review.txt`: the 90 saved model runs with reviewed marks (`correct`, `mark_reason`, `changed_from_strict`) and review notes.
- `hidden_1_16_32.json`: verified hidden vectors for true layers 1, 16, 32.
- `questions_arithmetic.json`, `questions_logic.json`, `questions_science.json`: the 90 approved questions.
- `run_model.py`, `marking.py`, `extract_layers.py`, `analyze.py`: pipeline scripts.
- `test_marking.py`, `test_analyze.py`, `verify_page.js`, `verify_edge.py`, `verify_layout.html`, `verify_readme.py`: tests and page checks (stdlib / Node built-ins only).
- `requirements.txt`: exact approved package pins.
- `results.json` also carries metadata field `"fake": false` and `app.js` checks that flag to refuse placeholder files — that flag is a safeguard confirming the results are real, not placeholder data.

## Built with Open Code's help

This project was built with the help of **Open Code (OpenCode, an AI coding agent)**, directed and reviewed by the user. The user approved all 90 questions and answers in three batches, approved the packages and model settings, reviewed and approved the marking changes before analysis, reviewed the page design with clearly labelled placeholder preview data before real results were put into it, and reviewed the final page. Every number displayed on the page and in the results tables comes from `results.json` computed by `analyze.py` on the real runs — no numbers were typed by hand or invented.
