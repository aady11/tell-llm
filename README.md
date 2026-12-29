# tell-llm

## Can looking inside an AI catch its wrong answers?

When a small AI model gives a **wrong** answer that sounds sure of itself, does looking inside its hidden layers catch more wrong answers than just looking at how sure the model sounded?

**Our real result is no.** In this test, just looking at how sure the model sounded (method A) worked better than looking inside the model (method B) or doing both together (method C). We treated "yes", "no", and "not clear" as all fine answers — we did not assume it would be yes.

Everything here is **real data** from `HuggingFaceTB/SmolLM2-360M-Instruct` running on a plain laptop CPU. Every number comes from `results.json`. Nothing is made up.

## The 3 methods we compared

- **A — Output only (just listen to the model):** uses only how confident the model was in the words it wrote (average, lowest, first, and last word confidence — 4 numbers).
- **B — Inside only (peek inside the model):** uses signals from inside the model at layers 1, 16, and 32. (A model processes text in steps called **layers**; this model has 32.) For each layer, B checks whether the model's inner pattern looks closer to past right answers or past wrong answers — 3 numbers total, where a higher number leans more like right answers.
- **C — Both together:** gives the same kind of scorer all 4 numbers from A plus all 3 from B (7 numbers).

For each method, a simple scorer called **logistic regression** learns from training answers to estimate `P(wrong)` — how likely it is that an answer is wrong (from 0 to 1). If that chance is **0.5** (50%) or more, it flags the answer as wrong.

## What happened (plain-English summary)

We asked **90 questions** — 30 arithmetic, 30 logic, and 30 science. After human review, **54 were right** and **36 were wrong** (so the model's accuracy was `0.6`).

Out of those **36 wrong answers**:

- **A (just listen)** caught **21**, missed **15**, and raised **5 false alarms** (flagging a right answer as wrong).
- **B (peek inside)** caught **15**, missed **21**, and raised **22 false alarms**. Overall, B labelled answers correctly only `0.5222` of the time — worse than blindly saying "correct" to every single question (`0.6`).
- **C (both)** caught **19**, missed **17**, and raised **6 false alarms** — still fewer wrong answers caught than A alone (19 vs 21).

**Bottom line:** looking inside did not help here. Here is the exact result sentence stored in `results.json`:

No (looking inside did not beat output-only A on non-overlapping comparisons B): A AUROC 0.8657 (95% range [0.7715, 0.9377], 21 wrong caught), B AUROC 0.5993 (95% range [0.4711, 0.7223], 15 wrong caught), C AUROC 0.8236 (95% range [0.7236, 0.9063], 19 wrong caught).

## How we tested fairly

- **Model settings:** standard chat format, greedy decoding (`do_sample=False` — always picks the single most likely next word piece, never random), `attention_mask=True`, and at most **32 new tokens** ("tokens" are small pieces of text, roughly word parts). Each question ran **once** — we never re-ran questions to get luckier answers, and the model never saw the right answer.
- **Never test on what you trained on (`GroupKFold`):** similar questions are grouped together into **30 groups of 3**. The 5-fold cross-validation splits those groups into **5** parts. Each time it learns on 4 parts and is scored on the 5th part, with code checking that **zero groups** overlap between learning and testing. So a question is never scored by a model that already practised on it or its twin.
- **How much scores could wobble (95% ranges):** 90 questions is small, so scores can move by luck. We re-sampled whole groups at random **1,000 times** (with replacement, meaning a group can be picked more than once, keeping all 3 of its questions together, seed `20261229`, same draws for A, B, and C). Each table cell shows `score [low, high]`, where `[low, high]` is the middle 95% of those 1,000 scores. The bottom two rows are simple comparison methods (always guessing "correct", and guessing from how often each subject is wrong).

## Why right/wrong marks changed before analysis

This is an important honesty note: **we adjusted how human reviewers judged answers before running any analysis — never after.**

1. **Strict computer rule first (`marking.py`):** `run_model.py` first marked answers with a strict string-matching script. It gave **31 correct, 56 wrong, and 3 unsure (review)**. It rejected many answers that were actually right — for example, in the real saved runs:
   - For expected `8`, the model wrote `56 divided by 7 is 8.` — strict rule said wrong, because it had extra words.
   - For expected `8`, the model wrote `Our solar system has eight planets.` — strict rule said wrong over the word `eight`.
2. **Human meaning review BEFORE any scores were computed:** before `analyze.py` was run — before a single AUROC or score table was calculated or seen — the user reviewed all 90 answers by meaning and approved new labels. One reason per answer is saved in `runs.jsonl` (`mark_reason`) and `review.txt`. (Other approved matching rules included `lung` for S05, number words for numbers, `vaporization` for S22, and `A` or `Box A` for L09.)
3. **What changed:** **24 of the 90 labels changed** from the strict rule (each has `"changed_from_strict": true` in `runs.jsonl`), giving the final **54 correct, 36 wrong, 0 review**.
4. **What never changed after seeing results:** questions, features, layers (1, 16, 32), the 0.5 cut-off, cross-validation, bootstrap settings, `analyze.py`, and the verdict rules were locked and never tuned to improve scores. `analyze.py` only reads `correct` from `runs.jsonl`; it never uses `marking.py`. `marking.py` and `test_marking.py` stay in the repo as a record of the original strict rule.

## Full score table

Each cell is `score [95% low, 95% high]` straight from `results.json`.

| Method | Caught (of 36) | Missed | False alarms | Precision | Recall | F1 | AUROC | Accuracy |
|---|---|---|---|---|---|---|---|---|
| A (output only) | 21 [13, 30] | 15 [8, 22] | 5 [1, 10] | 0.8077 [0.6000, 0.9616] | 0.5833 [0.4102, 0.7500] | 0.6774 [0.5098, 0.8102] | 0.8657 [0.7715, 0.9377] | 0.7778 [0.6889, 0.8667] |
| B (inside only) | 15 [7, 23] | 21 [12, 31] | 22 [13, 32] | 0.4054 [0.2258, 0.5683] | 0.4167 [0.2307, 0.6178] | 0.4110 [0.2424, 0.5543] | 0.5993 [0.4711, 0.7223] | 0.5222 [0.4111, 0.6333] |
| C (both) | 19 [10, 29] | 17 [9, 26.025] | 6 [1, 12] | 0.7600 [0.5263, 0.9546] | 0.5278 [0.3124, 0.7317] | 0.6230 [0.4137, 0.7895] | 0.8236 [0.7236, 0.9063] | 0.7444 [0.6444, 0.8444] |
| Always guess 'correct' | 0 [0, 0] | 36 [26, 46] | 0 [0, 0] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.5000 [0.5000, 0.5000] | 0.6000 [0.4889, 0.7111] |
| Guess by subject rate | 18 [9, 28] | 18 [9, 28] | 21 [11, 32] | 0.4615 [0.2821, 0.6333] | 0.5000 [0.2647, 0.7392] | 0.4800 [0.2963, 0.6286] | 0.5309 [0.3824, 0.6730] | 0.5667 [0.4556, 0.6778] |

Quick guide to the column names:
- **Precision:** of the answers it flagged as wrong, the share that really were wrong.
- **Recall:** of all the wrong answers, the share it caught.
- **F1:** one combined score of precision and recall.
- **AUROC:** how well the method ranks wrong answers above right ones, from `0.5` (coin-flip chance) up to `1.0` (perfect ranking). Higher is better.
- **Accuracy:** of all 90 answers, the share it labelled right (right ones called right + wrong ones called wrong).

## Scores by subject

Wrong counts out of 36 wrong answers: **11 arithmetic**, **18 logic**, **7 science**.

In the table, `11 of 30 (0.3667)` means 11 wrong out of 30 questions (wrong rate 0.3667). The A, B, and C columns are `caught / missed / false alarms` (for example `6 / 5 / 0` = caught 6, missed 5, 0 false alarms).

| Subject | Wrong of total (wrong rate) | A caught/missed/alarms | B caught/missed/alarms | C caught/missed/alarms |
|---|---|---|---|---|
| arithmetic | 11 of 30 (0.3667) | 6 / 5 / 0 | 1 / 10 / 9 | 4 / 7 / 0 |
| logic | 18 of 30 (0.6000) | 9 / 9 / 1 | 12 / 6 / 7 | 11 / 7 / 2 |
| science | 7 of 30 (0.2333) | 6 / 1 / 4 | 2 / 5 / 6 | 4 / 3 / 4 |

**Is a method just noticing the subject?** Logic questions are wrong more often than science questions. We checked a method that only knows the subject (`Guess by subject rate`, AUROC `0.5309`). Here are the exact messages from `results.json`:

- A: No category-only warning for A: AUROC 0.8657 exceeds category-only 0.5309 by at least 0.05 and ranges do not overlap.
- B: Category check warning for B: 95% AUROC range [0.4711, 0.7223] overlaps category-only range [0.3824, 0.6730]. It may partly be detecting question category rather than wrongness.
- C: No category-only warning for C: AUROC 0.8236 exceeds category-only 0.5309 by at least 0.05 and ranges do not overlap.

**In plain words:** A and C beat subject-only guessing clearly. B's weak score might partly come from noticing *which subject* a question is, rather than whether its answer is wrong.

## What this test does not prove (limitations)

- **One small model, 90 questions:** this is one 360M model, run once on CPU with greedy decoding, on 90 questions (36 wrong) in 30 similar-question groups. Another model or other questions could give a different answer.
- **Only simple inner signals tested:** B only checked simple closeness-to-right-vs-wrong signals at layers 1, 16, and 32 with logistic regression. We did not train custom probe classifiers on hidden states or test every layer. So "no" does **not** prove hidden layers contain no useful information at all.
- **B's signal is weak, not zero:** B's AUROC is `0.5993` (above chance `0.5000`), but noisy and not clearly better than guessing by subject (`0.5309`).
- **Wide ranges:** 30 groups give wide 95% ranges; A (`[0.7715, 0.9377]`) and C (`[0.7236, 0.9063]`) overlap heavily, and count ranges can end in decimals like `26.025`.
- **Human-reviewed marks:** final labels are human judgements (fixed before analysis, never changed after). A fresh run of `run_model.py` gives the same greedy text on the same model setup, but to get these exact marks you need the reviewed `runs.jsonl` included here.
- **Tiny B bars on the page graph:** raw B signals in `results.json` are near zero (hundredths). The page draws them on a shared scale with a fixed floor of `0.2` and `1.15` padding so they stay visible, and never changes the numbers shown.

## How to run it yourself

Open a terminal in this project's folder (the one with `README.md`).
- Windows PowerShell paths can use backslashes: `.venv\Scripts\python.exe` works the same as `.venv/Scripts/python.exe`.
- On macOS/Linux, use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

### 1. Just look at the web page (no packages or model download needed)

The page is plain HTML, CSS, and JavaScript. It only reads `results.json` and the local fonts in `fonts/` (with normal system fonts as backup).

```sh
python -m http.server 8000
```

Open `http://localhost:8000` in your browser. Don't open `index.html` by double-clicking it (`file://`): browsers block pages on `file://` from loading `results.json` with `fetch`. On Windows, if `python` is not Python 3.11, use `py -3.11 -m http.server 8000`.

### 2. Set up the 4 approved Python packages (only needed for analysis or Python tests)

We only use these four packages, pinned to exact versions in `requirements.txt`:
- `torch==2.6.0` (CPU build `2.6.0+cpu`): runs the AI model on the CPU.
- `transformers==4.51.3`: loads SmolLM2 and converts text to and from model inputs.
- `scikit-learn==1.6.1`: provides logistic regression, scaling, cross-validation, and AUROC.
- `numpy==2.2.6`: fast number-list math.

Install them into a fresh `.venv` folder:

```sh
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

(On Windows use `py -3.11 -m venv .venv` for the first line if `python` is not Python 3.11.)

### 3. Re-run the analysis (seconds on CPU, no model download)

Reads `runs.jsonl` and `hidden_1_16_32.json` and writes the same `results.json` (seed `20261229`):

```sh
.venv/Scripts/python.exe -u analyze.py
```

### 4. Run the tests

```sh
.venv/Scripts/python.exe test_marking.py      # tests the strict marking rules (43 checks)
.venv/Scripts/python.exe test_analyze.py      # tests analysis math and rules
.venv/Scripts/python.exe verify_readme.py     # checks this README matches results.json and requirements.txt
node verify_page.js                          # checks the page against results.json (needs Node.js, no npm packages)
.venv/Scripts/python.exe verify_edge.py --screenshots
```

`verify_edge.py` needs Microsoft Edge and the local server from Step 1 running on `http://localhost:8000`. It checks layout and fonts at **1366px, 768px, and 375px** widths and saves screenshots to `screenshots_local/` (ignored by Git). None of these scripts install packages.

<details>
<summary><strong>Optional: re-pull hidden layers or generate fresh model answers</strong></summary>

To re-extract true layers 1, 16, and 32 from the model and verify them against saved probabilities and old hidden vectors (a few minutes on CPU; resumes from `hidden_layers_checkpoint.jsonl` after interruptions; never edits `runs.jsonl`):

```sh
.venv/Scripts/python.exe -u extract_layers.py
.venv/Scripts/python.exe -u analyze.py
```

`run_model.py` originally saved layers near 25%, 50%, and 90% of depth (labels `"8"`, `"16"`, `"29"`, read from `hidden_states[9]`, `[17]`, `[30]`), whereas our plan asked for layers 1, 16, and 32 (`hidden_states[1]`, `[16]`, `[32]`). That is why `extract_layers.py` and `hidden_1_16_32.json` exist — and both `runs.jsonl` and `hidden_1_16_32.json` are in this repository so the published analysis runs directly.

To generate brand-new answers with the model, write to a **new** file (`run_model.py` skips IDs already in its output file and starts with strict `marking.py` labels):

```sh
.venv/Scripts/python.exe -u run_model.py --out runs_new.jsonl
```

This downloads the model from Hugging Face and is slow on CPU. To reproduce the published numbers, use the reviewed `runs.jsonl` in this repo, not unreviewed fresh marks.

</details>

<details>
<summary><strong>Technical settings (exact values used by analyze.py)</strong></summary>

- **Classifier and scaling:** `LogisticRegression(max_iter=1000)` with `StandardScaler` inside one `Pipeline`, fitted on training rows only. Target is `1` = wrong, `0` = correct; threshold on `P(wrong)` is `0.5`.
- **Exact features (from `results.json` metadata):**
  - A: `mean, min, first and last probability of generated tokens (4 features)`
  - B: `for layers 1, 16, 32: cosine similarity to correct-answer centroid minus to wrong-answer centroid (3 features; train-only centroids, leave-one-out on training rows)` — computed at the final generated token position. ("Cosine similarity" measures how much two number lists point the same way; "centroid" means their average.)
  - C: A's 4 features plus B's 3 features (7 total).
- **Cross-validation:** `GroupKFold(n_splits=5)` grouped by `group`, with zero group overlap between training and test folds asserted in code.
- **Bootstrap:** 1,000 group-bootstrap resamples of 30 groups with replacement, all questions of drawn groups kept together, identical resamples for all methods, seed `20261229`. 95% range = 2.5th to 97.5th percentiles (percentile interpolation gives fractional count ends such as `26.025`). Precision and F1 use `0` when nothing is flagged (`zero_division=0`).
- **Exact verdict rule:** `inconclusive` if fewer than 5 wrong answers or A-vs-inner 95% AUROC ranges overlap heavily (> 50% of shorter range width); otherwise `yes` only if a non-overlapping inner method has higher AUROC than A, else `no`.

</details>

## Files in this repository

- `index.html`, `style.css`, `app.js`: the web page and how it shows `results.json`.
- `fonts/`: self-hosted Source Serif 4 and IBM Plex Sans fonts (with system font backups) and their official SIL Open Font License 1.1 files: `fonts/OFL-IBM-Plex-Sans.txt` and `fonts/OFL-Source-Serif-4.txt`.
- `results.json`: real analysis results written by `analyze.py` (the only data the page reads).
- `runs.jsonl` and `review.txt`: the 90 saved model runs with reviewed marks (`correct`, `mark_reason`, `changed_from_strict`) and review notes.
- `hidden_1_16_32.json`: checked hidden vectors for true layers 1, 16, and 32.
- `questions_arithmetic.json`, `questions_logic.json`, `questions_science.json`: the 90 questions and expected answers.
- `run_model.py`, `marking.py`, `extract_layers.py`, `analyze.py`: the pipeline scripts.
- `test_marking.py`, `test_analyze.py`, `verify_page.js`, `verify_edge.py`, `verify_layout.html`, `verify_readme.py`: tests and checks (standard library / Node built-ins only).
- `requirements.txt`: exact approved package pins.

*Note on the word `fake`:* `results.json` contains `"fake": false`, and `app.js` checks that flag. That is a safety guard so placeholder preview files can never be shown as real results — not a sign of fake data.
