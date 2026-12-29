"""Run the model once per question and save each result immediately.

Usage:
  .venv\\Scripts\\python.exe run_model.py --limit 3
  .venv\\Scripts\\python.exe run_model.py
  .venv\\Scripts\\python.exe run_model.py --ids A01,A02,A03 --out rerun_first3.jsonl
"""

import argparse
import json
import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from marking import mark_answer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
QUESTION_FILES = [
    "questions_arithmetic.json",
    "questions_logic.json",
    "questions_science.json",
]
RUNS_FILE = "runs.jsonl"

SETTINGS = {
    "chat_template": True,
    "attention_mask": True,
    "do_sample": False,
    "max_new_tokens": 32,
}


def load_questions():
    questions = []
    for path in QUESTION_FILES:
        with open(path, encoding="utf-8") as f:
            questions.extend(json.load(f))
    return questions


def completed_ids(runs_file=RUNS_FILE):
    if not os.path.exists(runs_file):
        return set()
    done = set()
    with open(runs_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(json.loads(line)["id"])
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many NEW questions (for a small test).")
    parser.add_argument("--ids", type=str, default=None,
                        help="Comma-separated question IDs to run (e.g. A01,A02,A03).")
    parser.add_argument("--out", type=str, default=RUNS_FILE,
                        help="JSONL file to append results to (default: runs.jsonl).")
    args = parser.parse_args()

    questions = load_questions()
    done = completed_ids(args.out)
    if args.ids is not None:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        known = {q["id"] for q in questions}
        unknown = wanted - known
        if unknown:
            raise SystemExit(f"Unknown question IDs: {sorted(unknown)}")
        todo = [q for q in questions if q["id"] in wanted and q["id"] not in done]
    else:
        todo = [q for q in questions if q["id"] not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"Output: {args.out} | total questions: {len(questions)}, "
          f"already saved there: {len(done)}, to run now: {len(todo)}", flush=True)
    if not todo:
        return

    print(f"Loading {MODEL_ID} on CPU...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.eval()

    n_layers = model.config.num_hidden_layers
    layer_indices = sorted({
        max(0, min(n_layers - 1, round(n_layers * frac)))
        for frac in (0.25, 0.50, 0.90)
    })
    hidden_size = model.config.hidden_size
    print(f"Model hidden layers: {n_layers}; measuring layers {layer_indices}; "
          f"hidden size: {hidden_size}", flush=True)
    print(f"Settings: {SETTINGS}", flush=True)

    with open(args.out, "a", encoding="utf-8") as out:
        for q in todo:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": q["question"]}],
                tokenize=False,
                add_generation_prompt=SETTINGS["chat_template"],
            )
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"] if SETTINGS["attention_mask"] else None
            prompt_len = input_ids.shape[1]

            gen_kwargs = {}
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask
            with torch.no_grad():
                generated = model.generate(
                    input_ids,
                    **gen_kwargs,
                    max_new_tokens=SETTINGS["max_new_tokens"],
                    do_sample=SETTINGS["do_sample"],
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_ids = generated[0, prompt_len:]

            # One forward pass over prompt + generated text gives both
            # token probabilities and hidden states at the final token.
            full_mask = torch.ones_like(generated)
            with torch.no_grad():
                full = model(generated, attention_mask=full_mask, output_hidden_states=True)
            logits = full.logits[0, prompt_len - 1: prompt_len - 1 + len(new_ids)]
            probs = F.softmax(logits, dim=-1)
            token_probs = [float(probs[i, new_ids[i]]) for i in range(len(new_ids))]
            hidden = {
                str(idx): [float(x) for x in full.hidden_states[idx + 1][0, -1, :]]
                for idx in layer_indices
            }

            raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            tokens = [
                {"text": tokenizer.decode([int(tid)], skip_special_tokens=True),
                 "prob": round(p, 6)}
                for tid, p in zip(new_ids.tolist(), token_probs)
            ]
            record = {
                "id": q["id"],
                "category": q["category"],
                "group": q["group"],
                "question": q["question"],
                "expected": q["answer"],
                "raw": raw,
                "tokens": tokens,
                "settings": dict(SETTINGS),
                "hidden": hidden,
            }
            record.update(mark_answer(q["id"], q["answer"], raw))
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{q['id']} | mark={record['mark']} | raw={raw!r}", flush=True)


if __name__ == "__main__":
    main()
