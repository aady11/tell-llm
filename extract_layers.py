"""Extract hidden vectors from true layers 1, 16, and 32 for each saved answer.

Why: run_model.py saved vectors under keys "8", "16", "29" read from
hidden_states[9], [17], [30]. Phase 2 specifies layers 1, 16, 32 (hidden_states[1],
[16], [32] in Hugging Face indexing, where index 0 is the token embedding output).

No new text is generated. For each saved answer we do one full-sequence forward pass
(same shapes and attention mask as run_model.py's scoring pass) and verify every
saved token probability and all three saved hidden vectors before accepting layers
1, 16, and 32. Each verified answer is appended to a checkpoint file immediately so
an interrupted run resumes from what is saved. Never edits runs.jsonl or deletes files.
"""

import json
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
RUNS_FILE = "runs.jsonl"
CHECKPOINT_FILE = "hidden_layers_checkpoint.jsonl"
OUT_FILE = "hidden_1_16_32.json"
TARGET_LAYERS = [1, 16, 32]                          # 1-based transformer layer numbers
OLD_SAVED_TO_HF_INDEX = {"8": 9, "16": 17, "29": 30}    # idx + 1 used by run_model.py
PROB_TOL = 1e-4


def load_checkpoint(path):
    done = {}
    skipped = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["id"]] = rec
                except json.JSONDecodeError:
                    skipped += 1  # never delete; just ignore an unreadable line
    return done, skipped


def verify_and_extract(model, input_ids, prompt_len, r, text_to_ids, eos_ids):
    qid = r["id"]
    tokens = r["tokens"]
    n_gen = len(tokens)
    if n_gen == 0:
        raise SystemExit(f"{qid}: saved token list is empty; cannot extract final-token layer vector.")

    seq = []
    for i, tok in enumerate(tokens):
        cands = text_to_ids.get(tok["text"], [])
        if not cands:
            raise SystemExit(f"{qid} token {i}: no vocab ID decodes to {tok['text']!r}")
        default = cands[0]
        if i == n_gen - 1:
            for eid in eos_ids:
                if eid in cands:
                    default = eid
                    break
        seq.append(default)

    with torch.no_grad():
        for attempt in range(n_gen + 3):
            seq_tensor = torch.tensor([seq], dtype=torch.long)
            generated = torch.cat([input_ids, seq_tensor], dim=1)
            full_mask = torch.ones_like(generated)
            full = model(generated, attention_mask=full_mask, output_hidden_states=True)
            logits = full.logits[0, prompt_len - 1: prompt_len - 1 + n_gen]
            probs = torch.softmax(logits, dim=-1)

            first_bad = None
            local_max_err = 0.0
            local_argmax = 0
            for i, tok in enumerate(tokens):
                p_val = float(probs[i, seq[i]].item())
                err = abs(p_val - tok["prob"])
                local_max_err = max(local_max_err, err)
                if int(probs[i].argmax().item()) == seq[i]:
                    local_argmax += 1
                if err > PROB_TOL and first_bad is None:
                    first_bad = i

            if first_bad is None:
                # All token probabilities matched on exact full pass; check hidden vectors too.
                final_hs = full.hidden_states
                min_cos = 1.0
                max_diff = 0.0
                for old_key, hf_idx in OLD_SAVED_TO_HF_INDEX.items():
                    got = final_hs[hf_idx][0, -1, :].numpy().astype(np.float64)
                    ref = np.array(r["hidden"][old_key], dtype=np.float64)
                    cos = float(np.dot(got, ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                    diff = float(np.max(np.abs(got - ref)))
                    min_cos = min(min_cos, cos)
                    max_diff = max(max_diff, diff)
                if min_cos < 0.99999:
                    raise SystemExit(f"{qid}: hidden-vector mismatch (min cosine {min_cos:.8f}); refusing.")
                vecs = {str(L): [float(x) for x in final_hs[L][0, -1, :]] for L in TARGET_LAYERS}
                return {
                    "id": qid,
                    "vectors": vecs,
                    "n_tokens": n_gen,
                    "argmax_matches": local_argmax,
                    "max_prob_err": local_max_err,
                    "min_old_hidden_cos": min_cos,
                    "max_old_hidden_abs_diff": max_diff,
                    "passes_used": attempt + 1,
                }

            # All positions before first_bad already matched, so its prefix is exact:
            # choose the candidate ID whose full-pass probability matches saved probability.
            i = first_bad
            tok = tokens[i]
            cands = text_to_ids.get(tok["text"], [])
            best_cid, best_err = min(
                ((cid, abs(float(probs[i, cid].item()) - tok["prob"])) for cid in cands),
                key=lambda ce: ce[1],
            )
            if best_err > PROB_TOL:
                raise SystemExit(
                    f"{qid} token {i}: cannot match saved prob {tok['prob']} (best err {best_err:.3e}, text {tok['text']!r})"
                )
            seq[i] = best_cid

    raise SystemExit(f"{qid}: candidate correction did not converge; refusing to guess.")


def main():
    torch.set_num_threads(2)
    with open(RUNS_FILE, encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    expected_ids = [r["id"] for r in runs]

    done, skipped = load_checkpoint(CHECKPOINT_FILE)
    unknown = set(done) - set(expected_ids)
    if unknown:
        raise SystemExit(f"Checkpoint has unknown IDs: {sorted(unknown)}")
    todo = [r for r in runs if r["id"] not in done]
    print(f"Total answers: {len(runs)} | already checkpointed: {len(done)} | remaining: {len(todo)}"
          + (f" | ignored unreadable checkpoint lines: {skipped}" if skipped else ""), flush=True)

    if todo:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
        model.eval()
        eos_raw = model.generation_config.eos_token_id
        eos_ids = eos_raw if isinstance(eos_raw, list) else [eos_raw]
        print(f"Loading complete. Extracting layers {TARGET_LAYERS} (eos ids {eos_ids})...", flush=True)

        all_ids = [[i] for i in range(len(tokenizer))]
        decoded_texts = tokenizer.batch_decode(all_ids, skip_special_tokens=True)
        text_to_ids = {}
        for tid, text in zip(range(len(tokenizer)), decoded_texts):
            text_to_ids.setdefault(text, []).append(tid)

        with open(CHECKPOINT_FILE, "a", encoding="utf-8") as ck:
            for n_done, r in enumerate(todo, 1):
                qid = r["id"]
                if not r["settings"]["attention_mask"]:
                    raise SystemExit(f"{qid}: attention_mask setting is not True; refusing.")
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": r["question"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                enc = tokenizer(prompt, return_tensors="pt")
                rec = verify_and_extract(
                    model, enc["input_ids"], enc["input_ids"].shape[1], r, text_to_ids, eos_ids
                )
                ck.write(json.dumps(rec) + "\n")
                ck.flush()
                done[qid] = rec
                print(f"[{len(done)}/{len(runs)}] {qid} OK | tokens={rec['n_tokens']} "
                      f"argmax={rec['argmax_matches']}/{rec['n_tokens']} "
                      f"max_prob_err={rec['max_prob_err']:.2e} min_hidden_cos={rec['min_old_hidden_cos']:.7f} "
                      f"passes={rec['passes_used']}", flush=True)

    recs = [done[qid] for qid in expected_ids]
    max_prob_err = max(x["max_prob_err"] for x in recs)
    min_old_cos = min(x["min_old_hidden_cos"] for x in recs)
    max_old_diff = max(x["max_old_hidden_abs_diff"] for x in recs)
    total_tokens = sum(x["n_tokens"] for x in recs)
    total_argmax = sum(x["argmax_matches"] for x in recs)

    result = {
        "meta": {
            "model": MODEL_ID,
            "layers": TARGET_LAYERS,
            "hf_hidden_states_indices": TARGET_LAYERS,
            "position": "final generated token (-1)",
            "verification": {
                "method": "one full-sequence forward pass per answer (same shapes/mask as run_model.py), checked against all saved token probs and all 3 saved hidden vectors",
                "n_answers_verified": len(recs),
                "n_tokens_checked": total_tokens,
                "n_argmax_matches": total_argmax,
                "max_token_prob_abs_error": max_prob_err,
                "min_old_hidden_cosine": min_old_cos,
                "max_old_hidden_abs_diff": max_old_diff,
            },
        },
        "vectors": {qid: done[qid]["vectors"] for qid in expected_ids},
    }
    tmp = OUT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(tmp, OUT_FILE)
    print(f"Wrote {OUT_FILE} for {len(recs)} answers at layers {TARGET_LAYERS}", flush=True)
    print(f"All-90 verification: {total_argmax}/{total_tokens} argmax matches, "
          f"max token prob err={max_prob_err:.3e}, min old-hidden cosine={min_old_cos:.8f}, "
          f"max old-hidden abs diff={max_old_diff:.3e}", flush=True)


if __name__ == "__main__":
    main()
