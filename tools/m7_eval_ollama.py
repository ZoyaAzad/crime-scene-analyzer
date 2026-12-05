"""Re-runs the M7 WebNLG evaluation (notebooks/M7_nlp_report.ipynb, last evaluation cell) on the 8-bit GGUF model
served by Ollama, to check that converting the fine-tuned model did not lower its quality.
Same data (GEM/web_nlg en validation), same 300-set sample (seed 42), same prompt, greedy decoding, same metrics.
The template baseline is recomputed too: if it matches the notebook, the sample is identical.

Run from the project root (Ollama running, model registered):  python -m tools.m7_eval_ollama
Needs: pip install -r requirements-dev.txt"""
import json, random, re, time, unicodedata
from pathlib import Path
import pandas as pd
from huggingface_hub import list_repo_files, hf_hub_download
from tracelens.narrative import _generate_ollama   # prompt and decoding used by the app

SEED, EVAL_N, REV = 42, 300, "refs/convert/parquet"


def read_split(repo, cfg, split_names):   # copied from the notebook so the row order is the same
    files = [f for f in list_repo_files(repo, repo_type="dataset", revision=REV) if f.endswith(".parquet")]
    sel = [f for f in files if f.split("/")[0] == cfg and any(s in f.split("/")[1:-1] + [f.split("/")[-1]] or any(s in part for part in f.split("/")) for s in split_names)]
    sel = [f for f in sel if not any(x in f for x in ["challenge", "test"])] if "test" not in split_names else sel
    return pd.concat([pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=REV)) for f in sorted(sel)], ignore_index=True)


def load_dev():
    df = read_split("GEM/web_nlg", "en", ["validation"])
    return [{"triples": [str(t) for t in r["input"]],
             "refs": [str(x) for x in (list(r["references"]) if len(r["references"]) else [r["target"]]) if str(x).strip()]}
            for _, r in df.iterrows()]


def clean(x):
    return x.replace("_", " ").replace('"', "").strip()


def template_text(triples):
    out = []
    for t in triples:
        p = [clean(x) for x in t.split(" | ")]
        out.append(f"{p[0]} {p[1]} {p[2]}." if len(p) == 3 else " ".join(p) + ".")
    return " ".join(out)


TOK = r"[^\W_]+(?:\.[^\W_]+)*"


def norm_tok(w):
    w = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode().lower()
    if re.fullmatch(r"\d+(\.\d+)?", w):
        w = str(float(w))
        w = w[:-2] if w.endswith(".0") else w
    return w


def faithful(triples, text):   # the notebook's rule (numbers and capitalised words), for a like-for-like number
    v = {norm_tok(w) for w in re.findall(TOK, " ".join(t.replace("_", " ") for t in triples))}
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        for j, w in enumerate(re.findall(TOK, s)):
            n = norm_tok(w)
            if n and n not in v and (any(c.isdigit() for c in n) or (w[0].isupper() and j > 0)):
                return False
    return True


if __name__ == "__main__":
    import evaluate, sacrebleu
    dev = random.Random(SEED).sample(load_dev(), EVAL_N)
    t0 = time.time()
    hyp = {"template": [template_text(r["triples"]) for r in dev],
           "fine-tuned Qwen3, 8-bit GGUF (Ollama)": _generate_ollama([r["triples"] for r in dev])}
    secs = time.time() - t0
    refs = [r["refs"] for r in dev]
    k = max(len(x) for x in refs)
    refs_pad = [(x * k)[:k] for x in refs]
    rouge, res = evaluate.load("rouge"), {}
    for name, h in hyp.items():
        rg = rouge.compute(predictions=h, references=refs)
        bl = sacrebleu.corpus_bleu(h, [[x[j] for x in refs_pad] for j in range(k)])
        res[name] = {"rouge1": round(float(rg["rouge1"]), 4), "rouge2": round(float(rg["rouge2"]), 4),
                     "rougeL": round(float(rg["rougeL"]), 4), "bleu": round(bl.score, 2)}
    name = "fine-tuned Qwen3, 8-bit GGUF (Ollama)"
    res[name]["faithful_rate_rule_based"] = round(sum(faithful(r["triples"], t) for r, t in zip(dev, hyp[name])) / EVAL_N, 4)
    nb = json.loads(Path("metrics/m7_metrics.json").read_text())["results"]
    out = {"module": "M7", "what": "fine-tuned model after merging the LoRA and converting to 8-bit GGUF (q8_0)",
           "eval_data": "WebNLG dev (GEM/web_nlg en validation), random sample of 300 sets (seed 42), as in the notebook",
           "sample_check": {"template_here": res["template"], "template_notebook": nb["template"]},
           "results": {name: res[name], "fine-tuned Qwen3 (notebook, PyTorch fp16 on T4)": nb["fine-tuned Qwen3"]},
           "laptop_seconds_per_set": round(secs / EVAL_N, 2),
           "examples": [{"facts": r["triples"], "generated": t} for r, t in zip(dev[:5], hyp[name][:5])]}
    Path("metrics/m7_gguf_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("sample_check", "results", "laptop_seconds_per_set")}, indent=2))
