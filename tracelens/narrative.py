"""M7: narrative findings written by Qwen3-1.7B + LoRA (notebooks/M7_nlp_report.ipynb).
Only facts a module produced go in. Every generated sentence is checked against its facts and replaced by a template
sentence if it adds anything, so the report never depends on the model: if it cannot load, templates are used."""
import re, time, unicodedata
from functools import lru_cache
from pathlib import Path

BASE = "Qwen/Qwen3-1.7B"
ADAPTER = Path(__file__).resolve().parent.parent / "models" / "m7_adapter"
# The same model with the adapter merged in, as an 8-bit GGUF served by Ollama (about 5x faster on a laptop CPU).
# Made once from the adapter and registered with:  ollama create tracelens-m7 -f tools/m7.Modelfile  (see README).
# If Ollama is not running or the model is not registered, the PyTorch path is used.
OLLAMA_URL, OLLAMA_MODEL = "http://localhost:11434", "tracelens-m7"
INSTR = "Write short factual sentences that state only these facts."   # same prompt as in training
GROUP, MAX_NEW, BATCH = 3, 64, 4
OPEN = "The sentences below were generated automatically from model detections; they are not evidence."
CLOSE = "They describe detections only and require review by a qualified examiner."
# words a sentence may only use if they appear in its facts (they would add a finding or a verdict)
RISKY = {"blood", "bloody", "bleeding", "victim", "victims", "suspect", "murder", "murdered", "killed", "kill", "dead",
         "death", "body", "corpse", "gun", "pistol", "knife", "weapon", "weapons", "shot", "shooting", "stabbed",
         "attack", "attacked", "assault", "robbery", "arson", "crime", "criminal", "guilty", "prove", "proves",
         "proved", "proof", "confirm", "confirms", "confirmed", "certain", "certainly", "definitely", "injury",
         "injured", "wound", "wounds", "tampered", "forged", "fake", "authentic"}


# ---------- facts ----------
def triples(ex):
    """One exhibit's module results -> list of 'subject | predicate | object' facts."""
    i, m, t = ex["id"], {k: v for k, v in ex["modules"].items() if "error" not in v}, []
    if "stains" in m:
        t.append(f"{i} | stain regions | {m['stains']['count']}")
        if m["stains"]["count"]:
            t.append(f"{i} | stain coverage | {m['stains']['coverage_pct']} percent of the frame")
    if "persons" in m:
        t.append(f"{i} | face count | {m['persons']['count']}")
    if "pose" in m and m["pose"].get("count"):
        t.append(f"{i} | person count | {m['pose']['count']}")
    if "pose" in m and m["pose"]["label"] in ("standing", "seated", "lying"):
        t.append(f"{i} | posture of largest person | {m['pose']['label']}")
    if "event" in m:
        e = m["event"]
        cat = "no event category indicated" if e["label"] == "Normal" else f"consistent with {e['label'].lower()}"
        t.append(f"{i} | scene category | {cat} (confidence {e['conf']:.2f})")
    if "integrity" in m and m["integrity"].get("score") is not None:
        g = m["integrity"]
        if g.get("above_threshold") is None:
            t.append(f"{i} | tampering suspicion score | {g['score']:.2g}")
        else:
            side = "above" if g["above_threshold"] else "below"
            # worded so the model keeps "indicative" (a trailing "(indicative)" was dropped in tests)
            t.append(f"{i} | tampering check | indicative result {side} the decision threshold")
    for d in ex["detections"]:
        if d["type"] == "weapon":   # M1, when it exists
            t.append(f"{i} | contains | {d['label']} (confidence {d['conf']:.2f})")
    return t


def _clean(x):
    return x.replace("_", " ").replace('"', "").strip()


def prompt(group):
    facts = "\n".join("- " + " | ".join(_clean(p) for p in t.split(" | ")) for t in group)
    return f"{INSTR}\nFacts:\n{facts}\nSentences:\n"


def template(group):
    return " ".join(f"{' '.join(_clean(p) for p in t.split(' | '))}." for t in group)


# ---------- faithfulness check (rule-based, from the notebook, plus the RISKY list) ----------
TOK = r"[^\W_]+(?:\.[^\W_]+)*"


def _norm(w):
    w = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode().lower()
    if re.fullmatch(r"\d+(\.\d+)?", w):
        w = str(float(w))
        w = w[:-2] if w.endswith(".0") else w
    return w


HEDGES = ("consistent with", "no event category", "indicative")   # wording that must survive into the sentence


def faithful(group, text):
    """Rejects a number, a capitalised word or a RISKY word that is not in the facts, and a sentence that drops
    a hedge the facts use ('consistent with robbery' must not become 'is a robbery scene'). Returns (ok, extras)."""
    vocab = {_norm(w) for w in re.findall(TOK, " ".join(t.replace("_", " ") for t in group))}
    extras = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        for j, w in enumerate(re.findall(TOK, s)):
            n = _norm(w)
            if n and n not in vocab and (any(c.isdigit() for c in n) or (w[0].isupper() and j > 0) or n in RISKY):
                extras.append(n)
    facts, low = " ".join(group).lower(), " ".join(text.lower().split())
    extras += [f"missing hedge: {h}" for h in HEDGES if h in facts and h not in low]
    return (bool(text.strip()) and not extras), extras


# ---------- model ----------
def _ollama(path, body=None, timeout=5):
    import json, urllib.request
    req = urllib.request.Request(OLLAMA_URL + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


@lru_cache(None)
def _ollama_ready():
    try:
        return any(m["name"].split(":")[0] == OLLAMA_MODEL for m in _ollama("/api/tags")["models"])
    except Exception:
        return False


def _generate_ollama(groups):
    out = []
    for g in groups:   # raw prompt, greedy, no repetition penalty: the same decoding as the notebook evaluation
        r = _ollama("/api/generate", {"model": OLLAMA_MODEL, "prompt": prompt(g), "raw": True, "stream": False,
                                      "keep_alive": "30m", "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1,
                                                                       "num_predict": MAX_NEW, "stop": ["\n"], "num_ctx": 512}},
                    timeout=300)
        out.append(r["response"].strip())
    return out


def engine():
    return "Ollama, 8-bit GGUF" if _ollama_ready() else "PyTorch, bfloat16"


@lru_cache(None)
def _model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)   # about 3.4 GB of memory
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload().eval()
    return tok, model


def generate(groups):
    if _ollama_ready():
        try:
            return _generate_ollama(groups)
        except Exception:   # Ollama stopped mid-run: fall back to the slower PyTorch path, never to nothing
            _ollama_ready.cache_clear()
    import torch
    tok, model = _model()
    out = []
    for i in range(0, len(groups), BATCH):
        enc = tok([prompt(g) for g in groups[i:i + BATCH]], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(r, skip_special_tokens=True).strip().split("\n")[0].strip()
                for r in g[:, enc["input_ids"].shape[1]:]]
    return out


def available():
    return (ADAPTER / "adapter_config.json").exists()


def add_narratives(case, use_model=True):
    """Writes ex['narrative'] (sentences) and ex['modules']['narrative'] (what was generated and checked)."""
    jobs = [(ex, ts[k:k + GROUP]) for ex in case["exhibits"] for ts in [triples(ex)] for k in range(0, len(ts), GROUP)]
    texts, note, t0 = [""] * len(jobs), "template only (model not requested)", time.perf_counter()
    if use_model and jobs:
        try:
            texts = generate([g for _, g in jobs])
            note = f"{BASE} + LoRA (M7; {engine()})"
        except Exception as e:   # missing adapter, no memory, no internet for the base model ...
            note = f"template only (M7 could not run: {type(e).__name__}: {e})"[:300]
    for ex in case["exhibits"]:
        ex["narrative"], ex["modules"]["narrative"] = [], {"model": note, "groups": []}
    for (ex, group), text in zip(jobs, texts):
        ok, extras = faithful(group, text) if text else (False, [])
        ex["narrative"].append(text if ok else template(group))
        ex["modules"]["narrative"]["groups"].append(
            {"facts": group, "generated": text, "faithful": ok, "extras": extras, "used": "model" if ok else "template"})
    case["narrative_seconds"] = round(time.perf_counter() - t0, 1)
    return case
