#!/usr/bin/env python3
"""Local AI-text detection with Open Pangram (EditLens).

Two models, both CC BY-NC-SA 4.0 (non-commercial use only, and not for
enforcing AI-usage policies):

  --model roberta  pangram/editlens_roberta-large, full model, 1.4 GB,
                   512-token window (default; set EDITLENS_MODEL to change)
  --model llama    pangram/editlens_Llama-3.2-3B, LoRA adapter on
                   meta-llama/Llama-3.2-3B (gated), 1024-token window

Inference mirrors pangramlabs/EditLens scripts/inference.py, except the Llama
base loads in bf16 on MPS/CUDA (fp32 on CPU) instead of 4-bit bitsandbytes,
so its scores can differ slightly from the reference setup.

The models score whole texts, not sentences. Long input is split into chunks
on paragraph boundaries; each chunk gets a score in [0, 1] (0 = human,
1 = AI) and the document score is the token-weighted mean.

    editlens --file draft.txt
    editlens --model llama --file draft.txt
    editlens --file README.md --markdown      # score prose only
    editlens --file draft.md --markdown --paragraphs
    editlens --json --text "some text"
"""
import argparse
import json
import os
import re
import sys

MODELS = {
    "roberta": {"repo": "pangram/editlens_roberta-large", "max_tokens": 510},
    # Base weights: EDITLENS_BASE can point at another repo with byte-identical
    # weights (e.g. unsloth/Llama-3.2-3B, same SHA-256 for both shards).
    "llama": {"repo": "pangram/editlens_Llama-3.2-3B", "max_tokens": 1024,
              "base": os.environ.get("EDITLENS_BASE", "meta-llama/Llama-3.2-3B")},
}
DEFAULT_MODEL = os.environ.get("EDITLENS_MODEL", "roberta")
BOILERPLATE_STARTS = ("Sure", "Here", "Abstract", "Title", "I'm happy to help", "Certainly")


# ---------------------------------------------------------------------------
# Preprocessing: same normalisation EditLens applied to its training data.
# ---------------------------------------------------------------------------

def clean_text(text):
    import emoji

    text = emoji.demojize(text)
    if "</think>" in text:
        text = text.split("</think>")[1].strip()
    paras = [p for p in text.split("\n") if p.strip()]
    if len(paras) > 1:
        first = emoji.replace_emoji(re.sub(r"^[^a-zA-Z0-9]*", "", paras[0]), "")
        if first.startswith(BOILERPLATE_STARTS):
            text = "\n".join(paras[1:])
    return re.sub(r"\s+", " ", text.lower()).strip()


def split_cells(row: str) -> list[str]:
    """Table cells of a Markdown row: splits on | but not on \\| or inside `code`."""
    cells, cur, code, i = [], [], False, 0
    row = row.strip().strip("|") if not row.strip().endswith("\\|") else row.strip().lstrip("|")
    while i < len(row):
        ch = row[i]
        if ch == "\\" and i + 1 < len(row) and row[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "`":
            code = not code
        if ch == "|" and not code:
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return [c.strip() for c in cells if c.strip()]


def markdown_prose(src):
    """Reader-facing prose from Markdown: drops code, HTML and link targets."""
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    src = re.sub(r"^```.*?^```[^\n]*$", "", src, flags=re.S | re.M)
    blocks, para = [], []
    for line in src.splitlines():
        s = line.strip()
        if not s or s == "---" or re.fullmatch(r"\|?\s*:?-{3,}.*", s):
            if para:
                blocks.append(" ".join(para))
                para = []
            continue
        if s.startswith("|"):
            blocks.extend(split_cells(s))
            continue
        if re.match(r"(#+|[-*]|\d+\.)\s", s) and para:
            blocks.append(" ".join(para))
            para = []
        para.append(re.sub(r"^(#+|[-*]|\d+\.)\s+", "", s))
        if s.startswith("#"):
            blocks.append(" ".join(para))
            para = []
    if para:
        blocks.append(" ".join(para))

    out = []
    for b in blocks:
        b = re.sub(r"`!?<([^>`]*)>`", r"\1", b)  # `!<claude>` -> claude
        b = re.sub(r"`([^`]*)`", lambda m: m.group(1).replace("<", "").replace(">", ""), b)
        b = re.sub(r"<[^>]+>", " ", b)
        b = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", b)
        b = re.sub(r"\*\*|(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w)", "", b)
        b = re.sub(r"\s+", " ", b).strip()
        if re.search(r"[A-Za-z]{3}", b):
            out.append(b)
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def pick_device(pref):
    import torch

    if pref != "auto":
        return pref
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def n_buckets_from_adapter(adapter):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(adapter, "adapter_model.safetensors")
    with safe_open(path, framework="pt") as f:
        for key in f.keys():
            if "score" in key and "linear.weight" in key:
                return f.get_slice(key).get_shape()[0]
    raise RuntimeError(f"no score head found in {adapter} adapter")


class Detector:
    def __init__(self, model="roberta", device="auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        spec = MODELS[model]
        self.torch = torch
        self.repo = spec["repo"]
        self.max_tokens = spec["max_tokens"]
        self.device = pick_device(device)

        if "base" not in spec:  # full classification model
            self.tok = AutoTokenizer.from_pretrained(self.repo)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.repo).to(self.device).eval()
            self.n_buckets = self.model.config.num_labels
            self._check_tokenizer()
            return

        from peft import PeftModel

        base_model = spec["base"]
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.n_buckets = n_buckets_from_adapter(self.repo)

        self.tok = AutoTokenizer.from_pretrained(base_model)
        # Reference inference uses pad = eos, left padding (mirrors may set
        # their own pad token, which would change last-token pooling).
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        base = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=self.n_buckets, dtype=dtype)
        base.config.pad_token_id = self.tok.pad_token_id
        hidden = base.config.hidden_size

        class NormedLinear(torch.nn.Module):  # LayerNorm -> Linear score head
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.LayerNorm(hidden, dtype=dtype)
                self.linear = torch.nn.Linear(hidden, self.n, bias=False, dtype=dtype)

            n = self.n_buckets

            def forward(self, x):
                return self.linear(self.norm(x))

        base.score = NormedLinear()
        self.model = PeftModel.from_pretrained(base, self.repo).to(self.device).eval()

        self._check_tokenizer()

    def _check_tokenizer(self):
        # A half-cached tokenizer can load without error and still encode
        # every text to just the special tokens, which gives one fixed score.
        if len(self.tok("hello world, this is a test")["input_ids"]) < 6:
            raise RuntimeError(
                f"tokenizer for {self.repo} looks broken (missing cached files?); "
                f"rerun once with HF_HUB_OFFLINE=0")

    def n_tokens(self, text):
        return len(self.tok(clean_text(text), add_special_tokens=True)["input_ids"])

    def score(self, text):
        torch = self.torch
        enc = self.tok(clean_text(text), truncation=True, max_length=self.max_tokens,
                       return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1)[0].cpu()
        buckets = torch.arange(self.n_buckets, dtype=probs.dtype)
        return {
            "score": round(float(probs @ buckets) / (self.n_buckets - 1), 4),
            "bucket": int(probs.argmax()),
            "tokens": int(enc["input_ids"].shape[1]),
        }


def chunk(det, paragraphs):
    """Greedily pack paragraphs into chunks that fit the model's window."""
    budget = det.max_tokens - 24
    chunks, cur, cur_tokens = [], [], 0
    for p in paragraphs:
        n = det.n_tokens(p)
        if cur and cur_tokens + n > budget:
            chunks.append("\n\n".join(cur))
            cur, cur_tokens = [], 0
        cur.append(p)
        cur_tokens += n
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def verdict(score):
    if score >= 0.8:
        return "LIKELY AI"
    if score >= 0.5:
        return "MIXED / AI-ASSISTED"
    if score >= 0.2:
        return "LIGHTLY AI-ASSISTED"
    return "LIKELY HUMAN"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", "-f")
    src.add_argument("--text", "-t")
    ap.add_argument("--markdown", "-m", action="store_true",
                    help="score only the prose of a Markdown file")
    ap.add_argument("--paragraphs", "-p", action="store_true",
                    help="also score each paragraph on its own (noisy below ~40 words)")
    ap.add_argument("--min-words", type=int, default=15,
                    help="skip paragraphs shorter than this in --paragraphs mode")
    ap.add_argument("--json", "-j", action="store_true")
    ap.add_argument("--model", "-M", default=DEFAULT_MODEL, choices=sorted(MODELS),
                    help="roberta (default) or llama")
    ap.add_argument("--device", "-d", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = ap.parse_args(argv)

    text = open(args.file, encoding="utf-8").read() if args.file else args.text
    if args.markdown:
        paragraphs = markdown_prose(text)
    else:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    print(f"Loading {MODELS[args.model]['repo']} on {pick_device(args.device)}...",
          file=sys.stderr)
    det = Detector(args.model, args.device)

    chunks = [dict(text=c, **det.score(c)) for c in chunk(det, paragraphs)]
    total = sum(c["tokens"] for c in chunks) or 1
    doc_score = round(sum(c["score"] * c["tokens"] for c in chunks) / total, 4)

    paras = []
    if args.paragraphs:
        for p in paragraphs:
            if len(p.split()) >= args.min_words:
                paras.append(dict(text=p, **det.score(p)))

    result = {"model": det.repo, "score": doc_score, "verdict": verdict(doc_score),
              "n_buckets": det.n_buckets, "chunks": chunks, "paragraphs": paras}
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(f"\n  EditLens score: {doc_score:.3f} - {verdict(doc_score)}   [{det.repo}]")
    print(f"  0 = human, 1 = AI; {len(chunks)} chunk(s), {total} tokens\n")
    for i, c in enumerate(chunks, 1):
        print(f"  chunk {i}: {c['score']:.3f}  ({c['tokens']} tok)  {c['text'][:70]!r}...")
    if paras:
        print()
        for p in sorted(paras, key=lambda r: -r["score"]):
            mark = ">>" if p["score"] >= 0.5 else "  "
            s = p["text"] if len(p["text"]) <= 100 else p["text"][:97] + "..."
            print(f"  {mark} {p['score']:.2f}  {s}")
    print()


if __name__ == "__main__":
    main()
