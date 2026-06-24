#!/usr/bin/env python3
"""
Pre-label candidate comments with an LLM, so you only have to REVIEW, not label cold.

Usage:
    export GROQ_API_KEY=...        # your existing Groq key
    pip install groq
    python3 scripts/prelabel.py --in data/raw_candidates.csv --out data/prelabeled.csv

IMPORTANT — read before running:
  1. Do NOT use your BASELINE model here. The eval baseline is
     `llama-3.3-70b-versatile`. Pre-labeling with the same model makes the
     baseline grade its own answers -> inflated baseline, pointless fine-tuning.
     This script defaults to a DIFFERENT model on purpose.
  2. Pre-labels are a DRAFT. You must review every row. At minimum, hand-verify
     the rows that become your test set, or your evaluation isn't real.
  3. Disclose this pre-labeling in your README AI-usage section (spec requires it).
     Rows are tagged `prelabeled` in the notes column so you can track them.
"""

import argparse
import csv
import os
import sys

# A model DIFFERENT from the llama-3.3-70b-versatile baseline. Override with --model.
DEFAULT_MODEL = "openai/gpt-oss-120b"

PROMPT = """You classify r/nba comments into exactly one label.

analysis  = a structured argument backed by SPECIFIC, verifiable evidence (stats, film, history). The reasoning stands even if you remove the opinion.
hot_take  = a bold, confident opinion stated as fact with little/no real evidence. Asserts rather than argues. A single decorative/cherry-picked stat does NOT make it analysis.
reaction  = an immediate emotional response to a moment, with essentially no argument.

Rules:
- evidence+argument beats opinion beats pure emotion.
- If a take just MENTIONS a number to sound credible, it's hot_take, not analysis.
- If emotion is tied to one just-happened moment -> reaction; if it generalizes into a standing claim -> hot_take.

Reply with ONLY the label: analysis, hot_take, or reaction.

Comment: {text}"""

LABELS = {"analysis", "hot_take", "reaction"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/raw_candidates.csv")
    ap.add_argument("--out", default="data/prelabeled.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    if "llama-3.3-70b" in args.model:
        sys.exit("Refusing: that's your baseline model. Pick a different one (see --help).")

    try:
        from groq import Groq
    except ImportError:
        sys.exit("pip install groq")

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("Set GROQ_API_KEY in your environment.")
    client = Groq(api_key=key)

    with open(args.inp, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out_rows = []
    for i, r in enumerate(rows, 1):
        text = r["text"]
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": PROMPT.format(text=text)}],
                temperature=0,
                max_tokens=5,
            )
            raw = resp.choices[0].message.content.strip().lower()
            label = next((l for l in LABELS if l in raw), "")
        except Exception as e:
            print(f"  [{i}] error: {e}")
            label = ""
        out_rows.append({"text": text, "label": label, "notes": "prelabeled"})
        print(f"  [{i}/{len(rows)}] {label or '??'} <- {text[:60]}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "notes"])
        w.writeheader()
        w.writerows(out_rows)

    counts = {}
    for r in out_rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"\nWrote {len(out_rows)} rows to {args.out}")
    print("Label counts (DRAFT):", counts)
    print("\n>> NOW REVIEW. Open the CSV, read each row, fix wrong labels.")
    print(">> Hand-verify your test rows. Update notes: prelabeled:kept / prelabeled:fixed.")


if __name__ == "__main__":
    main()
