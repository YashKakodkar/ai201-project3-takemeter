#!/usr/bin/env python3
"""
Collect candidate r/nba comments via the public PullPush archive API (no auth).

Reddit's own .json endpoints now return 403 to non-OAuth clients, so this uses
PullPush (https://pullpush.io), a public Reddit archive, which serves the same
public comments without a login.

Usage:
    python3 scripts/collect_reddit.py                 # ~300 candidates
    python3 scripts/collect_reddit.py --target 400 --out data/raw_candidates.csv

Output: CSV with columns `text,label,notes` and an EMPTY label column, ready to
label (or pre-label with scripts/prelabel.py, then REVIEW every row).
"""

import argparse
import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request

API = "https://api.pullpush.io/reddit/search/comment/"
SUBREDDIT = "nba"
MIN_CHARS = 30   # long enough to label
MAX_CHARS = 700  # not a wall of text


def fetch(before=None, size=100):
    params = {"subreddit": SUBREDDIT, "size": size, "sort": "desc"}
    if before:
        params["before"] = before
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "takemeter-collector/0.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)["data"]


def clean(text):
    text = html.unescape(text)  # &amp; -> &, &gt; -> >, etc.
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300, help="candidates to collect")
    ap.add_argument("--out", default="data/raw_candidates.csv")
    args = ap.parse_args()

    print(f"Collecting ~{args.target} r/{SUBREDDIT} comments from PullPush...")
    seen, rows = set(), []
    before = None
    empty_pages = 0

    while len(rows) < args.target and empty_pages < 3:
        try:
            batch = fetch(before=before)
        except Exception as e:
            print(f"  fetch error: {e}; retrying in 3s")
            time.sleep(3)
            continue
        if not batch:
            empty_pages += 1
            continue
        added = 0
        for c in batch:
            body = c.get("body", "")
            if body in ("[deleted]", "[removed]", ""):
                continue
            t = clean(body)
            if not (MIN_CHARS <= len(t) <= MAX_CHARS):
                continue
            key = t.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            rows.append(t)
            added += 1
        # paginate backwards using the oldest item's timestamp
        before = batch[-1].get("created_utc")
        empty_pages = 0 if added else empty_pages + 1
        print(f"  +{added}  (total {len(rows)})")
        time.sleep(1.0)

    rows = rows[: args.target]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "notes"])
        for t in rows:
            w.writerow([t, "", ""])

    print(f"\nDone. Wrote {len(rows)} candidates to {args.out}")
    print("Next: label the `label` column (analysis / hot_take / reaction),")
    print("or run scripts/prelabel.py to pre-label, then REVIEW every row.")


if __name__ == "__main__":
    main()
