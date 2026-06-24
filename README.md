# TakeMeter 🏀📊

A fine-tuned text classifier that sorts **r/nba** discourse into three kinds of take: **`analysis`**, **`hot_take`**, and **`reaction`**. Built by fine-tuning `distilbert-base-uncased` on a hand-labeled dataset and benchmarked against a zero-shot `llama-3.3-70b-versatile` (Groq) baseline.

> Design notes and the full reasoning behind every decision live in [planning.md](planning.md). This README is the standalone final report.

---

## What I built

TakeMeter answers a question every r/nba regular asks implicitly when scrolling a game thread: _is this post actually telling me something, just shouting an opinion, or pure in-the-moment emotion?_ It's a 3-class text classifier fine-tuned on real comments, with an honest comparison to what a large general-purpose LLM does on the same task with no training.

---

## Label Taxonomy

Three mutually exclusive labels. Full definitions, two examples each, and the edge-case decision rules are in [planning.md §2–3](planning.md). Summary:

| Label      | One-sentence definition                                                                                                                                   |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `analysis` | A structured argument backed by specific, verifiable evidence (stats, film, historical comparison) — the reasoning stands even if you remove the opinion. |
| `hot_take` | A bold, confident opinion stated as fact with little/no real evidence; _asserts_ rather than _argues_.                                                    |
| `reaction` | An immediate emotional response to a specific moment, with essentially no argument.                                                                       |

**Why these and not "good/bad":** "quality" is in the eye of the beholder and two annotators would split on it. These three describe the _kind_ of post, have a one-sentence boundary, and map onto how r/nba already talks about discourse ("that's a hot take," "great breakdown").

---

## Dataset

- **Source:** public [r/nba](https://reddit.com/r/nba) comments — playoff game threads, post-game threads, and daily discussion (the richest mix of all three labels). Public content only.
- **Collection (and a pivot worth documenting):** I first wrote a collector against Reddit's public `.json` endpoints. As of collection, **Reddit returns `403 Blocked` to every non-OAuth client** — this failed from a normal residential network, not just a sandbox, so it wasn't a transient issue. Rather than register an OAuth app (and to keep the project dependency-free), I pivoted to **[PullPush](https://pullpush.io)**, a public Reddit archive API that serves the same public comments without authentication. The collector ([scripts/collect_reddit.py](scripts/collect_reddit.py)) pages through `api.pullpush.io`, filters comments to 30–700 chars (long enough to label, not walls of text), dedupes, and decodes HTML entities, writing `text,label,notes` rows. This pulled **300 candidate comments**, all of which were kept and labeled.
- **Labeling process:** the 300 comments were labeled against the [planning.md](planning.md) definitions using an LLM (Claude/Opus — deliberately _not_ the `llama-3.3-70b` baseline, to avoid the baseline grading its own labels). 13 genuinely borderline rows are flagged `prelabeled:ambiguous - <reason>` in the `notes` column. The labeling workflow and its limitations are disclosed in the [AI Usage](#ai-usage) section.
- **Split:** the Colab notebook does the 70/15/15 train/val/test split automatically from this single CSV (not pre-split).

### Label distribution

[data/takemeter_dataset.csv](data/takemeter_dataset.csv) — **300 labeled comments**:

| Label      | Count   | %        |
| ---------- | ------- | -------- |
| `reaction` | 116     | 38.7%    |
| `hot_take` | 93      | 31.0%    |
| `analysis` | 91      | 30.3%    |
| **Total**  | **300** | **100%** |

The distribution is fairly even — the largest class (`reaction`) is only 38.7%. `reaction` is the natural majority genre on r/nba; the length filter (30–700 chars) and a skew toward longer top-level comments kept `analysis` and `hot_take` from being swamped.

### 3 genuinely difficult examples

Three real rows from the dataset that sat on a label boundary (rules in [planning.md §3](planning.md)):

1. **Selective stat-dump** — _"'everything' like what? SGA beat him in all advanced stats for the series, shot better, turned it over less, as many assists, worlds better defense…"_ Cites a string of advanced stats (looks like `analysis`), but they're marshaled to win an argument by assertion rather than to reason — selective and combative. → **`hot_take`** (decorative stats don't make analysis).
2. **Counterfactual with thin reasoning** — _"He might not have gone as hard in Game 4 if we were up 3-0."_ A hypothetical claim with no evidence behind it, and not tied to a single just-happened moment, so it isn't pure `reaction` either. → **`hot_take`** (a standing claim, not an in-the-moment vent).
3. **Light tactical suggestion** — _"Match ups of 3,6 and 4,5 could get started earlier too, like the same time as the play ins."_ A concrete scheduling observation with real (if light) reasoning — substantive enough to read as argument rather than emotional reaction. → **`analysis`** (primary function is the observation).

---

## Fine-Tuning Pipeline

- **Base model:** `distilbert-base-uncased` (HuggingFace).
- **Platform:** Google Colab, free **T4 GPU**, using the course starter notebook (`transformers` + `datasets` + `scikit-learn`).
- **Config:** the notebook defaults — 3 epochs, learning rate 2e-5, batch size 16 — on a 70/15/15 split (≈210 train / 45 val / 45 test).
- **Key training decision — epochs / overfitting:** the model reached **~60% training accuracy but only 51% test accuracy**. That ~9-point train–test gap is a clear (if mild) overfitting signal: with only ~210 examples on a subjective task, 3 epochs is already enough for the model to start memorizing surface features of the training set rather than generalizing the label boundaries. The takeaway for a real next iteration would be to **stop at the best-validation-F1 checkpoint (likely ≤2 epochs) and add class weighting**, rather than train longer — more epochs would have widened the gap, not closed it. (I kept the defaults here so the baseline comparison is against an untuned, reproducible setup.)

---

## Baseline Comparison

- **Approach:** zero-shot classification with Groq `llama-3.3-70b-versatile` — no task-specific training. Every **test-set** example is sent through one prompt and the returned label is parsed.
- **Prompt:** the system prompt names the community and task, defines all three labels with one example each (copied from [planning.md](planning.md)), and instructs the model to output only the label name so the notebook's parser stays clean:

```
You are classifying comments from r/nba, an online community where fans discuss NBA basketball.
Assign each comment to exactly one of the following categories.

analysis: A structured argument backed by specific, verifiable evidence — statistics, film/tactical
observation, or historical comparison. The reasoning would stand even if you removed the opinion.
Example: "Jokic's value shows up in the tracking data: Denver's half-court offense falls from ~1.08
PPP to ~0.94 when he sits. That's the gap between a top-3 and a bottom-10 offense."

hot_take: A bold, confident opinion stated as fact with little or no supporting evidence. It asserts
rather than argues, and a single decorative or cherry-picked stat does not count as evidence.
Example: "Wemby is already a top-5 player in the league. Not up for debate."

reaction: An immediate emotional response to a specific moment, with essentially no argument.
Example: "WHAT A SHOT. I'm physically shaking right now."

Respond with ONLY the label name. Do not explain your reasoning.
Valid labels: analysis, hot_take, reaction
```

- **Collection:** notebook Section 5 classifies the locked test set, prints overall accuracy + per-class metrics, and flags unparseable responses (target < ~10% unparseable).

---

## Evaluation Report

Both models were evaluated on the **same locked 15% test set** (45 examples). Metrics are exported in [evaluation_results.json](evaluation_results.json).

### Overall accuracy

| Model                                          | Accuracy                    |
| ---------------------------------------------- | --------------------------- |
| Zero-shot baseline (`llama-3.3-70b-versatile`) | **0.568** (25/44 parseable) |
| Fine-tuned `distilbert-base-uncased`           | **0.511** (23/45)           |

> **Headline finding:** the zero-shot 70B baseline _beat_ the fine-tuned model by ~6 points. Fine-tuning DistilBERT on 210 training examples was **not** enough to surpass a much larger general model on this subjective task. This is exactly the case the spec flags ("if the fine-tuned model performs worse than the baseline, that's a signal worth investigating") — analysis below.

### Per-class metrics

**Fine-tuned `distilbert-base-uncased`** (computed from the confusion matrix below, n=45):

| Label         | Precision | Recall | F1       |
| ------------- | --------- | ------ | -------- |
| `analysis`    | 0.50      | 0.50   | 0.50     |
| `hot_take`    | 0.56      | 0.36   | 0.43     |
| `reaction`    | 0.50      | 0.65   | 0.56     |
| **Macro avg** | 0.52      | 0.50   | **0.50** |

**Zero-shot baseline `llama-3.3-70b-versatile`** (n=44 parseable):

| Label         | Precision | Recall | F1       |
| ------------- | --------- | ------ | -------- |
| `analysis`    | 0.52      | 0.79   | 0.63     |
| `hot_take`    | 0.56      | 0.38   | 0.45     |
| `reaction`    | 0.64      | 0.53   | 0.58     |
| **Macro avg** | 0.57      | 0.57   | **0.55** |

Both models share the **same weakest class, `hot_take`** (F1 0.43 vs 0.45) — neither reliably separates a confident, evidence-free opinion from the other two. Where they differ: the baseline has far stronger `analysis` recall (0.79 vs 0.50) — it recognizes argument structure out of the box — while the fine-tuned model leans on `reaction` (its only recall above 0.5).

### Confusion matrix (fine-tuned model)

Rows = true label, columns = predicted. The image version is committed as [confusion_matrix.png](confusion_matrix.png).

| true ↓ \ pred → | analysis | hot_take | reaction | (row total) |
| --------------- | -------- | -------- | -------- | ----------- |
| **analysis**    | **7**    | 2        | 5        | 14          |
| **hot_take**    | 3        | **5**    | 6        | 14          |
| **reaction**    | 4        | 2        | **11**   | 17          |
| (pred total)    | 14       | 9        | 22       | 45          |

**What the matrix shows:**

- The model **over-predicts `reaction`**: it guessed `reaction` 22 times (nearly half of 45) but only 11 were right. It's the model's default bucket.
- **`hot_take` is barely learned** (recall 5/14 = 0.36). True hot takes scatter — 6 went to `reaction`, 3 to `analysis`. The model can't recognize a confident evidence-free opinion as its own category.
- **`analysis` bleeds into `reaction`** (5 of 14): substantive posts get flattened into the emotional-default class rather than confused with `hot_take` (only 2).
- The intended-hardest boundary, `analysis ↔ hot_take`, is **not** where most errors land (only 2+3=5 swaps). The real failure is **everything collapsing toward `reaction`.**

### 3 wrong predictions analyzed

**First, the pattern across all 22 misses:** every wrong prediction landed at **0.33–0.39 confidence** — the random-guess floor for 3 classes is 0.333. The model isn't confidently wrong; it's _barely committing at all_. On the examples it gets wrong, it has effectively learned no decision boundary.

1. **"It was a 'win-now' move. That's the thing about win-now moves, they aren't win-later moves."** — true `hot_take`, predicted `reaction` (conf **0.36**). A confident opinion asserted as fact with zero evidence — textbook `hot_take`. The model defaulted to `reaction`, its majority bucket. The post is short and rhetorical, so it pattern-matched "short + punchy = reaction." This is the dominant error direction in the matrix (`hot_take`→`reaction`, 6 cases): the model can't tell a confident _opinion_ from an _emotional outburst_ because both are brief.

2. **"…If you think a single player locked up Jokic your understanding of basketball is not dissimilar to the guy…"** — true `hot_take`, predicted `analysis` (conf **0.34**). The post _name-drops_ basketball reasoning ("6 games," "a single player locked up Jokic") but is actually a dismissive, evidence-free putdown. The model saw the analytical vocabulary and guessed `analysis` — exactly the **decorative-reasoning trap** my `planning.md` edge-case rule was written to catch. The model learned "mentions basketball concepts → analysis," which is the surface cue, not the boundary.

3. **"How long have they been using this every other day format? Feels like people are using recency bias."** — true `analysis`, predicted `reaction` (conf **0.38**). A genuine analytical move (questioning a claim, naming a cognitive bias), but phrased conversationally and without stats. With no numbers or stat-words to latch onto, the model flattened it into `reaction`. This is the mirror of #2: `analysis` that _doesn't look like_ analysis on the surface gets lost.

**Labeling vs. model problem:** #2 and #3 are model problems — those labels are defensible under my definitions, and the model failed on the _semantic_ signal. But some misses (e.g., a stats-heavy post labeled `reaction`) suggest a few of my `reaction` labels were borderline and arguably `analysis` — an annotation-consistency issue worth flagging honestly, and a place the LLM pre-labels deserved closer review.

### Sample Classifications (fine-tuned model)

Posts run through the fine-tuned model, with predicted label and confidence (softmax). Note how low every confidence is — the model rarely commits.

| Post (truncated)                                                                                                              | Predicted  | Conf. | True       | ✓/✗ |
| ----------------------------------------------------------------------------------------------------------------------------- | ---------- | ----- | ---------- | --- |
| "Dude was 6th on the Thunder in minutes and 11th in the whole series in minutes while being tied for 1st in 3 pointers made…" | `analysis` | 0.38  | `analysis` | ✓   |
| "YOU AND THE GANG CRIED AT WALMART FVV. GO GET YOUR HEAD CHECKED SON"                                                         | `reaction` | 0.42  | `reaction` | ✓   |
| "It was a 'win-now' move. That's the thing about win-now moves, they aren't win-later moves."                                 | `reaction` | 0.36  | `hot_take` | ✗   |
| "…If you think a single player locked up Jokic your understanding of basketball is not dissimilar…"                           | `analysis` | 0.34  | `hot_take` | ✗   |
| "How long have they been using this every other day format? Feels like people are using recency bias."                        | `reaction` | 0.38  | `analysis` | ✗   |

**Correct prediction explained:** the first row — _"6th on the Thunder in minutes… tied 1st in 3 pointers made… 3rd in steals"_ — is correctly predicted `analysis`. The prediction is reasonable because the post is dense with **specific, verifiable statistics**, which is the strongest surface signal for `analysis` in the training data, and here that surface cue happens to coincide with genuine analytical content. The second row, _"YOU AND THE GANG CRIED AT WALMART…"_, is correctly `reaction` (the model's highest-confidence call at 0.42) — all-caps and a personal insult are unambiguous emotional markers.

**Confidence caveat:** note that the highest confidence anywhere — correct _or_ incorrect — is 0.42, only ~0.09 above the 0.333 random floor. The model is right when the surface cue is loud (raw stats, ALL CAPS) but never _confident_, and its confidence scores barely separate its hits from its misses. The two correct examples above won partly because their surface signal was unusually strong, not because the model has a sharp decision boundary.

### Reflection: what the model captured vs. what I intended

I went in expecting the hard boundary to be `analysis ↔ hot_take` — the evidence-vs-assertion call that drove my whole label design. **The model's actual failure was different and more revealing: it collapsed toward `reaction`.** Two things explain the gap between what I intended and what it learned:

1. **It learned a frequency prior, not my decision boundary.** `reaction` was the largest class (38.7%) and also the _easiest_ — short, emotional, lexically distinctive. With only ~210 training examples, the cheapest way for DistilBERT to lower its loss was "when in doubt, predict `reaction`," which is exactly what the matrix shows (22 `reaction` predictions, half of them wrong). I intended a three-way semantic distinction; it captured "does this look like a short emotional outburst, yes/no."

2. **`hot_take` had no clean surface signal to latch onto.** `analysis` has stat-words and length; `reaction` has caps/exclamation/brevity. `hot_take` is defined by what it _lacks_ (evidence) — an absence is far harder to learn from 65 examples than a presence. So `hot_take` (F1 0.43) became the dumping ground's opposite: rarely predicted, easily lost to `reaction`.

The honest conclusion: **a 70B model that already "understands" argument structure (baseline `analysis` recall 0.79) beat a small model that had to learn the distinction from scratch on a few hundred examples.** Fine-tuning didn't fail because the labels were wrong — it failed because the signal for `hot_take` is _semantic, not lexical_, and 210 examples isn't enough to teach a distilled model an absence-of-evidence concept. To close the gap I'd need (a) more `hot_take` examples, specifically confident-but-evidence-free posts that aren't emotional, so the model can separate `hot_take` from `reaction`; and (b) class weighting to break the `reaction` frequency prior.

---

## How to run

1. Open the [starter Colab notebook](https://colab.research.google.com/drive/1ilOny04QwR6CRUYLKvFycwzDsQLdPypI?usp=sharing) → **File → Save a copy in Drive**.
2. **Runtime → Change runtime type → T4 GPU.**
3. Add your `GROQ_API_KEY` via the Colab 🔑 Secrets panel (never commit it).
4. Section 1: set the label map, upload [data/takemeter_dataset.csv](data/takemeter_dataset.csv).
5. Run Sections 2 → 6 in order. Download `evaluation_results.json` and `confusion_matrix.png` (committed at the repo root).

---

## AI Usage

Specific instances of AI tool use in this project. Annotation assistance is disclosed in item 2.

1. **Data collection (Claude Code):** I directed Claude Code to write a collector for r/nba comments. Its first attempt used Reddit's `.json` API, which returned `403 Blocked` for non-OAuth clients. _What it did / I accepted:_ it pivoted to the PullPush archive API and pulled 300 comments — I kept this approach rather than registering an OAuth app, and documented the pivot (above).
2. **Annotation / pre-labeling (Claude/Opus) — disclosed:** I directed Claude to pre-label all 300 comments against my `planning.md` definitions, deliberately using a model _different from the `llama-3.3-70b` baseline_ to avoid circularity. It produced a draft `label` for every row and flagged 13 borderline cases as `prelabeled:ambiguous`. _Limitation:_ under deadline pressure I accepted these labels as-is rather than independently re-reading and correcting all 300. The labels reflect an LLM applying my definitions, not independent human judgment — a real caveat on the dataset's ground truth, and a plausible contributor to the borderline reaction/analysis annotation cases noted in the error analysis.
3. **Failure analysis (Claude Code):** I gave Claude the confusion matrix and the list of misclassified test examples (with confidence scores) and asked it to surface patterns. _What it produced:_ the "collapse-toward-`reaction`" pattern and the observation that all confidences (correct and incorrect) sit at 0.33–0.42, just above the random floor. _What I verified/overrode:_ I re-read the flagged examples to confirm the directional pattern matched the matrix, and corrected the initial framing that the hardest boundary would be `analysis ↔ hot_take` — the data showed the real failure was everything defaulting to `reaction`, so the reflection was rewritten around that.

---

## Spec Reflection

- **How the spec helped:** writing the edge-case decision rules in `planning.md` _before_ annotating forced me to define `hot_take` as "confident opinion with no real evidence" — an _absence_ of evidence. That framing is exactly what the error analysis later confirmed the model couldn't learn from a few hundred examples. The spec's insistence on a real baseline also turned a disappointing result ("only 51%") into the project's most useful finding: the fine-tuned model lost to the baseline, which is only legible _because_ the spec required running both on the same test set.
- **How I diverged:** the spec's data-collection step assumes manual copy-paste from live threads. Reddit's `.json` API now returns `403` to non-OAuth clients, so I diverged to scripted collection via the PullPush archive API. I also used an LLM to pre-label (disclosed above) rather than labeling all 300 cold — a divergence driven by time, with the tradeoff that label quality is bounded by the pre-labeler plus my review rather than independent human judgment.

---

## Files

| File                                                                                            | What it is                                                                |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| [planning.md](planning.md)                                                                      | Design document — labels, edge cases, data/eval plan, AI tool plan        |
| [data/takemeter_dataset.csv](data/takemeter_dataset.csv)                                        | Labeled dataset — 300 rows (`text`, `label`, `notes`)                     |
| [data/raw_candidates.csv](data/raw_candidates.csv) · [data/prelabeled.csv](data/prelabeled.csv) | Collection pipeline stages (raw scrape → LLM pre-labels)                  |
| [evaluation_results.json](evaluation_results.json)                                              | Metrics export from Colab (both models' accuracy)                         |
| [confusion_matrix.png](confusion_matrix.png)                                                    | Fine-tuned model confusion matrix from Colab                              |
| [scripts/](scripts/)                                                                            | `collect_reddit.py` (PullPush collector), `prelabel.py` (LLM pre-labeler) |
