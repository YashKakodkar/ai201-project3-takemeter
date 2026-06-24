# TakeMeter — Planning

A fine-tuned text classifier that sorts r/nba discourse by *kind of take*. This is my working design document: label definitions, edge-case rules, data plan, evaluation reasoning, and AI-tool plan. The polished, reader-facing version of the results lives in [README.md](README.md).

---

## 1. Community

**Chosen community: [r/nba](https://reddit.com/r/nba).**

r/nba is one of the most active text-heavy sports communities on the internet. On any given game night the comment sections and daily threads fill with thousands of posts, and the *quality and kind* of those posts vary enormously within a single thread: a deeply researched breakdown of a team's pick-and-roll coverage sits two comments above "REFS ARE TRASH" and a confident, evidence-free declaration that "Wemby is already top 5."

This variety is exactly what makes it a good classification task. The discourse isn't uniformly good or bad — it spans a real spectrum from in-the-moment emotion, to bold unsupported opinion, to structured argument. Regulars in the community already intuitively recognize these categories (the subreddit even mocks "hot takes" as a genre), so the distinctions are *grounded in how people there actually talk*, not invented for the assignment.

---

## 2. Labels

Three mutually exclusive labels. The boundary between each pair can be stated in one sentence (see edge cases), and a regular reading these definitions would agree on most examples.

### `analysis`
> A post that makes a **structured argument backed by specific, verifiable evidence** — statistics, historical comparison, tactical/film observation, or cited sources. If you removed the opinion, the supporting reasoning would still stand on its own.

**Examples:**
1. "Boston's defense is 1st in opponent 3PT% (33.1%) because they can switch 1–5 without giving up size — but they're only 12th in points allowed in the paint, so teams with a real roll man still hurt them."
2. "Jokić's value shows up in the tracking data, not just the box score: Denver's half-court offense falls from ~1.08 PPP to ~0.94 when he sits (Cleaning the Glass). That's the gap between a top-3 offense and a bottom-10 one."

### `hot_take`
> A **bold, confident opinion stated as fact with little or no supporting evidence**. The claim might be correct, but the post *asserts* rather than *argues*. Includes posts with a single decorative stat selected for effect rather than as part of a real argument.

**Examples:**
1. "Wemby is already a top-5 player in the league. Not up for debate."
2. "The Lakers will never win another title as long as LeBron is on the roster."

### `reaction`
> An **immediate emotional response to a specific moment or event**, with essentially no argument. The post exists to express a feeling — hype, anger, disbelief — in real time.

**Examples:**
1. "WHAT A SHOT. I'm physically shaking right now."
2. "Refs robbed us again. Unwatchable. I'm done with this league."

---

## 3. Hard Edge Cases

The boundaries are where the real design work is. My decision rules:

### Edge case A — `hot_take` vs. `analysis`: the single-stat post
> "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."

This cites a real number, so it *looks* like analysis. **Decision rule:** if the evidence is specific, verifiable, and would support the claim even with the opinion framing removed → `analysis`. If the stat is vague, cherry-picked, or decorative — just enough to sound credible but not actually reasoning toward the conclusion → `hot_take`. The example above uses one cherry-picked, accusatory stat to dress up a "he's overrated" assertion → **`hot_take`**.

### Edge case B — `reaction` vs. `hot_take`: the emotional declaration
> "That was the worst coaching performance I've ever seen, this staff has to be fired."

Has emotion (reaction) *and* an opinion-claim (hot take). **Decision rule:** if the post is anchored to a single just-happened moment and exists mainly to vent → `reaction`. If it generalizes into a standing claim/judgment that outlives the moment → `hot_take`. "has to be fired" is a standing claim → **`hot_take`**. Pure "AAAAA that was awful" stays `reaction`.

### Edge case C — `analysis` vs. `reaction`: the informed vent
> "Down 15 in the 4th because we ran zero off-ball movement the whole quarter, just iso after iso. Maddening."

Contains a real tactical observation *and* raw emotion. **Decision rule:** label by the post's primary function. If the tactical content is substantive enough to inform someone who didn't watch → `analysis`. If the "observation" is a one-line gripe and the post is mostly venting → `reaction`. This one has a genuine, checkable tactical claim (zero off-ball movement, iso-heavy) → **`analysis`**.

**General tie-breaker:** evidence + argument beats opinion beats pure emotion. When genuinely 50/50, pick the label requiring the *higher* bar of effort the post actually meets (analysis > hot_take > reaction), and log it in the dataset `notes` column.

---

## 4. Data Collection Plan

- **Source:** public r/nba comments only — game threads, post-game threads, and the daily discussion thread are the richest mix. No private/authenticated content.
- **Method (planned → actual):** I planned to pull comments via Reddit's public `.json` API. In practice **Reddit now returns `403 Blocked` to non-OAuth clients** (confirmed from a normal network, not a sandbox artifact), so I pivoted to **[PullPush](https://pullpush.io)**, a public Reddit archive API requiring no auth — keeping the project free and dependency-light instead of registering an OAuth app. The collector script (`scripts/collect_reddit.py`) paginates PullPush, length-filters (30–700 chars), dedupes, and decodes HTML entities. I read a sample of the pulled comments to confirm the labels apply cleanly before committing to the full annotation pass.
- **Target:** **≥ 200 examples**, aiming for **roughly balanced** thirds — minimum ~20% per label, and no label above 70% (hard ceiling per spec). Realistically `reaction` is the most common genre on r/nba, so I'll have to *deliberately oversample* `analysis` by pulling from longer top-level comments and tactical threads.
- **If a label is underrepresented after 200:** collect more of that label specifically before training — e.g. mine known analysis-heavy posters / tactical breakdown threads for more `analysis`. I will not let the split sit imbalanced just to hit a round number.
- **Format:** one CSV, columns `text,label,notes`. The notebook does the 70/15/15 train/val/test split — I do **not** pre-split.

---

## 5. Evaluation Metrics

Accuracy alone is not enough: on a 3-class task a model that just predicts the majority class can still post a deceptively okay number, and it tells me nothing about *which* distinction the model failed to learn.

- **Overall accuracy** — headline number, and the direct baseline-vs-fine-tuned comparison.
- **Per-class precision / recall / F1** — the real signal. I specifically expect `analysis` recall to be the hard one (the model may collapse weakly-argued analysis into `hot_take`). Per-class F1 is the single most useful number per label.
- **Confusion matrix** — to see *direction* of errors. My hypothesis is the dominant confusion is `analysis ↔ hot_take` (the evidence/assertion boundary), with `reaction` being the easiest class.
- **Macro-averaged F1** — because I care about all three classes equally even if the dataset isn't perfectly balanced; macro-F1 punishes a model that quietly ignores a minority class.

---

## 6. Definition of Success

This is a subjective task, so I'm not chasing 95%+ — suspiciously high accuracy would signal label leakage or labels that are too easy.

- **Minimum bar (fine-tuning "worked"):** fine-tuned model **meaningfully beats** the zero-shot Groq baseline on overall accuracy, and **every per-class F1 ≥ 0.55** (no class the model completely fails to learn).
- **Good-enough-to-deploy bar:** overall accuracy **≥ 0.75**, macro-F1 **≥ 0.70**, and the `reaction` class (the easy, high-volume one) at F1 **≥ 0.80** — because a real community tool that mislabels obvious reactions would feel broken to users.
- **Honest failure outcome:** if the fine-tuned model barely beats or loses to the baseline, that's a finding, not a fail — it means my labels are too noisy/easy or the boundary is genuinely ill-defined, and I'll say so in the report.

These are specific enough to objectively check against the final numbers.

---

## 7. AI Tool Plan

There's no application code to generate here, so AI tools help at three specific points:

### a. Label stress-testing (before annotating)
Give an LLM (Claude) my three definitions + edge-case rules and ask it to generate 5–10 posts that sit *on the boundary* between two labels. If I can't classify its outputs cleanly with my own rules, the definitions need tightening — I'll do that before annotating 200. **Verification:** I classify each generated post myself first, then check whether my rule resolves it; ambiguous ones drive a definition edit.

### b. Annotation assistance (optional pre-labeling)
I may use an LLM to **pre-label a batch** of collected posts by feeding it the Section 2 definitions, then **review and correct every single one** myself — skimming defeats the purpose and poisons the training data. Any pre-labeled rows will be **flagged in the `notes` column** (e.g. `prelabeled:corrected` / `prelabeled:kept`) and disclosed in the README AI-usage section.

### c. Failure analysis (after fine-tuning)
Paste the list of misclassified test examples into an LLM and ask it to surface *patterns* (post length, sarcasm, a specific confused label pair, low-information posts). **Verification:** I re-read the flagged examples myself to confirm or discard each proposed pattern — the LLM proposes, I verify, and I report what I had to throw out.

---

## 8. Stretch Features

> Update this section *before* starting any stretch feature.

Candidates, in likely priority order:
1. **Error pattern analysis** — go beyond individual misses to a systematic pattern (cheapest, highest insight).
2. **Confidence calibration** — does a 90%-confident prediction beat a 60%-confident one?
3. **Deployed interface** — a small script/Gradio app that takes a post and returns label + confidence.
4. **Inter-annotator reliability** — have someone label 30+ examples, report Cohen's κ.

_(Not started yet.)_
