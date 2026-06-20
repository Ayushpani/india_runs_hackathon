# Redrob Rubric-Driven Skeptical Ranker (RDSR)

Rank the 100 best-fit candidates for a job from a pool of 100,000 profiles, in seconds,
on a laptop, with a defensible reason attached to every pick.

That is the whole task, and it sounds simple until you read the fine print. The dataset is
adversarial on purpose. It is seeded with profiles that are engineered to fool a naive
ranker: keyword-stuffed resumes with every fashionable term and none of the substance,
genuinely strong engineers who never once write the word "retrieval," and roughly eighty
"honeypot" profiles whose attributes are quietly impossible. A system that embeds text and
sorts by similarity walks straight into all three traps.

RDSR is built around a single conviction: **a candidate must demonstrate fit, not merely
claim it.** It reads the gap between what a profile says about itself and what its career
history actually shows, weighs evidence against red flags, and stays fast and reproducible
under hard compute limits.

---

## Table of contents

- [The problem, precisely](#the-problem-precisely)
- [How it works at a glance](#how-it-works-at-a-glance)
- [Architecture](#architecture)
- [The scoring cascade](#the-scoring-cascade)
- [The scoring model](#the-scoring-model)
- [Honeypot handling](#honeypot-handling)
- [Compute and reproducibility](#compute-and-reproducibility)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Usage](#usage)
- [Evaluation methodology](#evaluation-methodology)
- [Design rationale and trade-offs](#design-rationale-and-trade-offs)
- [Limitations and future work](#limitations-and-future-work)

---

## The problem, precisely

The target role is a Senior AI Engineer for a founding team. The job description is unusually
honest about what it wants and what it rejects: production experience with retrieval,
ranking, and recommendation systems at product companies; rigorous evaluation practice; and
real engineering. It explicitly turns away keyword-only profiles, pure-research backgrounds
with no production deployment, careers spent entirely in IT-services consulting, frequent
job-switching with no depth, and adjacent-but-mismatched specialisations such as computer
vision or speech with no retrieval or NLP exposure.

The traps in the data map directly onto those rejections:

| Trap | What it looks like | What defeats it |
| --- | --- | --- |
| Keyword stuffing | Dense, on-topic skill lists; incoherent title, summary, and history | Coherence check (profile vs. career) |
| Plain-language strength | Real ranking work described without the buzzwords | Dense semantic retrieval, not term matching |
| Honeypots | Subtly impossible attributes (e.g. eight years at a three-year-old company) | Consistency and honeypot gates |
| Wrong-but-adjacent | Strong CV/speech or research profiles, no IR/production | Rubric-driven anti-signals |

Ranking more than ten honeypots into the top 100 is an automatic disqualification, so the
defence against them is not optional polish; it is a hard requirement.

---

## How it works at a glance

The system is split so that everything expensive happens once, offline, and the ranking
step itself is a light, deterministic pass that meets a strict latency budget.

```
            OFFLINE  (run once, no time limit)              ONLINE  (< 5 min, CPU only, no network)
            =============================                  ========================================

  candidates.jsonl ──┐
                     │      ┌──────────────────┐                   ┌──────────────────────────┐
                     ├────▶ │   precompute.py  │     artifacts/    │          rank.py         │
  job description ───┤      │                  │ ────────────────▶ │                          │ ──▶ submission.csv
  (rubric.json)      │      │  embed roles +   │ features.parquet  │  retrieve → score → top  │     (100 ranked
                     │      │  derive features │ (role sims +      │  100 + reasoning         │      candidates +
                     │      │  + coherence     │  coherence)       │                          │      justifications)
                     │      └──────────────────┘                   └──────────────────────────┘
                     │
                     └─ parsed into a structured rubric of must-haves, nice-to-haves,
                        anti-signals, logistics, and behavioural priors
```

The ranking step never loads a transformer, and it reads the raw candidate file only to pull
full records for the retrieved shortlist -- never to embed or scan the whole pool. The model
and the heavy data work live in the offline phase, which is exactly why ranking the full pool
takes seconds rather than minutes.

---

## Architecture

### Phase A — Precomputation (offline, `precompute.py`)

Run once over the full pool. For every candidate it:

- Embeds each career role separately (title and description) with
  `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, mean-pooled), then records, for
  every rubric item, the candidate's single best-matching role. Scoring on the strongest role
  rather than a whole-career average is what stops one genuinely relevant role from being
  diluted away by unrelated ones — the failure mode that buries strong but narrowly described
  candidates. These best-role similarities are stored as the `rubric_sims` column, which the
  ranker reads directly with no model in the loop.
- Embeds the self-stated profile text (title, headline, summary) and stores the cosine
  similarity between profile and career as a `coherence_sim` feature. Coherence depends only
  on the candidate, not the job, so it is computed here, once. This is what keeps the
  transformer out of the ranking step entirely.
- Derives compact numeric features: an experience-consistency score, a production-signal
  count (mentions of shipping, scale, deployment), average tenure, and selected behavioural
  signals.
- Stores only compact features and role-level similarities, not the raw records, so the
  feature artifact stays small (about 3 MB) and is committed to the repository. Full candidate
  records are read back at rank time for the retrieved shortlist only, straight from
  `candidates.jsonl`.

The job description is distilled into `rubric.json`, whose items are embedded once.

To stay within memory limits on the full pool, precomputation streams the candidate file and
parses one record at a time rather than holding the entire parsed dataset in memory.

### Phase B — Ranking (online, `rank.py`)

A high-recall retrieval pass narrows 100,000 candidates to a shortlist, and a careful,
skeptical scoring cascade ranks the shortlist.

```
   100,000 candidates
        │
        │   Vectorised retrieval over precomputed best-role similarities:
        │   per-candidate best-role match to each must-have, floored at 0.30
        │   (configurable), weighted by must-have importance, gated by
        │   experience consistency
        ▼
     2,500 candidates                     <-- high-recall shortlist (cheap, fully vectorised)
        │
        │   Six-layer skeptical scoring (per candidate)
        ▼
       100 candidates                      <-- ranked best-first, ties broken by candidate_id
        │
        │   Fact-grounded reasoning generated for each
        ▼
   submission.csv
```

---

## The scoring cascade

Each candidate in the shortlist passes through six layers. The first is a gate; the rest
combine into a score.

```
   candidate
      │
      ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ L1  Consistency + honeypot gate                              │
  │     internally impossible profile?  ───── yes ─────▶ DROP    │
  └─────────────────────────────────────────────────────────────┘
      │ no
      ▼
  ┌──────────────────────────┐   ┌──────────────────────────────────────────┐
  │ L2  Evidence fit          │   │  best-role semantic match to weighted      │
  │     (the base score)      │──▶│  must-haves + nice-to-haves, plus          │
  │                           │   │  production-signal bonuses                  │
  └──────────────────────────┘   └──────────────────────────────────────────┘
      │
      ▼
  ┌──────────────────────────┐   ┌──────────────────────────────────────────┐
  │ L3  Coherence  (× mult.)  │──▶│  does the self-description match the work?  │
  └──────────────────────────┘   │  penalises stuffed / scrambled profiles     │
      │                          └──────────────────────────────────────────┘
      ▼
  ┌──────────────────────────┐   ┌──────────────────────────────────────────┐
  │ L4  Anti-signals (× mult.)│──▶│  consulting-only, job-hopping-without-depth,│
  └──────────────────────────┘   │  wrapper-only, CV/speech-only, research-only│
      │                          └──────────────────────────────────────────┘
      ▼
  ┌──────────────────────────┐   ┌──────────────────────────────────────────┐
  │ L5  Availability (× mult.)│──▶│  recency, response rate, notice period,     │
  └──────────────────────────┘   │  work-mode and relocation fit               │
      │                          └──────────────────────────────────────────┘
      ▼
  ┌──────────────────────────┐   ┌──────────────────────────────────────────┐
  │ L6  Seniority  (× mult.)  │──▶│  fit to the JD's stated 5-9 year band;      │
  └──────────────────────────┘   │  gentle taper outside, hard floor below 2y  │
      │
      ▼
   final score
```

| Layer | File | Defends against |
| --- | --- | --- |
| L1 Consistency / honeypot | `src/consistency.py` | Impossible profiles, planted honeypots |
| L2 Evidence | `src/evidence.py` | Shallow or off-topic experience |
| L3 Coherence | `src/coherence.py` | Keyword stuffing, scrambled profiles |
| L4 Anti-signals | `src/antisignals.py` | The job description's explicit disqualifiers |
| L5 Availability | `src/availability.py` | Strong-on-paper but unreachable candidates |
| L6 Seniority | `src/seniority.py` | Mis-fit to the JD's stated experience band |

---

## The scoring model

For each candidate that clears the Layer 1 gate:

```
   final_score = evidence_fit
               x coherence_multiplier
               x anti_signal_multiplier
               x availability_multiplier
               x seniority_multiplier
```

The multiplicative form is deliberate. A strong evidence match is necessary but not
sufficient: a candidate who looks ideal on paper yet is incoherent, carries a serious red
flag, or is effectively unreachable is discounted in proportion, rather than being allowed
to win on evidence alone.

One subtlety worth calling out, because it is where naive rankers quietly fail: the
job-switching penalty is **depth-conditional**, not a hard tenure threshold. It ramps in
gradually below the rubric's stated boundary and is then attenuated by demonstrated depth
(production signals and evidence fit). The effect is that a genuine specialist with short but
substantive stints at fast-moving product companies is not mistaken for a title-chaser,
while someone with short tenures and thin evidence is penalised as intended. A flat
threshold would punish both identically, and would demote some of the strongest candidates
in the pool.

---

## Honeypot handling

Honeypots are profiles with subtly impossible attributes; the ground truth pins them to the
lowest relevance tier, and more than ten in the top 100 means disqualification regardless of
score. RDSR applies two complementary checks.

```
   honeypot defence
   ────────────────
   (1) aggregate consistency gate      over precomputed features; rejects profiles
                                       whose combined inconsistency score is extreme

   (2) profile-level detector          on the shortlist, where the full record is available;
       (is_honeypot)                   rejects when EITHER:
                                         - stated years of experience contradicts the actual
                                           career history by >= 3 years, OR
                                         - >= 3 skills are "advanced"/"expert" with 0 months used
```

The planted profiles betray themselves: the summary text and the sum of role durations agree
with each other, while the `years_of_experience` field is inflated or deflated. Both
thresholds were calibrated against the full-pool base rate so they flag only the rare,
genuinely impossible tail, not benign variation. In internal testing on the full pool, this
brought honeypot presence in the top 100 to zero.

---

## Compute and reproducibility

The ranking step must run within five minutes, in 16 GB of RAM, on CPU only, with no
network access. RDSR clears these with room to spare:

- **Ranking runtime:** a few seconds for the full 100,000-candidate pool on CPU, because the
  transformer and all embedding live in the offline phase (ranking reads only the shortlist's
  records from the source file).
- **Memory:** precomputation streams and parses one record at a time; ranking works on
  compact arrays and a columnar feature table.
- **No network or model calls during ranking:** all inference is offline; ranking performs
  only array operations and Python-level scoring.
- **Deterministic:** identical inputs produce identical outputs, with ties broken by
  candidate identifier in ascending order.

Precomputation is the only lengthy step. It runs once, offline, and is not subject to the
ranking latency budget.

---

## Repository layout

```
redrob-ranker/
├── precompute.py          Phase A: build embeddings and feature artifacts (offline)
├── rank.py                Phase B: retrieve, score, and write submission.csv (online)
├── parse_jd.py            Produce the structured rubric from the job description
├── rubric.json            Structured representation of the role requirements
├── baseline.py            BM25 reference ranker (for comparison only)
├── requirements.txt       Python dependencies
├── src/
│   ├── consistency.py     Layer 1: consistency and honeypot gates
│   ├── evidence.py        Layer 2: must-have and nice-to-have evidence fit
│   ├── coherence.py       Layer 3: profile-versus-career coherence multiplier
│   ├── antisignals.py     Layer 4: rubric-driven anti-signal penalties
│   ├── availability.py    Layer 5: behavioural availability multiplier
│   └── reasoning.py       Fact-grounded justification generation
├── eval/
│   ├── golden_eval.py     NDCG, MAP, and precision metrics against a labelled set
│   └── golden_set.json    Hand-labelled relevance tiers for local evaluation
├── tests/                 Unit tests for the scoring gates
└── artifacts/             Precomputed features (the slim ~3 MB parquet is committed; rest generated)
```

---

## Installation

Python 3.10 or later is recommended.

```
pip install -r requirements.txt
```

The first precomputation run downloads the `all-MiniLM-L6-v2` model from the Hugging Face
Hub. That is the only step that needs network access; ranking does not.

---

## Usage

The candidate dataset (`candidates.jsonl`) ships with the challenge bundle and is expected
one directory above this project, as `../candidates.jsonl`.

**1. Precompute artifacts (offline, run once):**

```
python precompute.py
```

For fast local iteration, build a reduced subsample instead:

```
python precompute.py --subsample
```

**2. Produce the ranking:**

```
python rank.py --candidates ../candidates.jsonl --out submission.csv
```

The similarity floor used for must-have and evidence matching is exposed as
`--sim-threshold` (default `0.30`, tuned for the role-level similarities); lowering it widens
recall at the cost of precision, and raising it does the reverse.

**3. Validate the submission format:**

```
python ../validate_submission.py submission.csv
```

**4. Evaluate against the labelled set:**

```
python eval/golden_eval.py submission.csv eval/golden_set.json
```

**5. Run the unit tests:**

```
python -m pytest tests/ -q
```

---

## Evaluation methodology

Official scoring happens once, against a hidden ground truth, with no interim feedback. Local
evaluation therefore relies on a curated golden set (`eval/golden_set.json`) that spans the
full range of relevance: clear best-fit candidates, strong candidates with a single notable
gap, relevant-but-adjacent profiles, coherent non-matches, and explicit negatives including a
confirmed honeypot. Every label is assigned by reading the candidate against the rubric, not
by trusting any single surface feature.

The harness reports NDCG at 10 and 50, mean average precision, and precision at 10, combined
into a composite that mirrors the official weighting. Its real job is to catch ordering
regressions and to validate specific behaviours, for example that a strong specialist is not
demoted by the anti-signal layer, and that honeypots never surface near the top.

A deliberate caveat: the golden set is a development instrument, not a prediction of the
hidden score. It is intentionally small and is best used to catch regressions and validate
behaviour, not to fit weights aggressively against.

---

## Design rationale and trade-offs

- **Dense retrieval over lexical matching.** Strong candidates may describe their work in
  plain language, so semantic embeddings of the career history capture them where term
  matching fails. That failure mode is exactly what the dataset is built to exploit. A BM25
  baseline is kept for comparison.
- **Coherence as a first-class signal.** Comparing the self-description against the
  demonstrated career history is the most direct defence against keyword stuffing, and it is
  cheap once the embeddings exist.
- **Multiplicative modifiers, not additive bonuses.** No single dimension should dominate; a
  serious deficiency in availability or a strong anti-signal must visibly discount an
  otherwise strong profile.
- **Offline-heavy, online-light.** Pushing all model inference and raw-data access into
  precomputation is what lets ranking meet the latency budget at scale while staying simple
  to reproduce.

---

## Limitations and future work

- **Hybrid retrieval.** Fusing the dense signal with a lexical one could improve recall for
  candidates who use exact, rare terminology; a standalone lexical baseline (`baseline.py`)
  exists, but lexical scoring is not yet fused into the main retrieval path.
- **Behavioural calibration.** The availability layer uses interpretable, hand-set weights.
  With labelled outcome data, these could be calibrated empirically.
- **Golden-set breadth.** A larger, more independently sourced labelled set would give a
  stronger evaluation signal and reduce the risk of fitting to the development set.
- **Automated rubric extraction.** The rubric is currently a structured, deterministic
  representation of the job description; an automated extraction step would let the system
  generalise to new roles out of the box.
