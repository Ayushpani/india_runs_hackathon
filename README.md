<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&duration=3200&pause=900&color=6E78FF&center=true&vCenter=true&width=860&height=60&lines=Rubric-Driven+Skeptical+Ranker;100%2C000+candidates+%E2%86%92+the+top+100%2C+in+seconds;Explainable+%7C+Trap-resistant+%7C+Reproducible" alt="Rubric-Driven Skeptical Ranker" />

<h1>Redrob Rubric-Driven Skeptical Ranker (RDSR)</h1>

<p><i>Rank the 100 best-fit candidates for a role out of 100,000, in seconds, on a laptop,<br/>with a defensible reason attached to every single pick.</i></p>

<p>
<img src="https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white" alt="python"/>
<img src="https://img.shields.io/badge/compute-CPU--only-2ea44f" alt="cpu"/>
<img src="https://img.shields.io/badge/runtime-~15s%20for%20100k-2ea44f" alt="runtime"/>
<img src="https://img.shields.io/badge/network%20at%20rank%20time-none-2ea44f" alt="no network"/>
<img src="https://img.shields.io/badge/reproducibility-clean--room%20verified-2ea44f" alt="reproducible"/>
<img src="https://img.shields.io/badge/scoring%20cascade-6%20layers-6E78FF" alt="cascade"/>
</p>

<p>
<a href="https://huggingface.co/spaces/AyushPani/redrob-ranker-sandbox">
<img src="https://img.shields.io/badge/Live%20Sandbox-Run%20it%20in%20your%20browser-FFD21E?logo=huggingface&logoColor=black" alt="Live Sandbox"/>
</a>
</p>

</div>

---

## Why this exists

Rank the best-fit candidates for a **Senior AI Engineer (founding team)** role from a pool of
100,000 profiles. It sounds routine until you read the fine print: **the dataset is adversarial
on purpose.** It is seeded with profiles engineered to fool a naive ranker, and ranking more than
ten "honeypot" profiles into the top 100 is an automatic disqualification.

A system that simply embeds text and sorts by similarity walks into every trap at once. RDSR is
built on one conviction:

> **A candidate must *demonstrate* fit, not merely *claim* it.**

It reads the gap between what a profile says about itself and what its career history actually
shows, weighs evidence against red flags, and stays fast and reproducible under hard limits.

<div align="center">

```mermaid
flowchart LR
    subgraph POOL["The adversarial pool"]
        direction TB
        T1["Keyword stuffers<br/><i>every buzzword, no substance</i>"]
        T2["Plain-language talent<br/><i>real work, no buzzwords</i>"]
        T3["Honeypots<br/><i>quietly impossible profiles</i>"]
        T4["Wrong-but-adjacent<br/><i>CV / speech / pure research</i>"]
    end
    T1 --> D1["Coherence gate"]
    T2 --> D2["Role-level dense evidence"]
    T3 --> D3["Consistency / honeypot gate"]
    T4 --> D4["Rubric anti-signals"]
    D1 & D2 & D3 & D4 --> R(["Honest top-100 ranking"])
```

</div>

---

## How it works, at a glance

Everything expensive happens **once, offline**. The ranking step itself is a light, deterministic
pass that meets a strict latency budget.

<div align="center">

```mermaid
flowchart LR
    A["candidates.jsonl<br/>100,000 profiles"] --> P
    JD["job description<br/>(rubric.json)"] --> P
    subgraph OFF["OFFLINE  ·  run once  ·  no time limit"]
        P["precompute.py<br/>embed each role · derive features · coherence"]
    end
    P --> ART[("artifacts/<br/>features.parquet  ~3 MB")]
    subgraph ON["ONLINE  ·  &lt; 20s  ·  CPU  ·  no network"]
        R["rank.py<br/>retrieve → 6-layer score → reason"]
    end
    ART --> R
    A -. "full records for the shortlist only" .-> R
    R --> OUT["submission.csv<br/>top 100 + reasoning"]
```

</div>

The ranking step **never loads a transformer**, and it reads the raw candidate file **only** to
pull full records for the ~2,500 shortlisted candidates &mdash; never to embed or scan the whole
pool. That is exactly why ranking 100,000 candidates takes seconds, not minutes.

---

## The scoring cascade

Each shortlisted candidate passes through six layers. The first is a hard gate; the rest combine
multiplicatively into one score.

<div align="center">

```mermaid
flowchart TD
    C(["Candidate from shortlist"]) --> L1{"L1 · Consistency / honeypot gate<br/>internally impossible profile?"}
    L1 -- yes --> DROP["DROP (never ranked)"]
    L1 -- no --> L2["L2 · Evidence fit  —  the base score<br/>best-role match to weighted must-haves"]
    L2 --> L3["L3 · Coherence  (× multiplier)<br/>does the self-description match the work?"]
    L3 --> L4["L4 · Anti-signals  (× multiplier)<br/>the JD's explicit disqualifiers"]
    L4 --> L5["L5 · Availability  (× multiplier)<br/>recency · response · notice · work-mode"]
    L5 --> L6["L6 · Seniority  (× multiplier)<br/>fit to the JD's 5–9 year band"]
    L6 --> S(["Final score → rank"])
```

</div>

| Layer | File | What it defends against |
| :-- | :-- | :-- |
| **L1** Consistency / honeypot | `src/consistency.py` | Impossible profiles, planted honeypots |
| **L2** Evidence fit | `src/evidence.py` | Shallow or off-topic experience |
| **L3** Coherence | `src/coherence.py` | Keyword stuffing, scrambled profiles |
| **L4** Anti-signals | `src/antisignals.py` | The JD's explicit rejections |
| **L5** Availability | `src/availability.py` | Strong-on-paper but unreachable candidates |
| **L6** Seniority | `src/seniority.py` | Mis-fit to the stated experience band |

```
final_score  =  evidence_fit
             ×  coherence_multiplier
             ×  anti_signal_multiplier
             ×  availability_multiplier
             ×  seniority_multiplier
```

The multiplicative form is deliberate: a strong evidence match is **necessary but not sufficient**.
A candidate who looks ideal on paper yet is incoherent, carries a serious red flag, or is
effectively unreachable is discounted *in proportion* &mdash; rather than winning on evidence alone.

---

## How to read a score

The final score is a single number whose **only job is to rank** (higher = better fit). It is
**not** a probability or a percentage. Here is exactly how to interpret one.

**1. The base — evidence fit (L2).** A weighted measure of how well a candidate's *single best
matching role* covers the must-have requirements, after subtracting a `0.30` "background-noise"
floor (see below). For this pool it typically lands between `0.00` and `~0.25`:

| Evidence (L2) | Meaning |
| :-- | :-- |
| `0.00` | No role clears the relevance floor on any must-have — off-topic. |
| `~0.08–0.10` | Borderline — covers some must-haves, moderately. |
| `~0.12–0.18` | Strong, on-topic coverage across the weighted must-haves. |
| `0.20+` | Bullseye — deep, multi-requirement match. |

**2. The multipliers (L3–L6) each centre on `1.0`:**

| Multiplier value | Meaning | Example |
| :-- | :-- | :-- |
| `= 1.0` | Neutral — no effect | a coherent profile, no red flags |
| `< 1.0` | **Penalty** | `0.45` = the consulting-only penalty roughly halves the score |
| `> 1.0` | Mild boost | `1.10` = highly responsive, immediately available |

**3. Worked example.** A candidate with evidence `0.15`, coherence `1.00`, anti-signals `0.97`,
availability `1.10`, seniority `1.00`:

```
0.15 × 1.00 × 0.97 × 1.10 × 1.00  =  0.160
```

So a `0.16` outranks a `0.10` because it pairs stronger evidence with fewer penalties. A `0.05` is
weak — either thin evidence, or a serious penalty stacked on top of a modest match.

**4. The `0.30` retrieval floor.** Cosine similarity below `0.30` is treated as background noise,
not real evidence ("the words look vaguely similar, but it isn't a genuine match"). It is tuned
for the role-level similarities this pipeline uses. Evidence is scaled as
`(similarity − 0.30) / 0.70`, so only signal *above* the noise floor contributes.

> In short: **bigger is better, `1.0` multipliers are neutral, anything below `1.0` is the system
> docking points for a real concern, and the number itself is a ranking key — not a grade.**

---

## Honeypots: the disqualifier defence

Honeypots are profiles with subtly impossible attributes; the ground truth pins them to the lowest
tier, and **more than ten in the top 100 is an automatic disqualification.** RDSR applies two
complementary checks:

1. **Aggregate consistency gate** over precomputed features — rejects profiles whose combined
   inconsistency score is extreme.
2. **Profile-level detector** on the shortlist — rejects a candidate when **either** stated years
   of experience contradict the actual career history by 3+ years, **or** 3+ skills are marked
   "advanced"/"expert" with **zero** months of use (impossible).

In internal testing on the full pool, this brought honeypot presence in the top 100 to **zero**.

---

## Reasoning: a defensible reason for every pick

Every top-100 row carries a one-to-two sentence justification that is:

- **Fact-grounded** — every clause is drawn from values in the candidate's own record; no skill,
  employer, or number is ever invented.
- **Genuinely varied** — sentence structure, the closing phrase, and which secondary evidence is
  emphasised are chosen by a stable hash of the candidate, so neighbouring rows never share a
  template.
- **Honest** — real concerns (short tenure, long notice, earlier-career) are surfaced, not hidden.
- **Rank-consistent** — confident at the top, appropriately hedged lower down.

> *"Recommendation Systems Engineer (6y) at Swiggy and Mad Street Den: ranking and recommendation
> systems, ranking evaluation (NDCG, A/B testing) with MLflow and FAISS. A bullseye for the JD's
> ranking needs. One caveat: short average tenure (18m)."*

---

## Compute and reproducibility

The ranking step must run within five minutes, in 16 GB of RAM, on CPU only, with no network.
RDSR clears these comfortably:

- **Ranking runtime:** ~15 seconds for the full 100,000-candidate pool on CPU.
- **No network or model calls during ranking** — all inference is offline; ranking performs only
  array operations and Python-level scoring.
- **Deterministic** — identical inputs produce identical outputs; ties break by candidate id.
- **Clean-room verified** — a fresh clone plus the committed 3 MB artifact reproduces the exact
  `submission.csv` in ~15 seconds.

---

## Repository layout

```
redrob-ranker/
├── precompute.py          Phase A · build embeddings + feature artifacts (offline)
├── rank.py                Phase B · retrieve, score, write submission.csv (online)
├── parse_jd.py            Build the structured rubric (hand-authored, documented)
├── rubric.json            Structured representation of the role requirements
├── requirements.txt       Pinned dependencies (exact reproduction)
├── src/
│   ├── consistency.py     L1 · consistency and honeypot gates
│   ├── evidence.py        L2 · must-have / nice-to-have evidence fit
│   ├── coherence.py       L3 · profile-versus-career coherence
│   ├── antisignals.py     L4 · rubric-driven anti-signal penalties
│   ├── availability.py    L5 · behavioural availability multiplier
│   ├── seniority.py       L6 · experience-band fit multiplier
│   └── reasoning.py       Fact-grounded justification generation
├── eval/
│   ├── golden_eval.py     NDCG / MAP / precision + recall metrics
│   └── golden_set.json    62 hand-labelled relevance tiers
├── sandbox/               Hosted Gradio demo (see Live Sandbox above)
├── tests/                 Unit tests for the scoring gates
└── artifacts/             precomputed_features.parquet (slim, committed)
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Phase A — build artifacts (offline, run once; downloads the embedding model)
python precompute.py

# Phase B — produce the ranking (CPU, no network, seconds)
python rank.py --candidates ../candidates.jsonl --out submission.csv

# Validate the submission format
python ../validate_submission.py submission.csv

# Evaluate against the labelled set
python eval/golden_eval.py submission.csv eval/golden_set.json

# Run the unit tests
python -m pytest tests/ -q
```

The committed artifact already lets `rank.py` reproduce the submission without re-running
precompute. The `--sim-threshold` flag (default `0.30`) exposes the evidence noise floor.

---

## Evaluation methodology

Official scoring happens once, against a hidden ground truth, weighted toward the very top of the
list (**NDCG@10 carries the most weight**, then NDCG@50, then MAP). Because there is no interim
feedback, local evaluation relies on a curated golden set (`eval/golden_set.json`) of **62
candidates** spanning the full relevance range: clear best-fits, strong candidates with a single
gap, relevant-but-adjacent profiles, coherent non-matches, keyword-stuffer traps, and a confirmed
honeypot.

The harness reports the official-style composite **and** a direct, recall-sensitive metric — the
fraction of labelled strong/relevant candidates that actually reach the submitted top-K. Its job is
to catch ordering regressions and validate specific behaviours (a strong specialist is not demoted
by the anti-signal layer; honeypots never surface; negative controls never leak).

<details>
<summary><b>A note on honest evaluation</b></summary>

The golden set is a development instrument, not a prediction of the hidden score — it is
intentionally small and hand-labelled, so it is used to catch regressions and validate behaviour,
not to fit weights aggressively. Decisions in this project are made by measurement, not optimism.
</details>

---

## Design rationale and trade-offs

<details>
<summary><b>Expand</b></summary>

- **Dense retrieval over lexical matching.** Strong candidates often describe their work in plain
  language; semantic embeddings of the career history capture them where term matching fails — the
  exact failure mode the dataset is built to exploit.
- **Role-level evidence, not career averaging.** Each role is embedded separately and the *best*
  role per requirement is kept, so a single highly-relevant role is not diluted by unrelated ones.
- **Multiplicative modifiers, not additive bonuses.** No single dimension should dominate; a serious
  deficiency must visibly discount an otherwise strong profile.
- **Offline-heavy, online-light.** Pushing all model inference and heavy data work into
  precomputation is what lets ranking meet the latency budget at scale while staying simple to
  reproduce.
- **Gentle, bounded modifiers.** Availability and seniority *modulate* a score rather than halving
  it — a logistics or years signal should break ties, not bury a strong fit.

</details>

## What we tested and rejected

Not every promising idea survives contact with measurement. Each of the following was built and
A/B-tested against the baseline on the labelled set, then **deliberately left out** because it did
not improve the ranking — keeping the pipeline simpler, faster, and easier to defend is the better
trade.

| Idea | Why it was rejected |
| :-- | :-- |
| **Hybrid (lexical + dense) retrieval** | No recall gain — the role-level evidence path already surfaces the strong candidates a lexical signal would target. |
| **Cross-encoder reranker** | A full re-scoring pass over the shortlist did not beat the bi-encoder baseline; a stronger relevance model agreed the borderline candidates were genuinely borderline. |
| **Skill-assessment feature** | The signal is sparse and does not separate strong candidates from adjacent ones — it would only add noise. |

The rubric itself is a deliberate, hand-authored representation of one fixed job description, chosen
over automated extraction precisely because human judgment encodes nuances a generic extractor
would flatten.

---

<div align="center">

**Live demo:** <a href="https://huggingface.co/spaces/AyushPani/redrob-ranker-sandbox">huggingface.co/spaces/AyushPani/redrob-ranker-sandbox</a>

<sub>Author: Ayush Panigrahi</sub>

</div>
