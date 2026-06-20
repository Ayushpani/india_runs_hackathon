"""
Redrob Rubric-Driven Skeptical Ranker -- hosted sandbox.

Runs the actual ranking pipeline on a small candidate sample (<=100): ranked output
and a downloadable CSV, the consistency / honeypot gate rejecting planted traps, and a
visual five-layer score breakdown for any candidate. It calls the same precompute() and
rank_from_features() the command line uses -- no reimplementation -- so what a reviewer
sees here is what runs at scale.
"""
import json
import os
import shutil
import tempfile
import time

import pandas as pd
import gradio as gr

from precompute import precompute
from rank import rank_from_features

HERE = os.path.dirname(os.path.abspath(__file__))
RUBRIC = json.load(open(os.path.join(HERE, 'rubric.json'), encoding='utf-8'))
SAMPLE_PATH = os.path.join(HERE, 'sample_candidates.json')   # official, shareable sample
TRAPS_PATH = os.path.join(HERE, 'synthetic_traps.json')       # hand-built impossible profiles
MAX_CANDIDATES = 100


# --------------------------------------------------------------------------- data

def _load_candidates(path):
    """Accept a JSON array, a single JSON object, or JSON-lines."""
    with open(path, encoding='utf-8') as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith('['):
        data = json.loads(text)
    elif stripped.startswith('{') and stripped.rstrip().endswith('}') and '\n' not in stripped.strip():
        data = [json.loads(text)]
    else:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    return data if isinstance(data, list) else [data]


# ----------------------------------------------------------------------- rendering

def _cards(n_ranked, n_dropped, secs):
    def card(value, label):
        return (f'<div class="rdsr-card"><div class="rdsr-v">{value}</div>'
                f'<div class="rdsr-l">{label}</div></div>')
    return ('<div class="rdsr-cards">'
            + card(n_ranked, "Candidates ranked")
            + card(n_dropped, "Traps caught")
            + card(f"{secs:.1f}s", "Runtime on CPU")
            + '</div>')


def _traps_html(dropped):
    if not dropped:
        return ('<div class="rdsr-panel"><div class="rdsr-h">Traps caught</div>'
                '<div class="rdsr-muted">No honeypots or impossible profiles were present '
                'in this input.</div></div>')
    items = "".join(f'<div class="rdsr-trap"><span class="rdsr-id">{d["candidate_id"]}</span>'
                    f'<span class="rdsr-reason">{d["reason"]}</span></div>' for d in dropped)
    return ('<div class="rdsr-panel"><div class="rdsr-h">Traps caught &middot; removed before ranking</div>'
            + items + '</div>')


def _bar(label, value, kind):
    """One layer row: label, proportional bar, value. Base layer is blue; multipliers
    are green when they help (>=1.0) and red when they penalise (<1.0)."""
    if kind == 'base':
        pct, color = max(0.0, min(100.0, value / 1.2 * 100)), '#6366f1'
    else:
        pct = max(0.0, min(100.0, value / 1.5 * 100))
        color = '#16a34a' if value >= 0.999 else '#dc2626'
    return (f'<div class="rdsr-row"><div class="rdsr-name">{label}</div>'
            f'<div class="rdsr-track"><div class="rdsr-bar" style="width:{pct:.0f}%;background:{color}"></div></div>'
            f'<div class="rdsr-num">{value:.3f}</div></div>')


def explain(cid, state):
    if not state or not cid or cid not in state.get('layers', {}):
        return '<div class="rdsr-muted">Select a candidate to see how its score was built.</div>'
    L = state['layers'][cid]
    l6 = L.get('L6_seniority', 1.0)
    final = L['L2_evidence'] * L['L3_coherence'] * L['L4_antisignals'] * L['L5_availability'] * l6
    rows = (_bar('L2 &middot; Evidence fit (base)', L['L2_evidence'], 'base')
            + _bar('L3 &middot; Coherence (multiplier)', L['L3_coherence'], 'mult')
            + _bar('L4 &middot; Anti-signals (multiplier)', L['L4_antisignals'], 'mult')
            + _bar('L5 &middot; Availability (multiplier)', L['L5_availability'], 'mult')
            + _bar('L6 &middot; Seniority (multiplier)', l6, 'mult'))
    return (f'<div class="rdsr-panel"><div class="rdsr-h">Score breakdown &middot; {cid}</div>'
            f'<div class="rdsr-muted" style="margin-bottom:10px">L1 consistency / honeypot gate: passed</div>'
            f'{rows}'
            f'<div class="rdsr-formula">Final = L2 &times; L3 &times; L4 &times; L5 &times; L6 = <b>{final:.4f}</b></div>'
            f'<div class="rdsr-reason-box"><b>Reasoning for the recruiter</b><br>{state["reason"][cid]}</div>'
            f'</div>')


# ------------------------------------------------------------------------- compute

def run_ranking(file_path):
    t0 = time.time()
    if file_path:
        candidates = _load_candidates(file_path)
    else:
        # Default demo: official sample (real, shareable) + a few clearly-synthetic
        # impossible profiles so the gate has traps to reject.
        candidates = _load_candidates(SAMPLE_PATH) + _load_candidates(TRAPS_PATH)
    if len(candidates) > MAX_CANDIDATES:
        candidates = candidates[:MAX_CANDIDATES]

    tmp = tempfile.mkdtemp(prefix="rdsr_")
    try:
        jsonl = os.path.join(tmp, 'candidates.jsonl')
        with open(jsonl, 'w', encoding='utf-8') as f:
            for c in candidates:
                f.write(json.dumps(c) + "\n")
        precompute(candidates_path=jsonl, out_dir=tmp)
        df = pd.read_parquet(os.path.join(tmp, 'precomputed_features.parquet'))
        result = rank_from_features(df, RUBRIC, jsonl, top_n=len(candidates),
                                    backfill=False, with_layers=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rows, dropped = result['rows'], result['dropped']
    secs = time.time() - t0

    disp = pd.DataFrame([{'rank': r['rank'], 'candidate_id': r['candidate_id'],
                          'score': round(r['score'], 4), 'reasoning': r['reasoning']}
                         for r in rows])

    out_csv = os.path.join(tempfile.gettempdir(), 'ranked_submission.csv')
    disp[['candidate_id', 'rank', 'score', 'reasoning']].to_csv(out_csv, index=False)

    state = {'layers': {r['candidate_id']: r['layers'] for r in rows},
             'reason': {r['candidate_id']: r['reasoning'] for r in rows}}
    choices = [r['candidate_id'] for r in rows]
    first = choices[0] if choices else None

    return (_cards(len(rows), len(dropped), secs), disp, out_csv, _traps_html(dropped),
            gr.update(choices=choices, value=first), state, explain(first, state))


# ------------------------------------------------------------------------------ UI

CSS = """
.gradio-container {max-width: 1140px !important; margin: 0 auto !important;}
#rdsr-hero {text-align:center; padding: 6px 0 2px;}
#rdsr-hero h1 {margin:0; font-size: 30px; letter-spacing:-.01em;}
#rdsr-hero p {margin:6px 0 0; opacity:.72; font-size:15px;}
.rdsr-cards {display:flex; gap:12px; margin:10px 0 4px;}
.rdsr-card {flex:1; border:1px solid var(--block-border-color); border-radius:12px;
  padding:14px 10px; text-align:center; background:var(--block-background-fill);}
.rdsr-v {font-size:26px; font-weight:750; line-height:1;}
.rdsr-l {font-size:11px; opacity:.65; text-transform:uppercase; letter-spacing:.06em; margin-top:6px;}
.rdsr-panel {border:1px solid var(--block-border-color); border-radius:12px; padding:14px 16px;
  background:var(--block-background-fill);}
.rdsr-h {font-weight:700; margin-bottom:10px; font-size:15px;}
.rdsr-muted {opacity:.65; font-size:13px;}
.rdsr-trap {display:flex; gap:10px; align-items:baseline; padding:6px 0;
  border-top:1px dashed rgba(127,127,127,.22);}
.rdsr-id {font-family:ui-monospace,Menlo,Consolas,monospace; font-weight:700; font-size:13px; white-space:nowrap;}
.rdsr-reason {font-size:13px; opacity:.85;}
.rdsr-row {display:flex; align-items:center; gap:12px; margin:7px 0;}
.rdsr-name {width:230px; font-size:13px;}
.rdsr-track {flex:1; height:16px; border-radius:7px; background:rgba(127,127,127,.16); overflow:hidden;}
.rdsr-bar {height:16px; border-radius:7px;}
.rdsr-num {width:54px; text-align:right; font-variant-numeric:tabular-nums; font-weight:650; font-size:13px;}
.rdsr-formula {margin-top:12px; padding:10px 12px; border-radius:9px;
  background:rgba(99,102,241,.10); font-size:14px;}
.rdsr-reason-box {margin-top:12px; padding:10px 12px; border-radius:9px;
  background:rgba(127,127,127,.08); font-size:13px; line-height:1.5;}
"""

HOW_IT_WORKS = """
### The problem

Rank the best-fit candidates for a **Senior AI Engineer (founding team)** role. The pool is
**adversarial by design**: it mixes keyword-stuffed profiles, strong engineers who never use the
obvious buzzwords, and "honeypot" profiles whose attributes are quietly impossible. A system that
just embeds text and sorts by similarity walks into all three traps.

This ranker's core conviction: **a candidate must demonstrate fit, not merely claim it.**

### Two phases

- **Offline (once):** each career role is embedded separately; for every rubric requirement we keep
  the candidate's *single best-matching role* (so one strong role is not diluted by unrelated ones).
  Profile-vs-career coherence and compact behavioural features are precomputed too.
- **Online (seconds, CPU, no network):** a vectorised retrieval pass shortlists candidates, then a
  six-layer skeptical cascade scores them and writes the ranked CSV.

### Retrieval

Candidates are shortlisted by their best-role similarity to the weighted **must-haves**, floored at
0.30 and gated by experience consistency. This is a recall step; the judging happens in the cascade.

### The six-layer cascade

| Layer | Role | Defends against |
|---|---|---|
| **L1 Consistency / honeypot** | hard gate | planted impossible profiles |
| **L2 Evidence fit** | base score | shallow or off-topic experience |
| **L3 Coherence** | multiplier | keyword-stuffed / scrambled profiles |
| **L4 Anti-signals** | multiplier | the JD's explicit disqualifiers (consulting-only, job-hopping-without-depth, wrapper-only, CV/speech-only, research-only) |
| **L5 Availability** | multiplier | strong-on-paper but unreachable candidates |
| **L6 Seniority** | multiplier | mis-fit to the JD's stated 5-9 year experience band |

**Final score = Evidence x Coherence x Anti-signals x Availability x Seniority.** The multiplicative
form means a serious weakness on any axis visibly discounts an otherwise strong profile, rather than
being out-voted by a high evidence match.

### Honeypot handling

Two checks: an aggregate consistency gate, and a profile-level detector on the shortlist that rejects
a candidate when stated years contradict the actual career by 3+ years, or when 3+ skills are marked
expert/advanced with zero months of use. In the demo you can watch both fire.

### Reading the demo

Run the ranker, then pick any candidate to see the **per-layer breakdown** -- the bar for each layer
shows whether it helped (green, >= 1.0) or penalised (red, < 1.0) the score, and the reasoning string
is the plain-language justification attached to that pick.
"""

ABOUT = """
### About

- **Compute:** the ranking step runs on CPU, within 16 GB RAM, with no network access, in well under
  five minutes on the full pool. All model inference and raw-data access live in the offline phase.
- **This sandbox** runs the same code on a small sample (<= 100 candidates) so the behaviour is
  verifiable end to end. The first build downloads the embedding model once.
- **Embedding model:** sentence-transformers/all-MiniLM-L6-v2 (384-dim, mean-pooled).
- **Source, methodology, evaluation:** https://github.com/Ayushpani/india_runs_hackathon
"""


with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
               css=CSS, title="Redrob Skeptical Ranker") as demo:
    gr.HTML('<div id="rdsr-hero"><h1>Redrob Rubric-Driven Skeptical Ranker</h1>'
            '<p>Explainable, trap-resistant candidate ranking for a Senior AI Engineer role '
            '&mdash; runs end to end on CPU.</p></div>')

    state = gr.State()

    with gr.Tabs():
        with gr.Tab("Run the ranker"):
            with gr.Row():
                file_in = gr.File(
                    label="Candidates (.json or .jsonl, up to 100). Leave empty to use the demo sample.",
                    file_types=['.json', '.jsonl'], type="filepath", scale=4)
                run_btn = gr.Button("Run ranking", variant="primary", scale=1)

            cards = gr.HTML()
            out_table = gr.Dataframe(
                headers=['rank', 'candidate_id', 'score', 'reasoning'],
                datatype=['number', 'str', 'number', 'str'],
                column_widths=['7%', '18%', '10%', '65%'],
                wrap=True, label="Ranked candidates", interactive=False)
            csv_out = gr.File(label="Download ranked CSV")

            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    traps_html = gr.HTML()
                with gr.Column(scale=1):
                    cid_dd = gr.Dropdown(label="Explain a candidate's score",
                                         choices=[], interactive=True)
                    explain_html = gr.HTML()

        with gr.Tab("How it works"):
            gr.Markdown(HOW_IT_WORKS)
        with gr.Tab("About"):
            gr.Markdown(ABOUT)

    outputs = [cards, out_table, csv_out, traps_html, cid_dd, state, explain_html]
    run_btn.click(run_ranking, inputs=[file_in], outputs=outputs)
    cid_dd.change(explain, inputs=[cid_dd, state], outputs=[explain_html])
    # Land on a populated, working demo.
    demo.load(lambda: run_ranking(None), inputs=None, outputs=outputs)


if __name__ == "__main__":
    demo.launch()
