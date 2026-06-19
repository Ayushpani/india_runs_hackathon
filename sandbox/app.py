"""
Redrob Rubric-Driven Skeptical Ranker -- hosted sandbox.

A reviewer can run the *actual* ranking pipeline on a small candidate sample
(<=100), see the ranked output and a downloadable CSV, watch the consistency /
honeypot gate reject planted traps, and open any candidate's five-layer score
breakdown. It calls the same precompute() and rank_from_features() the command
line uses -- no reimplementation -- so what you see here is what runs at scale.
"""
import json
import os
import shutil
import tempfile

import pandas as pd
import gradio as gr

from precompute import precompute
from rank import rank_from_features

HERE = os.path.dirname(os.path.abspath(__file__))
RUBRIC = json.load(open(os.path.join(HERE, 'rubric.json'), encoding='utf-8'))
SAMPLE_PATH = os.path.join(HERE, 'sample_candidates.json')   # official, shareable sample
TRAPS_PATH = os.path.join(HERE, 'synthetic_traps.json')       # hand-built impossible profiles
MAX_CANDIDATES = 100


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


def run_ranking(file_path):
    if file_path:
        candidates = _load_candidates(file_path)
    else:
        # Default demo: the official sample (real, shareable) plus a few clearly
        # synthetic impossible profiles so the gate has traps to reject.
        candidates = _load_candidates(SAMPLE_PATH) + _load_candidates(TRAPS_PATH)

    note = ""
    if len(candidates) > MAX_CANDIDATES:
        candidates = candidates[:MAX_CANDIDATES]
        note = f"Input truncated to the first {MAX_CANDIDATES} candidates (sandbox limit). "

    tmp = tempfile.mkdtemp(prefix="rdsr_")
    try:
        jsonl = os.path.join(tmp, 'candidates.jsonl')
        with open(jsonl, 'w', encoding='utf-8') as f:
            for c in candidates:
                f.write(json.dumps(c) + "\n")
        # Same offline step the full pipeline uses: embed roles, derive features,
        # compute coherence, store best-role rubric similarities.
        precompute(candidates_path=jsonl, out_dir=tmp)
        df = pd.read_parquet(os.path.join(tmp, 'precomputed_features.parquet'))
        result = rank_from_features(df, RUBRIC, top_n=len(candidates),
                                    backfill=False, with_layers=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rows, dropped = result['rows'], result['dropped']

    disp = pd.DataFrame([{'rank': r['rank'], 'candidate_id': r['candidate_id'],
                          'score': round(r['score'], 4), 'reasoning': r['reasoning']}
                         for r in rows])

    out_csv = os.path.join(tempfile.gettempdir(), 'ranked_submission.csv')
    disp[['candidate_id', 'rank', 'score', 'reasoning']].to_csv(out_csv, index=False)

    if dropped:
        traps = ("### Traps caught (removed before ranking)\n\n"
                 + "\n".join(f"- **{d['candidate_id']}** -- {d['reason']}" for d in dropped))
    else:
        traps = "### Traps caught\n\nNo honeypots or impossible profiles were present in this sample."

    state = {'layers': {r['candidate_id']: r['layers'] for r in rows},
             'reason': {r['candidate_id']: r['reasoning'] for r in rows}}
    choices = [r['candidate_id'] for r in rows]
    summary = (f"{note}Ranked **{len(rows)}** candidates; "
               f"**{len(dropped)}** removed by the consistency / honeypot gate.")
    return (disp, out_csv, traps,
            gr.update(choices=choices, value=(choices[0] if choices else None)),
            state, summary)


def explain(cid, state):
    if not state or not cid or cid not in state.get('layers', {}):
        return "Run the ranking, then select a candidate."
    L = state['layers'][cid]
    final = L['L2_evidence'] * L['L3_coherence'] * L['L4_antisignals'] * L['L5_availability']
    return f"""### Score breakdown -- {cid}

| Layer | Component | Value |
|---|---|---|
| L1 | Consistency / honeypot gate (passed) | {L['L1_consistency']:.2f} |
| L2 | Evidence fit (best-role must / nice match) | {L['L2_evidence']:.3f} |
| L3 | Coherence multiplier (self-description vs career) | {L['L3_coherence']:.3f} |
| L4 | Anti-signal multiplier (JD disqualifiers) | {L['L4_antisignals']:.3f} |
| L5 | Availability multiplier (recency, response, notice) | {L['L5_availability']:.3f} |

**Final score = L2 x L3 x L4 x L5 = {final:.4f}**

Reasoning shown to the recruiter:

> {state['reason'][cid]}
"""


INTRO = """# Redrob Rubric-Driven Skeptical Ranker

Ranks the best-fit candidates for a **Senior AI Engineer** role from a candidate pool, with a
defensible reason attached to every pick. The pool is adversarial by design -- it contains
keyword-stuffed profiles, strong engineers who never use the obvious buzzwords, and "honeypot"
profiles whose attributes are quietly impossible. A system that just embeds text and sorts by
similarity walks into all three traps.

This ranker insists a candidate **demonstrate** fit rather than claim it, through a five-layer
skeptical cascade:

1. **Consistency / honeypot gate** -- drop internally impossible profiles
2. **Evidence fit** -- best-role match against the rubric's must-haves and nice-to-haves
3. **Coherence** -- does the self-description match the actual career?
4. **Anti-signals** -- the job description's explicit disqualifiers
5. **Availability** -- recency, recruiter response, notice period

`Final = Evidence x Coherence x Anti-signals x Availability`

**Try it:** click *Run ranking* to use the default demo -- the challenge's official candidate
sample plus a few clearly-synthetic impossible profiles (honeypots, a consulting-only career,
a keyword-stuffer) -- or upload your own `.json` / `.jsonl` of up to 100 candidates. Watch the
gate reject the traps, then open any candidate to see exactly how the score was built.
"""


with gr.Blocks(title="Redrob Skeptical Ranker -- Sandbox") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        file_in = gr.File(label="Candidates (.json or .jsonl, up to 100). Leave empty to use the sample.",
                          file_types=['.json', '.jsonl'], type="filepath")
        run_btn = gr.Button("Run ranking", variant="primary")
    summary = gr.Markdown()
    out_table = gr.Dataframe(headers=['rank', 'candidate_id', 'score', 'reasoning'],
                             wrap=True, label="Ranked candidates")
    csv_out = gr.File(label="Download ranked CSV")
    with gr.Row():
        with gr.Column():
            traps_md = gr.Markdown()
        with gr.Column():
            cid_dd = gr.Dropdown(label="Explain a candidate's score", choices=[], interactive=True)
            explain_md = gr.Markdown()
    state = gr.State()

    run_btn.click(run_ranking, inputs=[file_in],
                  outputs=[out_table, csv_out, traps_md, cid_dd, state, summary])
    cid_dd.change(explain, inputs=[cid_dd, state], outputs=[explain_md])


if __name__ == "__main__":
    demo.launch()
