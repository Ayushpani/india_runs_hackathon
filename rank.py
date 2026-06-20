import argparse
import json
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Import our custom ranker layers
from src.consistency import evaluate_consistency, is_honeypot
from src.evidence import evaluate_evidence
from src.coherence import coherence_multiplier
from src.antisignals import evaluate_antisignals
from src.availability import evaluate_availability
from src.seniority import seniority_multiplier
from src.reasoning import generate_reasoning


def _load_profiles(candidates_path, wanted_ids):
    """Stream candidates.jsonl and parse only the records we actually scored (the
    retrieved shortlist), keeping peak memory to that subset rather than the full pool.
    The full records are needed by Layers 4/5 and the reasoning; they are not stored in
    the feature parquet (which keeps the committed artifact small and reproducible)."""
    profiles = {}
    wanted = set(wanted_ids)
    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = rec.get('candidate_id')
            if cid in wanted:
                profiles[cid] = rec
                if len(profiles) == len(wanted):
                    break
    return profiles


def rank_from_features(df_features, rubric, candidates_path, sim_threshold=0.30, top_n=100,
                       retrieve_k=2500, backfill=True, with_layers=False):
    """Core ranking, decoupled from file I/O so both the CLI and the hosted sandbox
    run the exact same code path.

    Takes the precomputed feature table (rubric_sims + coherence_sim + numeric features)
    and the path to candidates.jsonl (used to load full records for the shortlist only),
    and returns ``{'rows': [...], 'dropped': [...]}``:

      - rows:    the ranked top-N, each with candidate_id, rank, score, reasoning,
                 and (when with_layers) the L1-L5 component breakdown.
      - dropped: candidates removed by the consistency / honeypot gates, with the
                 reason -- this is what the sandbox surfaces as the trap demo.

    With the CLI defaults (top_n=100, backfill=True) the output is identical to the
    previous implementation.
    """
    # Role-level rubric similarities (rubric_sims): for each candidate, the best
    # matching role against each rubric item, ordered as must_haves + nice_to_haves.
    sims_matrix = np.asarray(df_features['rubric_sims'].tolist(), dtype=np.float32)
    rubric_items = rubric.get('must_haves', []) + rubric.get('nice_to_haves', [])
    id_to_col = {it['id']: i for i, it in enumerate(rubric_items)}

    features_list = df_features.to_dict('records')
    features_by_id = {f['candidate_id']: f for f in features_list}
    num_candidates = len(df_features)

    # Layer 1 consistency gate (vectorised over the whole pool).
    consistency_multipliers = np.ones(num_candidates)
    for idx, row in enumerate(features_list):
        consistency_multipliers[idx] = evaluate_consistency(row)

    # Layer 2 retrieval: weighted best-role match against the must-haves.
    must_haves = rubric.get('must_haves', [])
    mh_cols = [id_to_col[it['id']] for it in must_haves if it['id'] in id_to_col]
    mh_weights = np.array([it.get('weight', 1.0) for it in must_haves if it['id'] in id_to_col])
    mh_total = mh_weights.sum()
    mh_sims = sims_matrix[:, mh_cols]
    scores = np.maximum(0.0, (mh_sims - sim_threshold) / (1.0 - sim_threshold))
    must_have_scores = (scores @ mh_weights / mh_total) if mh_total > 0 else np.zeros(num_candidates)
    base_scores = consistency_multipliers * must_have_scores

    # Retrieve the top subset for detailed scoring.
    top_k_retrieve = min(retrieve_k, num_candidates)
    top_indices = np.argsort(base_scores)[-top_k_retrieve:][::-1]
    retrieved_candidate_ids = set(df_features.iloc[top_indices]['candidate_id'])
    candidate_profiles = _load_profiles(candidates_path, retrieved_candidate_ids)

    # Detailed Layer 2-5 scoring on the retrieved subset.
    scored_candidates = []
    dropped = []
    for cand_idx in top_indices:
        cid = df_features.iloc[cand_idx]['candidate_id']
        cand = candidate_profiles.get(cid)
        if not cand:
            continue
        features = features_by_id[cid]

        if consistency_multipliers[cand_idx] == 0.0:
            dropped.append({'candidate_id': cid,
                            'reason': 'consistency / honeypot gate (impossible aggregate profile)'})
            continue
        if is_honeypot(cand):
            dropped.append({'candidate_id': cid,
                            'reason': 'profile-level honeypot (stated experience contradicts history, '
                                      'or impossible expert-with-zero-months skills)'})
            continue

        l2_score = evaluate_evidence(sims_matrix[cand_idx], rubric, id_to_col, features, sim_threshold=sim_threshold)
        l3_multiplier = coherence_multiplier(features.get('coherence_sim'))
        l4_multiplier = evaluate_antisignals(cand, features, rubric, evidence_score=l2_score)
        l5_multiplier = evaluate_availability(cand, features, rubric)
        l6_multiplier = seniority_multiplier(cand, rubric)
        final_score = l2_score * l3_multiplier * l4_multiplier * l5_multiplier * l6_multiplier

        entry = {
            'candidate_id': cid,
            'score': final_score,
            'must_have_base': l2_score,
            'candidate_obj': cand,
            'features': features,
            'sims_row': sims_matrix[cand_idx],
        }
        if with_layers:
            entry['layers'] = {
                'L1_consistency': float(consistency_multipliers[cand_idx]),
                'L2_evidence': float(l2_score),
                'L3_coherence': float(l3_multiplier),
                'L4_antisignals': float(l4_multiplier),
                'L5_availability': float(l5_multiplier),
                'L6_seniority': float(l6_multiplier),
            }
        scored_candidates.append(entry)

    scored_candidates.sort(key=lambda x: (-x['score'], x['candidate_id']))
    top = scored_candidates[:top_n]

    rows = []
    for rank, item in enumerate(top, 1):
        reasoning = generate_reasoning(item['candidate_obj'], item['features'], rubric,
                                       item['must_have_base'], item['score'],
                                       rank=rank, sims_row=item['sims_row'], id_to_col=id_to_col)
        row = {'candidate_id': item['candidate_id'], 'rank': rank,
               'score': item['score'], 'reasoning': reasoning}
        if with_layers:
            row['layers'] = item['layers']
        rows.append(row)

    # Safety net for the real submission: guarantee exactly top_n rows using real IDs
    # from the pool (a fabricated ID would fail Stage-3 validation). Disabled for the
    # sandbox, where we honestly show only the candidates that survived scoring.
    if backfill and len(rows) < top_n:
        chosen = {r['candidate_id'] for r in rows}
        last_score = rows[-1]['score'] if rows else 0.0
        for idx in np.argsort(base_scores)[::-1]:
            if len(rows) >= top_n:
                break
            cid = df_features.iloc[idx]['candidate_id']
            if cid in chosen:
                continue
            chosen.add(cid)
            last_score -= 1e-9
            rows.append({
                'candidate_id': cid,
                'rank': len(rows) + 1,
                'score': last_score,
                'reasoning': "Included to complete the top 100; ranked on retrieval score, "
                             "below the fully-scored candidates.",
            })

    return {'rows': rows, 'dropped': dropped}


def parse_args():
    parser = argparse.ArgumentParser(description="Redrob Rubric-Driven Skeptical Ranker (RDSR)")
    parser.add_argument("--candidates", default="../candidates.jsonl", help="Path to candidates.jsonl")
    parser.add_argument("--rubric", default="rubric.json", help="Path to rubric.json")
    parser.add_argument("--out", default="submission.csv", help="Path to write submission.csv")
    parser.add_argument("--sim-threshold", type=float, default=0.30,
                        help="Similarity floor for must-have/evidence matching (0.30 tuned for role-level sims)")
    return parser.parse_args()


def main():
    args = parse_args()

    start_time = datetime.now()
    print(f"Starting RDSR ranking pipeline at {start_time.isoformat()}...", flush=True)

    print("Loading rubric...", flush=True)
    with open(args.rubric, 'r', encoding='utf-8') as f:
        rubric = json.load(f)

    print("Loading precomputed artifacts...", flush=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    artifacts_dir = os.path.join(script_dir, 'artifacts')
    parquet_path = os.path.join(artifacts_dir, 'precomputed_features.parquet')
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Precomputed features parquet file missing at {artifacts_dir}! "
                                f"Please run precompute.py first.")
    df_features = pd.read_parquet(parquet_path)

    print("Ranking (retrieve -> 5-layer scoring -> reasoning)...", flush=True)
    result = rank_from_features(df_features, rubric, args.candidates,
                                sim_threshold=args.sim_threshold, top_n=100, backfill=True)
    rows = result['rows']

    print(f"Saving submission to {args.out}...", flush=True)
    df_out = pd.DataFrame([{k: r[k] for k in ('candidate_id', 'rank', 'score', 'reasoning')} for r in rows])
    df_out.to_csv(args.out, index=False)

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"Ranking pipeline complete in {duration:.2f} seconds.", flush=True)


if __name__ == "__main__":
    main()
