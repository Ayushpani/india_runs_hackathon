import argparse
import json
import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

# Import our custom ranker layers
from src.consistency import evaluate_consistency, is_honeypot
from src.evidence import evaluate_evidence
from src.coherence import coherence_multiplier
from src.antisignals import evaluate_antisignals
from src.availability import evaluate_availability
from src.reasoning import generate_reasoning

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
    
    # 1. Load Rubric
    print("Loading rubric...", flush=True)
    with open(args.rubric, 'r', encoding='utf-8') as f:
        rubric = json.load(f)
        
    # 2. Load Precomputed Artifacts
    print("Loading precomputed artifacts...", flush=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    artifacts_dir = os.path.join(script_dir, 'artifacts')
    if not os.path.exists(os.path.join(artifacts_dir, 'precomputed_features.parquet')):
        raise FileNotFoundError(f"Precomputed features parquet file missing at {artifacts_dir}! Please run precompute.py first.")
        
    df_features = pd.read_parquet(os.path.join(artifacts_dir, 'precomputed_features.parquet'))

    # Role-level rubric similarities are precomputed (rubric_sims column): for each
    # candidate, the best matching role against each rubric item, ordered as
    # rubric.json must_haves + nice_to_haves. No embeddings or model are loaded at
    # rank time -- retrieval and evidence are pure array lookups over this matrix.
    sims_matrix = np.asarray(df_features['rubric_sims'].tolist(), dtype=np.float32)
    rubric_items = rubric.get('must_haves', []) + rubric.get('nice_to_haves', [])
    id_to_col = {it['id']: i for i, it in enumerate(rubric_items)}

    # No transformer at rank time: coherence is precomputed (coherence_sim column)
    # and full profiles come from the raw_json column, so we never read candidates.jsonl.
    raw_by_id = dict(zip(df_features['candidate_id'].tolist(), df_features['raw_json'].tolist()))

    # Numeric feature records for fast row-by-row retrieval (raw_json excluded to
    # keep these per-row dicts small at 100K scale).
    features_list = df_features.drop(columns=['raw_json']).to_dict('records')
    features_by_id = {f['candidate_id']: f for f in features_list}
    
    # 3. Vectorized scoring of all 100,000 candidates to select top subset
    print("Vectorized candidate retrieval...", flush=True)
    num_candidates = len(df_features)

    # Get Layer 1 Consistency Gate (multiplier)
    consistency_multipliers = np.ones(num_candidates)
    for idx, row in enumerate(features_list):
        consistency_multipliers[idx] = evaluate_consistency(row)
        
    # Layer 2 retrieval: weighted best-role match against the must-haves.
    must_haves = rubric.get('must_haves', [])
    mh_cols = [id_to_col[it['id']] for it in must_haves if it['id'] in id_to_col]
    mh_weights = np.array([it.get('weight', 1.0) for it in must_haves if it['id'] in id_to_col])
    mh_total = mh_weights.sum()

    SIM_THRESHOLD = args.sim_threshold
    mh_sims = sims_matrix[:, mh_cols]                                   # (N, M) best-role sims
    scores = np.maximum(0.0, (mh_sims - SIM_THRESHOLD) / (1.0 - SIM_THRESHOLD))
    must_have_scores = (scores @ mh_weights / mh_total) if mh_total > 0 else np.zeros(num_candidates)

    # Combined base score
    base_scores = consistency_multipliers * must_have_scores
    
    # Filter to top candidates (e.g. top 2500)
    top_k_retrieve = min(2500, num_candidates)
    top_indices = np.argsort(base_scores)[-top_k_retrieve:][::-1]
    
    retrieved_candidate_ids = set(df_features.iloc[top_indices]['candidate_id'])

    # 4. Materialize full profiles only for the retrieved subset (from raw_json;
    #    no raw JSONL file is read at rank time).
    print(f"Materializing full profiles for top {top_k_retrieve} candidate subset...", flush=True)
    candidate_profiles = {cid: json.loads(raw_by_id[cid]) for cid in retrieved_candidate_ids}

    # 5. Detailed Layer 2-5 scoring on the retrieved subset
    print("Executing scoring layers (Consistency, Evidence, Coherence, Anti-signals, Availability)...", flush=True)
    scored_candidates = []
    
    for rank_idx, cand_idx in enumerate(top_indices):
        cid = df_features.iloc[cand_idx]['candidate_id']
        cand = candidate_profiles.get(cid)
        if not cand:
            continue
            
        features = features_by_id[cid]
        
        # Layer 1 multiplier
        l1_multiplier = consistency_multipliers[cand_idx]
        if l1_multiplier == 0.0:
            continue

        # Layer 1b: profile-level honeypot gate (catches the impossible profiles
        # that slip under the aggregate honeypot_score, e.g. a faked
        # years_of_experience contradicting the actual history).
        if is_honeypot(cand):
            continue

        # Layer 2: Evidence fit score (best-role must/nice matches + bonuses)
        l2_score = evaluate_evidence(sims_matrix[cand_idx], rubric, id_to_col, features, sim_threshold=args.sim_threshold)
        
        # Layer 3: Coherence (precomputed cosine -> multiplier; no model at rank time)
        l3_multiplier = coherence_multiplier(features.get('coherence_sim'))
        
        # Layer 4: Anti-signal penalties (evidence fit passed as a depth signal)
        l4_multiplier = evaluate_antisignals(cand, features, rubric, evidence_score=l2_score)
        
        # Layer 5: Availability multiplier
        l5_multiplier = evaluate_availability(cand, features, rubric)
        
        # Final Score Formula
        # (evidence_match + nice_bonus) * coherence_score * anti_signal_penalties * availability_multiplier
        final_score = l2_score * l3_multiplier * l4_multiplier * l5_multiplier
        
        scored_candidates.append({
            'candidate_id': cid,
            'score': final_score,
            'must_have_base': l2_score,
            'candidate_obj': cand,
            'features': features,
            'sims_row': sims_matrix[cand_idx],
        })
        
    # Sort candidates by score descending, tie-break by candidate_id ascending
    scored_candidates.sort(key=lambda x: (-x['score'], x['candidate_id']))
    
    # 6. Generate reasoning for the top 100
    print("Generating reasoning for top 100 candidates...", flush=True)
    top_100 = scored_candidates[:100]
    
    rows = []
    for rank, item in enumerate(top_100, 1):
        cid = item['candidate_id']
        score = item['score']
        cand = item['candidate_obj']
        features = item['features']
        
        reasoning = generate_reasoning(cand, features, rubric, item['must_have_base'], score,
                                        rank=rank, sims_row=item['sims_row'], id_to_col=id_to_col)
        
        rows.append({
            'candidate_id': cid,
            'rank': rank,
            'score': score,
            'reasoning': reasoning
        })
        
    # Safety net: if fewer than 100 candidates survived the gates (effectively
    # impossible given ~2,500 are retrieved, but the submission must always be
    # exactly 100 valid rows), back-fill from the global retrieval ranking using
    # real candidate IDs from the pool. A fabricated ID would fail Stage-3
    # validation, which requires every candidate_id to exist in candidates.jsonl.
    if len(rows) < 100:
        chosen = {r['candidate_id'] for r in rows}
        last_score = rows[-1]['score'] if rows else 0.0
        global_order = np.argsort(base_scores)[::-1]
        for idx in global_order:
            if len(rows) >= 100:
                break
            cid = df_features.iloc[idx]['candidate_id']
            if cid in chosen:
                continue
            chosen.add(cid)
            # Strictly decreasing score keeps the submission monotone and tie-free.
            last_score -= 1e-9
            rows.append({
                'candidate_id': cid,
                'rank': len(rows) + 1,
                'score': last_score,
                'reasoning': "Included to complete the top 100; ranked on retrieval score, below the fully-scored candidates.",
            })
        
    # 7. Save Submission
    print(f"Saving submission to {args.out}...", flush=True)
    df_out = pd.DataFrame(rows)
    df_out.to_csv(args.out, index=False)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"Ranking pipeline complete in {duration:.2f} seconds.", flush=True)

if __name__ == "__main__":
    main()
