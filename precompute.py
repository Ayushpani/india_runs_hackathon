import json
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import torch
import os

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def precompute(subsample=False, candidates_path=None,
               model_name='sentence-transformers/all-MiniLM-L6-v2', out_dir=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if candidates_path is None:
        candidates_path = os.path.join(script_dir, '..', 'candidates.jsonl')
    artifacts_dir = out_dir if out_dir else os.path.join(script_dir, 'artifacts')
    try:
        os.makedirs(artifacts_dir, exist_ok=True)
    except PermissionError:
        if not os.path.isdir(artifacts_dir):
            raise

    import torch
    torch.set_num_threads(os.cpu_count() or 4)

    print(f"Loading Transformers model: {model_name}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    def get_embeddings(texts, batch_size=128):
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            encoded_input = tokenizer(batch_texts, padding=True, truncation=True, return_tensors='pt', max_length=512)
            with torch.no_grad():
                model_output = model(**encoded_input)
            batch_emb = mean_pooling(model_output, encoded_input['attention_mask']).numpy()
            all_embeddings.append(batch_emb)
            if (i // batch_size) % 10 == 0:
                print(f"Processed {i}/{len(texts)} embeddings...", flush=True)
        return np.vstack(all_embeddings)
    
    print("Loading rubric...", flush=True)
    with open(os.path.join(script_dir, 'rubric.json'), 'r', encoding='utf-8') as f:
        rubric = json.load(f)
        
    print("Embedding rubric items...", flush=True)
    rubric_items = rubric.get('must_haves', []) + rubric.get('nice_to_haves', [])
    rubric_texts = [item['text'] for item in rubric_items]
    rubric_embeddings = get_embeddings(rubric_texts, batch_size=32)
    
    rubric_data = {
        'ids': [item['id'] for item in rubric_items],
        'embeddings': rubric_embeddings
    }
    np.save(os.path.join(artifacts_dir, 'rubric_embeddings.npy'), rubric_data, allow_pickle=True)
    
    # Memory-lean loading: keep raw JSON *lines* (strings), not 100K parsed dicts.
    # Each record is parsed one-at-a-time in the loop below and then discarded, and
    # the original line is reused as the stored raw_json (no re-serialization). This
    # keeps peak RAM well under the 16GB budget on the full 100K pool.
    print(f"Loading candidates from {candidates_path}...", flush=True)
    lines = []
    with open(candidates_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)

    if subsample:
        print("Using smart subsample: first 50 + random 5000 candidates...", flush=True)
        import random
        random.seed(42)
        first_50 = lines[:50]
        remaining = lines[50:]
        sampled = random.sample(remaining, min(5000, len(remaining)))
        lines = first_50 + sampled


    candidate_career_texts = []
    profile_texts = []
    role_texts = []        # one entry per (candidate, role) for role-level evidence
    role_owner = []        # candidate index that each role text belongs to
    feature_rows = []

    prod_phrases = ["shipped to production", "served", "qps", "rolled out", "in production", "deployed to", "at scale"]

    print("Extracting features and texts...", flush=True)
    for ci, line in enumerate(lines):
        c = json.loads(line)
        cid = c['candidate_id']
        profile = c.get('profile', {})
        history = c.get('career_history', [])
        skills = c.get('skills', [])
        signals = c.get('redrob_signals', {})

        # 0. Profile text for coherence (title + headline + summary), mirrors coherence.py
        profile_texts.append(" ".join(filter(None, [
            profile.get('current_title', ''), profile.get('headline', ''), profile.get('summary', '')])))

        # 1. Career text (for coherence) + per-role texts (for role-level evidence).
        #    Averaging the whole career into one vector dilutes a single strong role,
        #    so we also embed each role separately and later take the best role match
        #    per rubric item.
        hist_texts = []
        production_signal_count = 0
        total_duration = 0
        for job in history:
            desc = job.get('description', '')
            role_text = (job.get('title', '') + " " + desc).strip()
            hist_texts.append(job.get('title', '') + " " + desc)
            role_texts.append(role_text if role_text else job.get('title', '') or 'role')
            role_owner.append(ci)
            total_duration += job.get('duration_months', 0)

            desc_lower = desc.lower()
            for p in prod_phrases:
                if p in desc_lower:
                    production_signal_count += 1

        career_text = " ".join(hist_texts)
        candidate_career_texts.append(career_text)

        # 2. (BM25 corpus removed -- rank.py uses dense retrieval only; the index was
        #     dead weight in precompute time and memory.)

        # 3. Features
        years_exp = profile.get('years_of_experience', 0)
        exp_sum_mismatch = abs((total_duration / 12) - years_exp)
        
        skill_duration_imp = 0
        for s in skills:
            if s.get('proficiency') in ['advanced', 'expert'] and s.get('duration_months', 0) == 0:
                skill_duration_imp += 1
                
        honeypot_score = exp_sum_mismatch * 0.5 + skill_duration_imp
        
        avg_tenure = total_duration / len(history) if history else 0
        
        # Determine if consulting only
        is_consulting_only = 0
        product_company_signal = 0
        # Dummy heuristic: if size > 10000 it might be consulting, etc. 
        # But for now we just look at company names against rubric anti-signals
        # We will do that at rank time, so we just export raw names or flags
        
        feature_rows.append({
            'candidate_id': cid,
            'honeypot_score': honeypot_score,
            'production_signal_count': production_signal_count,
            'avg_tenure_months': avg_tenure,
            'career_span_years': total_duration / 12,
            # Pass through signals
            'recruiter_response_rate': signals.get('recruiter_response_rate', 0),
            'github_activity_score': signals.get('github_activity_score', -1),
            'notice_period_days': signals.get('notice_period_days', 0),
            'last_active_date': signals.get('last_active_date', '2020-01-01'),
            # Full record so rank.py needs no raw JSONL access (Layers 4/5 + reasoning
            # walk the full career_history / skills / signals arrays). Reuse the
            # original line (a reference shared with `lines`) -- no re-serialization.
            'raw_json': line,
        })

    def _row_normalize(a):
        n = np.linalg.norm(a, axis=1, keepdims=True)
        return np.divide(a, n, out=np.zeros_like(a), where=n > 1e-9)

    N = len(feature_rows)

    print("Embedding career text (for coherence)...", flush=True)
    candidate_embeddings = get_embeddings(candidate_career_texts, batch_size=128)
    candidate_career_texts = None  # free

    # Coherence is a property of the profile, not the JD -> precompute it here so the
    # transformer never runs at rank time. Store raw cosine; rank.py maps it to a
    # multiplier (so the mapping can be retuned without re-embedding).
    print("Embedding profile text (for coherence)...", flush=True)
    profile_embeddings = get_embeddings(profile_texts, batch_size=128)
    profile_texts = None  # free
    coherence_sim = np.sum(_row_normalize(candidate_embeddings) * _row_normalize(profile_embeddings), axis=1)
    candidate_embeddings = None  # free (no longer needed at rank time)
    profile_embeddings = None

    # Role-level rubric matching: embed every role, then for each candidate take the
    # BEST role match against each rubric item. This is what fixes the dilution that
    # buries strong candidates whose single relevant role is averaged away.
    print(f"Embedding {len(role_texts)} individual roles for role-level evidence...", flush=True)
    role_embeddings = _row_normalize(get_embeddings(role_texts, batch_size=128))
    role_texts = None  # free
    rubric_n = _row_normalize(rubric_embeddings)          # (num_rubric_items, dim)
    role_sims = role_embeddings @ rubric_n.T              # (num_roles, num_rubric_items)
    role_embeddings = None
    rubric_sims = np.full((N, role_sims.shape[1]), -1.0, dtype=np.float32)
    np.maximum.at(rubric_sims, np.asarray(role_owner), role_sims)  # best role per item
    role_sims = None

    print("Saving precomputed features...", flush=True)
    df = pd.DataFrame(feature_rows)
    df['coherence_sim'] = coherence_sim
    # Per-candidate best-role similarity to each rubric item, ordered as
    # rubric.json must_haves + nice_to_haves (== rubric_embeddings ids order).
    df['rubric_sims'] = list(rubric_sims)
    df.to_parquet(os.path.join(artifacts_dir, 'precomputed_features.parquet'))

    print("Precomputation complete.", flush=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--subsample', action='store_true')
    parser.add_argument('--candidates', default=None,
                        help="Path to candidates.jsonl (defaults to ../candidates.jsonl)")
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2',
                        help="HuggingFace embedding model id")
    parser.add_argument('--out-dir', default=None,
                        help="Artifacts output directory (defaults to ./artifacts)")
    args = parser.parse_args()
    precompute(subsample=args.subsample, candidates_path=args.candidates,
               model_name=args.model, out_dir=args.out_dir)
