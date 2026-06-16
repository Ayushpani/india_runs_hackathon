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

def precompute(subsample=False, candidates_path=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if candidates_path is None:
        candidates_path = os.path.join(script_dir, '..', 'candidates.jsonl')
    artifacts_dir = os.path.join(script_dir, 'artifacts')
    try:
        os.makedirs(artifacts_dir, exist_ok=True)
    except PermissionError:
        if not os.path.isdir(artifacts_dir):
            raise
    
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    
    print("Loading Transformers model...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    model = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    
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
    feature_rows = []

    prod_phrases = ["shipped to production", "served", "qps", "rolled out", "in production", "deployed to", "at scale"]

    print("Extracting features and texts...", flush=True)
    for line in lines:
        c = json.loads(line)
        cid = c['candidate_id']
        profile = c.get('profile', {})
        history = c.get('career_history', [])
        skills = c.get('skills', [])
        signals = c.get('redrob_signals', {})

        # 0. Profile text for coherence (title + headline + summary), mirrors coherence.py
        profile_texts.append(" ".join(filter(None, [
            profile.get('current_title', ''), profile.get('headline', ''), profile.get('summary', '')])))

        # 1. Career text for embedding
        hist_texts = []
        production_signal_count = 0
        total_duration = 0
        for job in history:
            desc = job.get('description', '')
            hist_texts.append(job.get('title', '') + " " + desc)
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

    print("Embedding candidates (this may take a few minutes)...", flush=True)
    candidate_embeddings = get_embeddings(candidate_career_texts, batch_size=128)
    np.save(os.path.join(artifacts_dir, 'candidate_embeddings.npy'), candidate_embeddings)
    candidate_career_texts = None  # free

    # Coherence is a property of the profile, not the JD -> precompute it here so the
    # transformer never runs at rank time. Store raw cosine; rank.py maps it to a
    # multiplier (so the mapping can be retuned without re-embedding).
    print("Embedding profile text for coherence...", flush=True)
    profile_embeddings = get_embeddings(profile_texts, batch_size=128)
    profile_texts = None  # free

    def _row_normalize(a):
        n = np.linalg.norm(a, axis=1, keepdims=True)
        return np.divide(a, n, out=np.zeros_like(a), where=n > 1e-9)

    ce = _row_normalize(candidate_embeddings)
    pe = _row_normalize(profile_embeddings)
    coherence_sim = np.sum(ce * pe, axis=1)
    profile_embeddings = None  # free

    print("Saving precomputed features...", flush=True)
    df = pd.DataFrame(feature_rows)
    df['coherence_sim'] = coherence_sim
    df.to_parquet(os.path.join(artifacts_dir, 'precomputed_features.parquet'))

    print("Precomputation complete.", flush=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--subsample', action='store_true')
    parser.add_argument('--candidates', default=None,
                        help="Path to candidates.jsonl (defaults to ../candidates.jsonl)")
    args = parser.parse_args()
    precompute(subsample=args.subsample, candidates_path=args.candidates)
