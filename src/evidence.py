import numpy as np

def evaluate_evidence(candidate_idx, candidate_embeddings, rubric_embeddings_data, rubric, features):
    """
    Layer 2: Evidence vs must-haves and nice-to-haves.
    Computes a base fit score using cosine similarities of career history embeddings 
    against rubric must-have and nice-to-have embeddings, plus bonuses.
    """
    cand_emb = candidate_embeddings[candidate_idx]
    
    # Normalize candidate embedding if it is not already
    cand_norm = np.linalg.norm(cand_emb)
    if cand_norm > 1e-9:
        cand_emb = cand_emb / cand_norm
        
    rubric_ids = rubric_embeddings_data['ids']
    rubric_embs = rubric_embeddings_data['embeddings']
    
    # Map item_id -> normalized embedding
    emb_dict = {}
    for idx, rid in enumerate(rubric_ids):
        emb = rubric_embs[idx]
        emb_norm = np.linalg.norm(emb)
        if emb_norm > 1e-9:
            emb = emb / emb_norm
        emb_dict[rid] = emb
        
    must_haves = rubric.get('must_haves', [])
    nice_to_haves = rubric.get('nice_to_haves', [])
    
    # Threshold below which we assume no semantic match (cosine similarity background noise)
    SIM_THRESHOLD = 0.35
    
    # 1. Must-Haves
    must_have_weighted_score = 0.0
    must_have_total_weight = 0.0
    
    for item in must_haves:
        item_id = item['id']
        weight = item.get('weight', 1.0)
        must_have_total_weight += weight
        
        if item_id in emb_dict:
            # Cosine similarity
            sim = float(np.dot(cand_emb, emb_dict[item_id]))
            # Rescale similarity to map values below threshold to 0
            score = max(0.0, (sim - SIM_THRESHOLD) / (1.0 - SIM_THRESHOLD))
            must_have_weighted_score += score * weight
            
    must_have_base = (must_have_weighted_score / must_have_total_weight) if must_have_total_weight > 0 else 0.0
    
    # 2. Nice-to-Haves
    nice_to_have_weighted_score = 0.0
    nice_to_have_total_weight = 0.0
    
    for item in nice_to_haves:
        item_id = item['id']
        weight = item.get('weight', 1.0)
        nice_to_have_total_weight += weight
        
        if item_id in emb_dict:
            sim = float(np.dot(cand_emb, emb_dict[item_id]))
            score = max(0.0, (sim - SIM_THRESHOLD) / (1.0 - SIM_THRESHOLD))
            nice_to_have_weighted_score += score * weight
            
    nice_have_base = (nice_to_have_weighted_score / nice_to_have_total_weight) if nice_to_have_total_weight > 0 else 0.0
    
    # Nice to have bonus is max 15% of must-have base
    nice_bonus = nice_have_base * 0.15
    
    # 3. Production signal count bonus
    prod_count = features.get('production_signal_count', 0)
    prod_bonus = min(0.08, prod_count * 0.02)  # Max 8% bonus
    
    # 4. Evaluation bonus (if matching evaluation-related queries)
    # E.g. check if candidates' experience has offline/online evaluation signals
    eval_bonus = 0.0
    if features.get('production_signal_count', 0) > 0 and must_have_base > 0.4:
        # A small bonus for having both production experience and high must-have fit
        eval_bonus = 0.02
        
    base_score = must_have_base + nice_bonus + prod_bonus + eval_bonus
    
    return float(base_score)
