import json
import csv
import math
import sys

def dcg_at_k(r, k):
    r = r[:k]
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(r))

def ndcg_at_k(r, k):
    dcg = dcg_at_k(r, k)
    ideal_r = sorted(r, reverse=True)
    idcg = dcg_at_k(ideal_r, k)
    if not idcg:
        return 0.0
    return dcg / idcg

def average_precision(r, rel_threshold=3):
    """
    Precision at each relevant rank, averaged over total number of relevant documents.
    relevance_threshold: what tier counts as 'relevant' (e.g. tier 3+)
    """
    relevant_ranks = []
    for idx, rel in enumerate(r):
        if rel >= rel_threshold:
            relevant_ranks.append(idx + 1)
            
    if not relevant_ranks:
        return 0.0
        
    precisions = []
    for i, rank in enumerate(relevant_ranks):
        precisions.append((i + 1) / rank)
        
    # We divide by the total number of relevant items in the subset
    return sum(precisions) / len(relevant_ranks)

def p_at_k(r, k, rel_threshold=3):
    r = r[:k]
    relevant_count = sum(1 for rel in r if rel >= rel_threshold)
    return relevant_count / k

def evaluate_submission(submission_csv, golden_set_json):
    with open(golden_set_json, 'r', encoding='utf-8') as f:
        golden = json.load(f)
        
    ranked_ids = []
    with open(submission_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ranked_ids.append(row['candidate_id'])
            
    # Extract relevances for only those candidates present in the golden set
    # Note: To properly evaluate NDCG over the golden set, we should ideally rank ALL golden set candidates
    # But for now, we evaluate the ordering of the golden candidates that appeared in the ranking.
    # A standard way is to map the ranking to the golden set.
    
    # Let's filter the ranking to only contain golden set items to see how well they are ordered
    golden_ranking = []
    for cid in ranked_ids:
        if cid in golden:
            golden_ranking.append(golden[cid]['relevance_tier'])
            
    # If the ranker missed some golden items, they are appended at the end with their true relevance
    # (they are effectively ranked lowest)
    ranked_set = set(ranked_ids)
    missed_golden = [cid for cid in golden if cid not in ranked_set]
    for cid in missed_golden:
        golden_ranking.append(golden[cid]['relevance_tier'])
        
    if not golden_ranking:
        print("No candidates from the golden set were ranked!")
        return

    ndcg_10 = ndcg_at_k(golden_ranking, 10)
    ndcg_50 = ndcg_at_k(golden_ranking, 50)
    map_score = average_precision(golden_ranking, rel_threshold=3)
    p_10 = p_at_k(golden_ranking, 10, rel_threshold=3)
    
    composite = 0.50 * ndcg_10 + 0.30 * ndcg_50 + 0.15 * map_score + 0.05 * p_10
    
    print(f"--- Evaluation against Golden Set ({len(golden)} items) ---")
    print(f"NDCG@10: {ndcg_10:.4f}")
    print(f"NDCG@50: {ndcg_50:.4f}")
    print(f"MAP:     {map_score:.4f}")
    print(f"P@10:    {p_10:.4f}")
    print(f"--------------------------")
    print(f"Composite: {composite:.4f}")

    # Recall of known-good candidates. The metrics above re-rank only the golden
    # items and append missed ones at the end, so they are *recall-blind*: a
    # strong candidate buried outside the top-100 does not lower them. This block
    # measures recall directly -- the fraction of labelled strong/relevant
    # candidates that actually reach the submitted top-K.
    positions = {cid: i + 1 for i, cid in enumerate(ranked_ids)}
    strong = [cid for cid, v in golden.items() if v.get('relevance_tier', 0) >= 4]
    relevant = [cid for cid, v in golden.items() if v.get('relevance_tier', 0) >= 3]
    print("--------------------------")
    print("Recall of labelled candidates (direct, recall-sensitive):")
    for label, ids in [("STRONG  (tier>=4)", strong), ("RELEVANT(tier>=3)", relevant)]:
        if not ids:
            continue
        cells = []
        for k in (10, 50, 100):
            hit = sum(1 for cid in ids if positions.get(cid, 10 ** 9) <= k)
            cells.append(f"@{k}: {hit}/{len(ids)} ({100 * hit / len(ids):.0f}%)")
        print(f"  {label}  " + "   ".join(cells))

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python golden_eval.py <submission_csv> <golden_set_json>")
    else:
        evaluate_submission(sys.argv[1], sys.argv[2])
