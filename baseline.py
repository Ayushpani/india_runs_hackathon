import json
import csv
from rank_bm25 import BM25Okapi

# 1. Load job description keywords
query = "Senior AI Engineer retrieval embedding vector database Pinecone Qdrant NLP ranking recommendation NDCG MAP Python"
tokenized_query = query.lower().split()

# 2. Load candidates
print("Loading candidates...")
candidates = []
with open('../candidates.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            candidates.append(json.loads(line))

print(f"Loaded {len(candidates)} candidates.")

# 3. Prepare corpus
print("Preparing corpus for BM25...")
tokenized_corpus = []
for c in candidates:
    text_parts = []
    profile = c.get('profile', {})
    text_parts.append(profile.get('current_title', ''))
    text_parts.append(profile.get('summary', ''))
    
    for skill in c.get('skills', []):
        text_parts.append(skill.get('name', ''))
        
    for job in c.get('career_history', []):
        text_parts.append(job.get('title', ''))
        text_parts.append(job.get('description', ''))
        
    text = " ".join(filter(None, text_parts))
    tokenized_corpus.append(text.lower().split())

# 4. Rank
print("Scoring with BM25...")
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(tokenized_query)

# 5. Top 100
scored_candidates = []
for i, score in enumerate(scores):
    scored_candidates.append((score, candidates[i]['candidate_id'], i))

# Sort by score descending, then candidate_id ascending
scored_candidates.sort(key=lambda x: (-x[0], x[1]))
top_100 = scored_candidates[:100]

# 6. Write submission
print("Writing submission.csv...")
with open('submission.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['candidate_id', 'rank', 'score', 'reasoning'])
    for rank_idx, (score, cid, original_idx) in enumerate(top_100):
        rank = rank_idx + 1
        reasoning = f"Baseline BM25 score of {score:.4f} against JD keywords."
        writer.writerow([cid, rank, f"{score:.4f}", reasoning])

print("Done!")
