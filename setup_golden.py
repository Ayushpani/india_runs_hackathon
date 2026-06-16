import json
import os

sample_path = 'c:/Users/Ayush/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/sample_candidates.json'
with open(sample_path, 'r', encoding='utf-8') as f:
    sample_cands = json.load(f)

golden_set = {}
for c in sample_cands[:50]:
    golden_set[c['candidate_id']] = {
        "relevance_tier": 0,  # TODO: HAND-LABEL (0-5)
        "current_title": c.get('profile', {}).get('current_title', ''),
        "years_of_experience": c.get('profile', {}).get('years_of_experience', 0),
        "headline": c.get('profile', {}).get('headline', '')
    }

out_path = 'c:/Users/Ayush/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/redrob-ranker/eval/golden_set.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(golden_set, f, indent=2)

print("Created eval/golden_set.json with 50 candidates.")
