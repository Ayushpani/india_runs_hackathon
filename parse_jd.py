"""
Build the structured rubric from the job description.

The rubric is hand-authored: every item, weight, and anti-signal was derived by
careful reading of job_description.docx, not by automated extraction. This is
deliberate — the JD is a single, fixed document, and a hand-built rubric lets us
encode nuances (e.g. the distinction between "production retrieval" and "knows
what retrieval is") that a generic extractor would flatten.

Automated rubric extraction is listed as future work in the README; for a
single-role challenge with one JD, human judgment is the more defensible choice.
"""

import json
import os


def build_rubric():
    """Return the structured rubric for the Senior AI Engineer role.

    Each item maps directly to a requirement or red flag stated in the JD:
      - must_haves:   the JD's explicit hard requirements, weighted by emphasis
      - nice_to_haves: the JD's "bonus" or "preferred" items
      - anti_signals:  the JD's explicit rejections (consulting-only, etc.)
      - seniority:     the JD's stated experience band
      - logistics:     location, work-mode, and notice-period constraints
      - behavioral_priors: engagement thresholds derived from the redrob_signals doc
    """
    return {
        "role_title": "Senior AI Engineer \u2014 Founding Team",
        "seniority": {
            "ideal_years_min": 5,
            "ideal_years_max": 9,
            "applied_ml_years_min": 4,
            "hard_floor": 2,
        },
        "must_haves": [
            {"id": "retrieval_prod", "text": "shipped embedding-based retrieval to production, handling drift and index refresh", "weight": 1.0},
            {"id": "vector_db_prod", "text": "production experience with a vector database (Pinecone, Weaviate, Qdrant, Milvus, FAISS)", "weight": 0.9},
            {"id": "ranking_systems", "text": "built ranking or recommendation systems at a product company", "weight": 1.0},
            {"id": "evaluation", "text": "evaluation frameworks: NDCG, MRR, MAP, offline-online correlation, A/B tests", "weight": 0.8},
            {"id": "strong_python", "text": "strong production Python", "weight": 0.6},
        ],
        "nice_to_haves": [
            {"id": "llm_finetune", "text": "LLM fine-tuning (LoRA/SFT)", "weight": 0.4},
            {"id": "ltr", "text": "learning-to-rank", "weight": 0.4},
            {"id": "hrtech", "text": "HR-tech or recruiting domain exposure", "weight": 0.3},
            {"id": "distsys", "text": "distributed systems", "weight": 0.3},
        ],
        "anti_signals": [
            {
                "id": "consulting_only",
                "text": "entire career at IT-services/consulting firms with no product-company experience",
                "penalty": 0.55,
                "evidence_terms": [
                    "TCS", "Tata Consultancy", "Infosys", "Wipro", "Accenture",
                    "Cognizant", "Capgemini", "HCL", "Tech Mahindra",
                    "Mphasis", "Mindtree", "LTIMindtree", "L&T Infotech",
                    "Hexaware", "Cyient", "Persistent Systems", "Zensar",
                    "Genpact", "EXL", "WNS",
                ],
            },
            {"id": "title_chaser", "text": "switches jobs roughly every 1.5 years with no depth", "penalty": 0.35},
            {"id": "llm_wrapper_only", "text": "only recent LangChain/LLM-wrapper demos, no pre-LLM ML systems", "penalty": 0.45},
            {"id": "cv_speech_only", "text": "pure computer-vision/speech/robotics with no NLP/IR", "penalty": 0.4},
            {"id": "research_only", "text": "pure research/academic with no production deployment", "penalty": 0.4},
        ],
        "logistics": {
            "locations": ["Pune", "Noida"],
            "relocation_ok_from": "tier_1",
            "work_mode": ["hybrid", "onsite"],
            "notice_period_pref_days": 30,
            "notice_period_penalty_above_days": 60,
        },
        "behavioral_priors": {
            "inactive_after_days": 90,
            "low_response_rate_below": 0.20,
            "value_github_for_role": True,
        },
    }


def main():
    rubric = build_rubric()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rubric.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(rubric, f, indent=2)

    print(f"Wrote rubric.json ({len(rubric['must_haves'])} must-haves, "
          f"{len(rubric['anti_signals'])} anti-signals).")


if __name__ == "__main__":
    main()
