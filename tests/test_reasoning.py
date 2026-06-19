from src.reasoning import generate_reasoning

RUBRIC = {
    "anti_signals": [
        {"id": "consulting_only", "penalty": 0.55,
         "evidence_terms": ["TCS", "Infosys", "Wipro", "Cognizant"]},
    ]
}


def _cand(title, yoe, company, desc, skills, signals):
    return {
        "profile": {"current_title": title, "headline": "", "summary": "",
                    "years_of_experience": yoe},
        "career_history": [{"company": company, "title": title, "description": desc,
                            "duration_months": 30}],
        "skills": skills,
        "redrob_signals": signals,
    }


STRONG = _cand(
    "Recommendation Systems Engineer", 7.0, "Swiggy",
    "shipped learning-to-rank models, ranking, offline-online evaluation in production",
    [{"name": "Pinecone", "proficiency": "expert", "duration_months": 60}],
    {"recruiter_response_rate": 0.91, "open_to_work_flag": True,
     "notice_period_days": 30, "last_active_date": "2026-06-10", "github_activity_score": 40},
)
WEAK = _cand(
    "Data Scientist", 4.0, "upGrad",
    "recommendation-style features, collaborative filtering in production",
    [{"name": "Elasticsearch", "proficiency": "advanced", "duration_months": 30}],
    {"recruiter_response_rate": 0.5, "open_to_work_flag": False,
     "notice_period_days": 120, "last_active_date": "2026-05-01", "github_activity_score": -1},
)
FEAT_STRONG = {"production_signal_count": 2, "avg_tenure_months": 30, "coherence_sim": 0.6}
FEAT_WEAK = {"production_signal_count": 0, "avg_tenure_months": 30, "coherence_sim": 0.45}


def test_reasoning_varies_between_candidates():
    a = generate_reasoning(STRONG, FEAT_STRONG, RUBRIC, 0.8, 0.05, rank=1)
    b = generate_reasoning(WEAK, FEAT_WEAK, RUBRIC, 0.4, 0.02, rank=2)
    assert a != b


_HEDGES = ("lower-confidence pick", "included with reservations", "a borderline call")


def test_tone_tracks_rank():
    top = generate_reasoning(STRONG, FEAT_STRONG, RUBRIC, 0.8, 0.05, rank=1)
    bottom = generate_reasoning(STRONG, FEAT_STRONG, RUBRIC, 0.8, 0.01, rank=95)
    assert not any(h in top.lower() for h in _HEDGES)       # confident at top, never hedged
    assert any(h in bottom.lower() for h in _HEDGES)        # hedged at bottom


def test_names_real_tech_only():
    # Pinecone is on the profile and should be named; Weaviate is not present
    # and must never appear (grounding / no hallucination).
    r = generate_reasoning(STRONG, FEAT_STRONG, RUBRIC, 0.8, 0.05, rank=1)
    assert "Pinecone" in r
    assert "Weaviate" not in r


def test_surfaces_honest_concern():
    # 120-day notice is an honest concern that must be surfaced.
    r = generate_reasoning(WEAK, FEAT_WEAK, RUBRIC, 0.4, 0.02, rank=30)
    assert "120" in r
