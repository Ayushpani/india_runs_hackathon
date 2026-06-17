from src.antisignals import evaluate_antisignals

RUBRIC = {
    "anti_signals": [
        {"id": "title_chaser", "text": "switches jobs every 1.5 years with no depth", "penalty": 0.35},
        {"id": "consulting_only", "text": "all consulting", "penalty": 0.55,
         "evidence_terms": ["TCS", "Infosys", "Wipro"]},
        {"id": "research_only", "text": "pure research, no production", "penalty": 0.40},
    ]
}


def _cand_desc(description):
    return {"career_history": [{"company": "ProductCo", "title": "ML Engineer",
                                "description": description}], "skills": []}


def test_research_only_not_triggered_by_internal_substring():
    # 'internal' must NOT match the 'intern' research term (the substring bug).
    cand = _cand_desc("Built a ranking pipeline for an internal recruiter-facing product")
    m = evaluate_antisignals(cand, {"production_signal_count": 0}, RUBRIC, evidence_score=0.5)
    assert m == 1.0, f"'internal' should not trigger research_only, got {m}"


def test_research_only_fires_on_genuine_research():
    cand = _cand_desc("Research intern; published a paper on arxiv, no production deployment")
    m = evaluate_antisignals(cand, {"production_signal_count": 0}, RUBRIC, evidence_score=0.5)
    assert m < 1.0, f"genuine research-only profile should be penalized, got {m}"


def _cand(companies):
    # Product-company history so consulting_only never fires in these tests.
    return {"career_history": [{"company": c, "title": "ML Engineer", "description": "built ranking models"} for c in companies],
            "skills": []}


def test_shallow_job_hopper_is_penalized():
    # Short tenures + no production depth + weak evidence => genuine title-chaser.
    cand = _cand(["StartupA", "StartupB", "StartupC", "StartupD"])
    features = {"avg_tenure_months": 11.0, "production_signal_count": 0}
    m = evaluate_antisignals(cand, features, RUBRIC, evidence_score=0.2)
    assert m < 0.8, f"shallow hopper should be penalized, got {m}"


def test_deep_engineer_with_shortish_tenure_is_not_penalized():
    # The CAND_31 case: ~17.5m avg tenure but real production + strong evidence.
    cand = _cand(["Swiggy", "Mad Street Den", "Uber", "Zomato"])
    features = {"avg_tenure_months": 17.5, "production_signal_count": 3}
    m = evaluate_antisignals(cand, features, RUBRIC, evidence_score=0.7)
    assert m > 0.98, f"deep engineer must not be cut by the hopper rule, got {m}"


def test_normal_tenure_has_no_penalty():
    cand = _cand(["ProductCo", "ProductCo2"])
    features = {"avg_tenure_months": 30.0, "production_signal_count": 0}
    m = evaluate_antisignals(cand, features, RUBRIC, evidence_score=0.1)
    assert m == 1.0, f"normal tenure should not be penalized, got {m}"


def test_severity_is_graduated_not_a_cliff():
    # Just under the 18m line should be far milder than deep hopping at 9m.
    cand = _cand(["A", "B"])
    near = evaluate_antisignals(cand, {"avg_tenure_months": 17.0, "production_signal_count": 0}, RUBRIC, 0.1)
    deep = evaluate_antisignals(cand, {"avg_tenure_months": 9.0, "production_signal_count": 0}, RUBRIC, 0.1)
    assert near > deep, "penalty should ramp with how short tenure is"
    assert near > 0.93, f"17m with no depth should be only mildly penalized, got {near}"
