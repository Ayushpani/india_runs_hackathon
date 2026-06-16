from src.consistency import evaluate_consistency, is_honeypot

def test_evaluate_consistency_pass():
    features = {'honeypot_score': 1.2}
    multiplier = evaluate_consistency(features)
    assert multiplier == 1.0

def test_evaluate_consistency_fail():
    features = {'honeypot_score': 6.5}
    multiplier = evaluate_consistency(features)
    assert multiplier == 0.0


def _cand(yoe, role_months, skills=None):
    return {
        'profile': {'years_of_experience': yoe},
        'career_history': [{'duration_months': m} for m in role_months],
        'skills': skills or [],
    }


def test_honeypot_experience_mismatch():
    # Faked yoe (16.2) vs ~8.2y of actual history -> impossible.
    assert is_honeypot(_cand(16.2, [40, 30, 28])) is True


def test_honeypot_expert_skills_zero_months():
    skills = [{'proficiency': 'expert', 'duration_months': 0} for _ in range(3)]
    assert is_honeypot(_cand(5.0, [30, 30], skills)) is True


def test_legit_candidate_not_flagged():
    # yoe roughly matches summed history, no impossible skills.
    skills = [{'proficiency': 'expert', 'duration_months': 40}]
    assert is_honeypot(_cand(6.0, [14, 16, 27, 13], skills)) is False
