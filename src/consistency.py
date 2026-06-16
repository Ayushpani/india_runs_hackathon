def evaluate_consistency(features):
    """
    Layer 1: Self-consistency gate (honeypot check) over precomputed features.
    Returns a float multiplier (0.0 if failed/honeypot, 1.0 if passed).
    """
    honeypot_score = features.get('honeypot_score', 0)
    if honeypot_score >= 5.0:
        return 0.0
    return 1.0


def is_honeypot(candidate):
    """
    Profile-level honeypot detector, applied to the retrieved subset (where the
    full record is available). Catches the "subtly impossible" planted profiles
    that slip under the aggregate honeypot_score gate.

    Two signals, each calibrated against the full-pool base rate (~0.02-0.05% of
    candidates, consistent with the spec's ~80 honeypots in 100K):

      1. years_of_experience contradicts the actual career history by >=3y. The
         planted profiles carry a fake `years_of_experience` while the summary
         text and the sum of role durations agree with each other (e.g. summary
         "8.3 years" + 8.2y of roles, but yoe field = 16.2).
      2. >=3 skills marked advanced/expert with 0 months of usage (impossible).
    """
    profile = candidate.get('profile', {})
    history = candidate.get('career_history', [])
    skills = candidate.get('skills', [])

    total_months = sum(j.get('duration_months', 0) for j in history)
    yoe = profile.get('years_of_experience', 0) or 0
    exp_mismatch = abs(total_months / 12.0 - yoe)
    if exp_mismatch >= 3.0:
        return True

    expert_zero = sum(1 for s in skills
                      if s.get('proficiency') in ('advanced', 'expert')
                      and s.get('duration_months', 0) == 0)
    if expert_zero >= 3:
        return True

    return False
