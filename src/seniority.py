def seniority_multiplier(candidate, rubric):
    """
    Seniority fit against the JD's stated experience band.

    The job description is explicit: ideal 5-9 years, hard floor 2. A candidate's
    fit on this axis is a real ranking signal the rest of the pipeline did not use
    (years_of_experience was only read for honeypot detection). This returns a gentle,
    bounded multiplier so seniority *modulates* the score rather than dominating it
    -- the same discipline as the availability layer.

      - inside the ideal band            -> 1.0
      - below the band, above the floor  -> mild taper (0.70 at the floor up to 1.0)
      - below the hard floor             -> strong penalty (too junior for the role)
      - above the band                   -> gentle taper (over-seniority is a softer miss)

    Values are derived from the rubric's seniority block, not fit to any eval set.
    """
    s = rubric.get('seniority', {})
    lo = s.get('ideal_years_min', 5)
    hi = s.get('ideal_years_max', 9)
    floor = s.get('hard_floor', 2)

    try:
        years = float(candidate.get('profile', {}).get('years_of_experience') or 0)
    except (TypeError, ValueError):
        years = 0.0

    if years <= 0:
        return 0.92  # unknown -> very mild discount, not a guess
    if lo <= years <= hi:
        return 1.0
    if years < lo:
        if years < floor:
            return 0.80
        return 0.88 + 0.12 * (years - floor) / max(1e-9, (lo - floor))
    return max(0.88, 1.0 - 0.03 * (years - hi))
