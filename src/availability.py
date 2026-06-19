from datetime import datetime

def evaluate_availability(candidate, features, rubric):
    """
    Layer 5: Availability multiplier.
    Returns a float multiplier between 0.1 and 1.5.
    Calculates behavioral fit, recency decay, response rates, and logistics constraints.
    """
    signals = candidate.get('redrob_signals', {})
    
    # 1. Recency Decay
    # Current date is assumed to be 2026-06-15
    ref_date = datetime(2026, 6, 15)
    last_active_str = signals.get('last_active_date', '2026-06-15')
    try:
        last_active = datetime.strptime(last_active_str, '%Y-%m-%d')
        days_since_active = (ref_date - last_active).days
    except Exception:
        days_since_active = 0
        
    priors = rubric.get('behavioral_priors', {})
    inactive_threshold = priors.get('inactive_after_days', 90)
    
    if days_since_active <= 30:
        recency_factor = 1.0
    elif days_since_active <= inactive_threshold:
        # Linear decay between 30 and inactive_threshold days down to 0.7
        pct = (days_since_active - 30) / (inactive_threshold - 30)
        recency_factor = 1.0 - pct * 0.3
    else:
        # Severe penalty for extremely inactive profiles
        recency_factor = max(0.3, 0.7 - ((days_since_active - inactive_threshold) / 100.0) * 0.3)
        
    # 2. Response Rate
    # low_response_rate_below: e.g. 0.20
    low_rr_threshold = priors.get('low_response_rate_below', 0.20)
    rr = signals.get('recruiter_response_rate', 0.0)
    if rr >= 0.8:
        rr_factor = 1.05
    elif rr < low_rr_threshold:
        # Scale down response rate factor
        rr_factor = max(0.4, 0.4 + (rr / low_rr_threshold) * 0.4)
    else:
        # Linear between low threshold and 0.8
        pct = (rr - low_rr_threshold) / (0.8 - low_rr_threshold)
        rr_factor = 0.8 + pct * 0.2
        
    # 3. Open To Work
    otw = signals.get('open_to_work_flag', False)
    otw_factor = 1.05 if otw else 0.95
    
    # 4. Interview Completion Rate
    icr = signals.get('interview_completion_rate', 1.0)
    if icr < 0.5:
        icr_factor = max(0.5, 0.5 + icr)
    else:
        icr_factor = 1.0
        
    # 5. Saved by Recruiters 30d
    saved = signals.get('saved_by_recruiters_30d', 0)
    saved_factor = 1.0 + min(0.10, saved * 0.02)
    
    # 6. Logistics (Notice Period and Work Mode / Relocation)
    logistics = rubric.get('logistics', {})
    notice_pref = logistics.get('notice_period_pref_days', 30)
    notice_penalty_above = logistics.get('notice_period_penalty_above_days', 60)
    notice_days = signals.get('notice_period_days', 0)
    
    logistics_factor = 1.0
    if notice_days > notice_penalty_above:
        # Over notice period penalty threshold
        over_days = notice_days - notice_penalty_above
        logistics_factor *= max(0.5, 1.0 - (over_days / 100.0) * 0.3)
    elif notice_days <= notice_pref:
        logistics_factor *= 1.02
        
    # Relocation & Work Mode Check
    pref_mode = signals.get('preferred_work_mode', 'flexible')
    allowed_modes = logistics.get('work_mode', ['hybrid', 'onsite'])
    willing_relocate = signals.get('willing_to_relocate', False)
    
    # If candidate prefers remote but the job does not allow it
    if pref_mode == 'remote' and 'remote' not in allowed_modes:
        if not willing_relocate:
            logistics_factor *= 0.7  # Strong penalty for preferring remote and not willing to relocate
            
    # Combine all factors multiplicatively
    availability_multiplier = (
        recency_factor * 
        rr_factor * 
        otw_factor * 
        icr_factor * 
        saved_factor * 
        logistics_factor
    )
    
    # Availability should modulate, not dominate: a strong-fit candidate must not be
    # buried by a logistics signal. Compress deviations from neutral and floor the
    # penalty so the layer nudges the score rather than halving it.
    compressed = 1.0 + (availability_multiplier - 1.0) * 0.5
    return float(max(0.75, min(1.15, compressed)))
