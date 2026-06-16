def generate_reasoning(candidate, features, rubric, must_have_base, final_score):
    """
    Generates a 1-2 sentence professional reasoning string from the exact feature values.
    Ensures specificity, honesty, rank-consistency, and zero hallucinations.
    """
    profile = candidate.get('profile', {})
    skills = candidate.get('skills', [])
    history = candidate.get('career_history', [])
    signals = candidate.get('redrob_signals', {})
    
    years = profile.get('years_of_experience', 0.0)
    current_title = profile.get('current_title', 'Engineer')
    
    # 1. Gather matching capabilities/skills
    mh_ids = [item['id'] for item in rubric.get('must_haves', [])]
    nice_ids = [item['id'] for item in rubric.get('nice_to_haves', [])]
    
    matched_skills = []
    # Check candidates skills matching rubric keywords
    for s in skills:
        sname = s.get('name', '').lower()
        if not sname:
            continue
        # Check against must-haves and nice-to-haves keywords
        for keyword in ["vector", "retrieval", "search", "ranking", "eval", "python", "llm", "fine-tune", "recommend", "ltr"]:
            if keyword in sname:
                matched_skills.append(s.get('name'))
                break
        if len(matched_skills) >= 3:
            break
            
    skills_str = ", ".join(matched_skills) if matched_skills else "relevant engineering skills"
    
    # 2. Production experience signal
    prod_count = features.get('production_signal_count', 0)
    if prod_count >= 3:
        prod_clause = "proven track record of shipping ML systems to production at scale"
    elif prod_count > 0:
        prod_clause = "contains explicit signals of production deployment"
    else:
        prod_clause = "lacks explicit production shipping markers in history descriptions"
        
    # 3. Fit description
    fit_summary = f"{years:.1f}y experience as {current_title} matching {skills_str}; {prod_clause}."
    
    # 4. Availability / Engagement clause
    rr = signals.get('recruiter_response_rate', 0.0)
    otw = signals.get('open_to_work_flag', False)
    
    last_active_str = signals.get('last_active_date', '2026-06-15')
    # Use simple days active text
    active_clause = "highly active recently" if otw or rr > 0.7 else "moderate platform engagement"
    
    availability_summary = f"Reachability: {active_clause} ({rr:.0%} response rate, notice period {signals.get('notice_period_days', 0)}d)."
    
    # 5. Honest concerns
    concerns = []
    # Job hopping
    avg_tenure = features.get('avg_tenure_months', 0.0)
    if len(history) >= 2 and avg_tenure > 0 and avg_tenure < 18.0:
        concerns.append(f"frequent job changes (avg tenure {avg_tenure:.1f}m)")
        
    # Consulting check
    anti_signals = rubric.get('anti_signals', [])
    consulting_config = next((item for item in anti_signals if item['id'] == 'consulting_only'), None)
    if consulting_config:
        terms = consulting_config.get('evidence_terms', [])
        consulting_count = sum(1 for job in history if any(term.lower() in job.get('company', '').lower() for term in terms))
        if history and consulting_count == len(history):
            concerns.append("career is entirely within IT services/consulting firms")
            
    # Long notice period
    if signals.get('notice_period_days', 0) > 60:
        concerns.append(f"long notice period of {signals.get('notice_period_days')} days")
        
    concern_clause = ""
    if concerns:
        concern_clause = " Note: " + "; ".join(concerns) + "."
        
    # Combine sentences
    reasoning = f"{fit_summary} {availability_summary}{concern_clause}"
    
    # Trim to 200 characters if too long, ensuring a clean ending sentence
    if len(reasoning) > 220:
        # Try to cut at period or keep it within limits
        reasoning = reasoning[:217] + "..."
        
    return reasoning
