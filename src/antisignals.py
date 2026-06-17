import re


def _has_term(text, terms):
    """Whole-word term match. Substring matching is unsafe here: 'intern' would
    match 'internal', 'paper' would match 'newspaper', etc., which caused the
    research-only and other anti-signals to fire on strong candidates."""
    return any(re.search(r'\b' + re.escape(t) + r'\b', text) for t in terms)


def evaluate_antisignals(candidate, features, rubric, evidence_score=0.0):
    """
    Layer 4: Rubric-driven anti-signal penalties.
    Returns a float penalty multiplier (e.g. 1.0 if no penalties,
    or a product of (1 - penalty) for each triggered anti-signal).

    `evidence_score` is the Layer-2 must-have/evidence fit (0..~1.2). It is used
    as a depth signal so that genuinely strong candidates are not punished by
    blunt anti-signals (e.g. the job-hopper rule must not fire on a deep
    engineer who happens to have short-ish tenures at fast-moving product cos).
    """
    history = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    
    # Load anti-signals from rubric
    anti_signals = rubric.get('anti_signals', [])
    anti_dict = {item['id']: item for item in anti_signals}
    
    penalty_multiplier = 1.0
    
    # 1. Consulting Only
    if 'consulting_only' in anti_dict:
        config = anti_dict['consulting_only']
        evidence_terms = config.get('evidence_terms', [])
        penalty = config.get('penalty', 0.55)
        
        if history and evidence_terms:
            consulting_count = 0
            for job in history:
                company = job.get('company', '').lower()
                # Check if company name matches any consulting evidence term
                if any(term.lower() in company for term in evidence_terms):
                    consulting_count += 1
            
            # If all jobs are at consulting companies, apply penalty
            if consulting_count == len(history):
                penalty_multiplier *= (1.0 - penalty)
                
    # 2. Title Chaser (Job Hopper)
    # The JD penalises people who "switch jobs roughly every 1.5 years with no
    # depth" -- the operative phrase is "with no depth". A flat tenure cliff is
    # wrong: a 6y applied-ML engineer with ~17.5m avg tenure across 4 product
    # companies is a healthy career, not a title-chaser. So we (a) ramp the
    # penalty in gradually below 18m instead of a cliff, and (b) attenuate it by
    # depth (production signals + evidence fit). A real title-chaser has short
    # tenures AND thin evidence; depth rescues the strong candidate automatically.
    if 'title_chaser' in anti_dict:
        config = anti_dict['title_chaser']
        penalty = config.get('penalty', 0.35)
        avg_tenure = features.get('avg_tenure_months', 0.0)

        if len(history) >= 2 and 0 < avg_tenure < 18.0:
            # Severity: 0 at 18m, ramping to full by 12m (the rubric's ~1.5y line
            # down to ~1y). Near the boundary the penalty is intentionally tiny.
            severity = min(1.0, (18.0 - avg_tenure) / 6.0)

            # Depth attenuation in [0,1]; strong depth cancels most of the penalty.
            prod_count = features.get('production_signal_count', 0)
            depth = min(1.0, prod_count / 2.0) * 0.6
            depth += min(1.0, max(0.0, (evidence_score - 0.3) / 0.4)) * 0.6
            depth = min(1.0, depth)

            effective = penalty * severity * (1.0 - depth)
            penalty_multiplier *= (1.0 - effective)
            
    # Combine career description text for text-based anti-signals
    desc_text = " ".join([job.get('description', '').lower() + " " + job.get('title', '').lower() for job in history])
    
    # 3. LLM Wrapper Only
    if 'llm_wrapper_only' in anti_dict:
        config = anti_dict['llm_wrapper_only']
        penalty = config.get('penalty', 0.45)
        
        wrapper_terms = ["langchain", "llamaindex", "llama-index", "openai api", "gpt api", "prompt engineering", "wrapper"]
        core_ml_terms = ["pytorch", "tensorflow", "scikit-learn", "xgboost", "random forest", "regression", "neural network", "classification", "deep learning", "nlp", "information retrieval", "bm25", "search engine", "embedding", "recommendation"]
        
        has_wrapper = _has_term(desc_text, wrapper_terms)
        has_core_ml = _has_term(desc_text, core_ml_terms)
        
        if has_wrapper and not has_core_ml:
            penalty_multiplier *= (1.0 - penalty)
            
    # 4. CV/Speech Only
    if 'cv_speech_only' in anti_dict:
        config = anti_dict['cv_speech_only']
        penalty = config.get('penalty', 0.40)
        
        cv_speech_terms = ["cnn", "yolo", "opencv", "computer vision", "image segmentation", "object detection", "asr", "whisper", "speech-to-text", "audio classification"]
        nlp_ir_terms = ["nlp", "information retrieval", "retrieval", "vector database", "pinecone", "weaviate", "milvus", "elasticsearch", "bm25", "bert", "transformer", "text classification"]
        
        has_cv_speech = _has_term(desc_text, cv_speech_terms)
        has_nlp_ir = _has_term(desc_text, nlp_ir_terms)
        
        if has_cv_speech and not has_nlp_ir:
            penalty_multiplier *= (1.0 - penalty)
            
    # 5. Research Only
    if 'research_only' in anti_dict:
        config = anti_dict['research_only']
        penalty = config.get('penalty', 0.40)
        
        research_terms = ["researcher", "research intern", "publication", "paper", "dataset creation", "arxiv", "phd thesis"]
        has_research = _has_term(desc_text, research_terms)
        prod_count = features.get('production_signal_count', 0)
        
        if has_research and prod_count == 0:
            penalty_multiplier *= (1.0 - penalty)
            
    return float(penalty_multiplier)
