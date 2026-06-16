from datetime import datetime

# Reference "today" for recency phrasing (matches the availability layer).
REF_DATE = datetime(2026, 6, 15)

# Rubric-relevant technologies we are willing to name explicitly in reasoning.
# Naming a skill is only done when it is actually present on the profile, so the
# reasoning can never reference a skill the candidate does not list.
_TECH_VOCAB = {
    'pinecone', 'weaviate', 'qdrant', 'milvus', 'faiss', 'pgvector', 'elasticsearch',
    'opensearch', 'bm25', 'learning to rank', 'information retrieval', 'embeddings',
    'semantic search', 'rag', 'recommendation systems', 'sentence transformers',
    'vector search', 'haystack', 'llamaindex', 'pytorch', 'tensorflow', 'xgboost',
    'lightgbm', 'mlflow', 'transformers', 'hugging face transformers',
}


def _fmt_years(y):
    return f"{y:.0f}y" if abs(y - round(y)) < 0.1 else f"{y:.1f}y"


def generate_reasoning(candidate, features, rubric, must_have_base, final_score, rank=None):
    """
    Build a 1-2 sentence, fact-grounded justification for a ranked candidate.

    Every clause is derived from values actually present in the candidate record
    (career history, skills, signals) or in the precomputed features, so the
    reasoning cannot hallucinate. Content varies candidate-to-candidate because
    it is assembled from each candidate's own salient facts, and the tone tracks
    the rank: top picks read as confident, lower picks read as hedged. Honest
    concerns are surfaced at every rank.
    """
    profile = candidate.get('profile', {})
    skills = candidate.get('skills', []) or []
    history = candidate.get('career_history', []) or []
    signals = candidate.get('redrob_signals', {})
    rank = rank or 100

    try:
        years = float(profile.get('years_of_experience') or 0)
    except (TypeError, ValueError):
        years = 0.0
    title = profile.get('current_title') or 'engineer'

    text = " ".join((j.get('title', '') + " " + j.get('description', '')) for j in history).lower()
    skill_text = " ".join((s.get('name', '') or '').lower() for s in skills)
    corpus = text + " " + skill_text

    # --- What this candidate demonstrably brings (capabilities) ---
    caps = []
    if any(t in corpus for t in ('ranking', 'recommend', 'learning-to-rank', 'learning to rank', 'relevance', 'recsys')):
        caps.append('ranking and recommendation systems')
    if any(t in corpus for t in ('retrieval', 'vector', 'faiss', 'pinecone', 'weaviate', 'qdrant', 'milvus', 'semantic search', 'embedding', 'rag')):
        caps.append('embedding-based retrieval')
    if any(t in corpus for t in ('ndcg', 'mrr', 'offline-online', 'offline/online', 'a/b', 'relevance labeling', 'evaluation framework')):
        caps.append('ranking evaluation')
    if not caps and any(t in corpus for t in ('nlp', 'bert', 'transformer', 'language model', 'llm', 'classification', 'sentiment')):
        caps.append('applied NLP')
    has_core = any(c in ('ranking and recommendation systems', 'embedding-based retrieval') for c in caps)
    # Comma-join avoids an awkward double "and" when a capability phrase already
    # contains one (e.g. "ranking and recommendation systems, embedding-based retrieval").
    caps_join = ", ".join(caps[:2]) if caps else 'applied machine learning'

    prod = features.get('production_signal_count', 0) or 0
    verb = 'has shipped' if prod >= 2 else ('has built' if prod >= 1 else 'has worked on')

    # --- Specific, real technologies to name (prefer advanced/expert) ---
    named = []
    for s in sorted(skills, key=lambda s: 0 if s.get('proficiency') in ('expert', 'advanced') else 1):
        nm = s.get('name', '') or ''
        if nm.lower() in _TECH_VOCAB and nm not in named:
            named.append(nm)
        if len(named) >= 2:
            break
    tech_clause = f" ({', '.join(named)})" if named else ""

    # --- Product companies actually on the profile (exclude consulting firms) ---
    consult_terms = []
    for a in rubric.get('anti_signals', []):
        if a.get('id') == 'consulting_only':
            consult_terms = [t.lower() for t in a.get('evidence_terms', [])]
    product_cos = []
    for j in history:
        co = (j.get('company', '') or '').strip()
        if co and not any(ct in co.lower() for ct in consult_terms) and co not in product_cos:
            product_cos.append(co)
        if len(product_cos) >= 2:
            break
    at_companies = ""
    if product_cos:
        at_companies = " at " + (product_cos[0] if len(product_cos) == 1 else f"{product_cos[0]} and {product_cos[1]}")

    # --- Signals and recency ---
    rr = signals.get('recruiter_response_rate', 0) or 0
    notice = signals.get('notice_period_days', 0) or 0
    otw = bool(signals.get('open_to_work_flag'))
    gh = signals.get('github_activity_score', -1)
    try:
        last_active = datetime.strptime(signals.get('last_active_date', '2026-06-15'), '%Y-%m-%d')
        days_inactive = (REF_DATE - last_active).days
    except (TypeError, ValueError):
        days_inactive = 0

    positives = []
    if rr >= 0.7:
        positives.append(f"{rr:.0%} recruiter response")
    if otw:
        positives.append("open to work")
    if isinstance(gh, (int, float)) and gh >= 30:
        positives.append(f"active GitHub ({gh:.0f})")
    if days_inactive <= 30:
        positives.append("recently active")

    # --- Honest concerns (surfaced at every rank) ---
    concerns = []
    avg_tenure = features.get('avg_tenure_months', 0) or 0
    if len(history) >= 2 and 0 < avg_tenure < 18 and prod == 0:
        concerns.append(f"short average tenure ({avg_tenure:.0f}m)")
    if history and consult_terms and all(any(ct in (j.get('company', '') or '').lower() for ct in consult_terms) for j in history):
        concerns.append("career entirely at IT-services firms")
    if notice > 60:
        concerns.append(f"long notice period ({notice}d)")
    if rr < 0.3:
        concerns.append(f"low recruiter response ({rr:.0%})")
    if days_inactive > 90:
        concerns.append(f"inactive ~{days_inactive // 30}m")
    if 0 < years < 5:
        concerns.append(f"earlier-career ({_fmt_years(years)} vs the 5-9y target)")

    # --- JD connection, strength tied to both evidence and rank ---
    if rank <= 15 and has_core and product_cos:
        jd_tie = "Directly matches the JD's ranking and retrieval focus."
    elif rank <= 50 and has_core:
        jd_tie = "A solid fit for the JD's ranking/retrieval priorities."
    elif has_core:
        jd_tie = "Adjacent to the JD's ranking/retrieval focus."
    else:
        jd_tie = "A relevant applied-ML background for the role."

    yrs = _fmt_years(years)

    # --- Sentence 1: rotate structure so rows don't share scaffolding ---
    variant = rank % 3
    if variant == 0:
        s1 = f"{yrs} {title} who {verb} {caps_join}{tech_clause}{at_companies}."
    elif variant == 1:
        lead = caps_join[0].upper() + caps_join[1:]
        s1 = f"{lead} background ({yrs} as {title}){at_companies}{tech_clause}."
    else:
        s1 = f"{title} with {yrs} of experience; {verb} {caps_join}{at_companies}{tech_clause}."

    # --- Build the rest as discrete, tagged clauses. Length is controlled by
    #     dropping the most expendable clause (engagement), never by cutting mid
    #     sentence and never by dropping the rank-appropriate caveat/hedge. ---
    avail = ", ".join(positives[:2]) if positives else f"{rr:.0%} response, {notice}d notice"
    engaged = f"Engaged: {avail}."
    if rank <= 50:
        display = [s1, jd_tie, engaged]
        if concerns:
            label = "Minor caveat:" if rank <= 15 else "Note:"
            n = 1 if rank <= 15 else 2
            display.append(f"{label} {'; '.join(concerns[:n])}.")
        expendable = engaged   # drop engagement first if over length
    else:
        hedge = concerns[0] if concerns else "below the core matches on overall fit"
        display = [s1, jd_tie, f"A lower-confidence pick: {hedge}."]
        expendable = jd_tie    # keep the hedge; drop the JD tie if over length

    if len(" ".join(display)) > 290 and expendable in display:
        display.remove(expendable)
    return " ".join(display).strip()
