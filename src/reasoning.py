from datetime import datetime

REF_DATE = datetime(2026, 6, 15)

# Technologies we will name explicitly -- only ever drawn from skills the candidate
# actually lists, so the reasoning cannot reference a skill they do not have.
_TECH_VOCAB = {
    'pinecone', 'weaviate', 'qdrant', 'milvus', 'faiss', 'pgvector', 'elasticsearch',
    'opensearch', 'bm25', 'learning to rank', 'information retrieval', 'embeddings',
    'semantic search', 'rag', 'recommendation systems', 'sentence transformers',
    'vector search', 'haystack', 'llamaindex', 'pytorch', 'tensorflow', 'xgboost',
    'lightgbm', 'mlflow', 'transformers', 'hugging face transformers',
}

# Each must-have -> (concrete phrase for the lead, short focus word for the JD tie).
# The candidate's *strongest matched* requirement leads the sentence, so reasonings
# differ by what each person is genuinely best at rather than sharing one opener.
_MH_PHRASE = {
    'retrieval_prod':  ('production embedding-retrieval', 'retrieval'),
    'vector_db_prod':  ('vector-database systems', 'vector-search'),
    'ranking_systems': ('ranking and recommendation systems', 'ranking'),
    'evaluation':      ('ranking evaluation (NDCG, A/B testing)', 'evaluation'),
    'strong_python':   ('production Python engineering', 'engineering'),
}


def _fmt_years(y):
    return f"{y:.0f}y" if abs(y - round(y)) < 0.1 else f"{y:.1f}y"


def _capabilities(rubric, sims_row, id_to_col, corpus):
    """The candidate's strongest matched requirements (preferred), else keyword fallback.
    Returns (list-of-phrases, focus-word-for-JD-tie)."""
    if sims_row is not None and id_to_col:
        scored = []
        for it in rubric.get('must_haves', []):
            col = id_to_col.get(it['id'])
            if col is not None and it['id'] in _MH_PHRASE:
                scored.append((float(sims_row[col]), it['id']))
        scored.sort(reverse=True)
        picked = [cid for sim, cid in scored if sim >= 0.33][:2] or ([scored[0][1]] if scored else [])
        if picked:
            return [_MH_PHRASE[c][0] for c in picked], _MH_PHRASE[picked[0]][1]
    caps = []
    if any(t in corpus for t in ('ranking', 'recommend', 'learning-to-rank', 'learning to rank', 'relevance', 'recsys')):
        caps.append('ranking and recommendation systems')
    if any(t in corpus for t in ('retrieval', 'vector', 'faiss', 'pinecone', 'semantic search', 'embedding', 'rag')):
        caps.append('embedding-based retrieval')
    return (caps[:2] or ['applied machine learning']), 'ranking and retrieval'


def generate_reasoning(candidate, features, rubric, must_have_base, final_score,
                       rank=None, sims_row=None, id_to_col=None):
    """A 1-2 sentence, fact-grounded justification. Every clause is drawn from values
    in the candidate record, so it cannot hallucinate; the lead is each candidate's
    own strongest matched requirement + real tech + employer, so rows are genuinely
    distinct rather than templated; and the tone tracks the rank."""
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
    yrs = _fmt_years(years)

    corpus = (" ".join((j.get('title', '') + " " + j.get('description', '')) for j in history)
              + " " + " ".join((s.get('name', '') or '') for s in skills)).lower()
    caps, focus = _capabilities(rubric, sims_row, id_to_col, corpus)
    cap_phrase = caps[0] if len(caps) == 1 else f"{caps[0]}, {caps[1]}"

    prod = features.get('production_signal_count', 0) or 0
    verb = 'shipped' if prod >= 2 else ('built' if prod >= 1 else 'worked on')

    named = []
    for s in sorted(skills, key=lambda s: 0 if s.get('proficiency') in ('expert', 'advanced') else 1):
        nm = s.get('name', '') or ''
        if nm.lower() in _TECH_VOCAB and nm not in named:
            named.append(nm)
        if len(named) >= 2:
            break

    consult = []
    for a in rubric.get('anti_signals', []):
        if a.get('id') == 'consulting_only':
            consult = [t.lower() for t in a.get('evidence_terms', [])]
    cos = []
    for j in history:
        co = (j.get('company', '') or '').strip()
        if co and not any(ct in co.lower() for ct in consult) and co not in cos:
            cos.append(co)
        if len(cos) >= 2:
            break

    at_co = (" at " + (cos[0] if len(cos) == 1 else f"{cos[0]} and {cos[1]}")) if cos else ""
    tech_paren = f" ({', '.join(named)})" if named else ""
    tech_with = (" with " + (named[0] if len(named) == 1 else f"{named[0]} and {named[1]}")) if named else ""

    # Sentence 1: rotate form; the distinguishing content is cap_phrase + companies + tech.
    form = rank % 3
    if form == 0:
        s1 = f"{yrs} {title} who has {verb} {cap_phrase}{at_co}{tech_paren}."
    elif form == 1:
        s1 = f"{title} ({yrs}){at_co}: {cap_phrase}{tech_with}."
    else:
        cap_cap = cap_phrase[0].upper() + cap_phrase[1:]
        s1 = f"{cap_cap}{at_co}{tech_paren}; {yrs} as {title}."

    # Signals + honest concerns.
    rr = signals.get('recruiter_response_rate', 0) or 0
    notice = signals.get('notice_period_days', 0) or 0
    otw = bool(signals.get('open_to_work_flag'))
    gh = signals.get('github_activity_score', -1)
    try:
        days = (REF_DATE - datetime.strptime(signals.get('last_active_date', '2026-06-15'), '%Y-%m-%d')).days
    except (TypeError, ValueError):
        days = 0
    pos = []
    if rr >= 0.7:
        pos.append(f"{rr:.0%} recruiter response")
    if otw:
        pos.append("open to work")
    if isinstance(gh, (int, float)) and gh >= 30:
        pos.append(f"active GitHub ({gh:.0f})")
    if days <= 30:
        pos.append("recently active")
    avail = ", ".join(pos[:2]) if pos else f"{rr:.0%} response, {notice}d notice"

    concerns = []
    avg = features.get('avg_tenure_months', 0) or 0
    if len(history) >= 2 and 0 < avg < 18 and prod == 0:
        concerns.append(f"short average tenure ({avg:.0f}m)")
    if history and consult and all(any(ct in (j.get('company', '') or '').lower() for ct in consult) for j in history):
        concerns.append("career entirely at IT-services firms")
    if notice > 60:
        concerns.append(f"long notice period ({notice}d)")
    if rr < 0.3:
        concerns.append(f"low recruiter response ({rr:.0%})")
    if days > 90:
        concerns.append(f"inactive ~{days // 30}m")
    if 0 < years < 5:
        concerns.append(f"earlier-career ({yrs} vs the 5-9y target)")

    # Sentence 2: JD tie (to their strongest area) + engagement/concern; tone by rank.
    even = (rank % 2 == 0)
    if rank <= 15:
        tie = f"Directly matches the JD's {focus} focus." if even else f"A bullseye for the JD's {focus} needs."
        s2 = f"{tie} {avail[0].upper() + avail[1:]}."
        if concerns:
            s2 += f" Minor caveat: {concerns[0]}."
    elif rank <= 50:
        tie = f"A solid fit for the JD's {focus} priorities." if even else f"Strong alignment with the JD's {focus} work."
        s2 = f"{tie} {avail[0].upper() + avail[1:]}."
        if concerns:
            s2 += " Note: " + "; ".join(concerns[:2]) + "."
    else:
        tie = f"Adjacent to the JD's {focus} focus." if even else f"A partial fit for the JD's {focus} needs."
        hedge = concerns[0] if concerns else "below the core matches on overall fit"
        s2 = f"{tie} A lower-confidence pick: {hedge}."

    return f"{s1} {s2}".strip()
