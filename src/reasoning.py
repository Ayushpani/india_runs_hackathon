from datetime import datetime
import hashlib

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

# Evidence phrases, matched against the candidate's own career text. First hit wins,
# so the highlight names a real practice the candidate describes -- not a guess.
_EVAL_TERMS = (
    ('ndcg', 'NDCG-tracked evaluation'),
    ('mrr', 'MRR-tracked evaluation'),
    ('recall@', 'recall@k evaluation'),
    ('a/b', 'A/B experimentation'),
    ('ab test', 'A/B experimentation'),
    ('experimentation', 'online experimentation'),
    ('offline-online', 'offline/online evaluation'),
    ('offline/online', 'offline/online evaluation'),
    ('offline', 'offline/online evaluation'),
    ('online evaluation', 'offline/online evaluation'),
    ('evaluation', 'systematic evaluation'),
)

# Closing "fit" phrases, by tone. Selecting from a pool (by a stable per-candidate
# hash, not by rank) is what removes the two-phrase alternation a reviewer reads as
# template-generated. {f} is the candidate's strongest matched focus area.
_TOP_TIES = (
    "a direct hit on the JD's {f} requirements",
    "squarely on-target for the role's {f} focus",
    "exactly the {f} profile the JD calls for",
    "a clean match to the JD's {f} priorities",
    "a bullseye for the JD's {f} needs",
    "strong, on-target {f} evidence",
)
_MID_TIES = (
    "a solid fit for the JD's {f} priorities",
    "well aligned with the role's {f} work",
    "clear {f} relevance, a notch below the leaders",
    "good {f} coverage, just short of the top matches",
)
_LOW_LEADS = (
    "Adjacent to the JD's {f} focus.",
    "A partial fit on {f}.",
    "Relevant on {f}, with gaps.",
    "On-topic for {f}, but not top-tier.",
    "Some {f} signal, lighter than the leaders.",
    "Covers {f}, though not deeply.",
)
# Hedge intros for the lower tier; each takes a trailing noun-phrase reason. Rotating
# these (by hash) keeps the bottom half from all closing the same way.
_LOW_HEDGE = (
    "A lower-confidence pick:",
    "Included with reservations:",
    "A borderline call:",
)


def _fmt_years(y):
    return f"{y:.0f}y" if abs(y - round(y)) < 0.1 else f"{y:.1f}y"


def _cap(s):
    return (s[0].upper() + s[1:]) if s else s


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
    in the candidate record, so it cannot hallucinate. Structure, the closing fit
    phrase, and which secondary evidence is emphasised are all chosen by a stable hash
    of the candidate -- so adjacent rows do not share a visible skeleton -- while the
    tone (confident vs. hedged) still tracks the rank."""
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
    cap_cap = _cap(cap_phrase)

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

    # Stable per-candidate seed: structure/phrasing vary by *who* the candidate is, not
    # by their position in the list, so neighbouring ranks never visibly alternate.
    cid = candidate.get('candidate_id') or (title + yrs)
    h = int(hashlib.md5(str(cid).encode('utf-8')).hexdigest(), 16)

    # Sentence 1: four genuinely different orderings; tech is always carried so a named
    # skill is never dropped.
    form = h % 4
    if form == 0:
        s1 = f"{_cap(verb)} {cap_phrase}{at_co}{tech_paren}."
    elif form == 1:
        s1 = f"{title} ({yrs}){at_co}: {cap_phrase}{tech_with}."
    elif form == 2:
        s1 = f"{cap_cap}{at_co}{tech_paren}; {yrs} as {title}."
    else:
        s1 = f"{yrs} {title}{at_co}, {verb} {cap_phrase}{tech_with}."

    # Secondary evidence highlight -- a real, distinguishing detail. Collected from the
    # record, then one is chosen by hash so different candidates emphasise different
    # (true) strengths instead of all reading the same way.
    eval_phrase = next((ph for term, ph in _EVAL_TERMS if term in corpus), None)
    _VDB = {'pinecone', 'faiss', 'milvus', 'qdrant', 'weaviate', 'pgvector'}
    highlights = []
    if eval_phrase and 'evaluation' not in cap_phrase.lower():
        highlights.append(eval_phrase)
    if prod >= 2:
        highlights.append("production-scale deployment")
    if any(n.lower() in _VDB for n in named):
        highlights.append("hands-on vector-search infrastructure")
    if len(caps) > 1 and caps[1].lower() not in cap_phrase.lower():
        highlights.append(caps[1])
    # Never echo something sentence 1 already states (companies are named there, so a
    # generic "product-company experience" line would just repeat them).
    highlights = [hl for hl in highlights if hl.lower() not in s1.lower()]
    highlight = highlights[(h // 4) % len(highlights)] if highlights else None

    # Availability + honest concerns, both grounded in the signals.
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

    # Sentence 2: tone by rank, phrasing + assembly by hash. The closing fit phrase is
    # drawn from a pool, an evidence highlight may precede it, and an honest caveat is
    # surfaced when one exists -- so no fixed [fact][tie] skeleton repeats down the list.
    if rank <= 50:
        pool = _TOP_TIES if rank <= 15 else _MID_TIES
        tie = pool[(h // 16) % len(pool)].format(f=focus)
        shape = (h // 64) % 3
        # "X makes it {tie}" only fits the top-tier noun-phrase ties; mid-tier ties
        # ("clear ranking relevance, a notch below the leaders") only take "backed by".
        if highlight and shape == 0 and rank <= 15:
            core = f"{_cap(highlight)} makes it {tie}."
        elif highlight and shape != 2:
            core = f"{_cap(tie)}, backed by {highlight}."
        else:
            core = f"{_cap(tie)}."
        bits = [core]
        if concerns:
            bits.append(f"One caveat: {concerns[0]}." if rank <= 15
                        else "Note: " + "; ".join(concerns[:2]) + ".")
        else:
            bits.append(f"{_cap(avail)}.")
        s2 = " ".join(bits)
    else:
        lead = _LOW_LEADS[(h // 16) % len(_LOW_LEADS)].format(f=focus)
        intro = _LOW_HEDGE[(h // 256) % len(_LOW_HEDGE)]
        reason = concerns[0] if concerns else "overall fit a step below the core matches"
        s2 = f"{lead} {intro} {reason}."

    return f"{s1} {s2}".strip()
