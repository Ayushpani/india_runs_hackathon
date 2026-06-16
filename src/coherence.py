def coherence_multiplier(sim):
    """
    Layer 3: Profile coherence.

    Maps the precomputed cosine similarity between the self-stated profile
    (title/headline/summary) and the actual career-history embedding to a
    multiplier in [0.3, 1.0]. The embedding + cosine is computed offline in
    precompute.py (stored as `coherence_sim`); no transformer runs at rank time.

    Standard MiniLM similarity is ~0.3-0.7 for coherent text, lower for disjoint
    (scrambled / keyword-stuffed) profiles, which is what this penalises.
    """
    if sim is None:
        return 1.0
    sim = float(sim)
    if sim >= 0.50:
        return 1.0
    if sim <= 0.25:
        return 0.3
    return float(0.3 + ((sim - 0.25) / 0.25) * 0.7)
