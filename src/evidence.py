SIM_THRESHOLD = 0.30  # cosine below this is treated as background noise (tuned for role-level sims)


def evaluate_evidence(sims_row, rubric, id_to_col, features, sim_threshold=SIM_THRESHOLD):
    """
    Layer 2: Evidence vs must-haves and nice-to-haves.

    `sims_row` is the candidate's precomputed best-role similarity to each rubric
    item (role-level: the strongest single role per item, not a diluted career
    average). `id_to_col` maps a rubric item id to its column in `sims_row`.

    Returns the evidence fit score: weighted must-have match, plus a capped
    nice-to-have bonus, a production-signal bonus, and a small combined bonus.
    """
    def weighted_match(items):
        total_w = 0.0
        acc = 0.0
        for item in items:
            w = item.get('weight', 1.0)
            total_w += w
            col = id_to_col.get(item['id'])
            if col is None:
                continue
            sim = float(sims_row[col])
            score = max(0.0, (sim - sim_threshold) / (1.0 - sim_threshold))
            acc += score * w
        return (acc / total_w) if total_w > 0 else 0.0

    must_have_base = weighted_match(rubric.get('must_haves', []))
    nice_have_base = weighted_match(rubric.get('nice_to_haves', []))

    nice_bonus = nice_have_base * 0.15           # nice-to-haves worth up to 15%
    prod_count = features.get('production_signal_count', 0)
    prod_bonus = min(0.08, prod_count * 0.02)    # up to 8% for production signals
    eval_bonus = 0.02 if (prod_count > 0 and must_have_base > 0.4) else 0.0

    return float(must_have_base + nice_bonus + prod_bonus + eval_bonus)
