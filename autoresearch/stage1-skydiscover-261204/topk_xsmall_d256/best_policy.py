def select_passages(
    domain, intent, lex, lex_dated, char_s, sem, sizes,
    unit_entities, session_keys, is_user, budget
):
    n = len(sizes)
    if n == 0 or budget <= 0:
        return []

    s_sem = np.maximum(0.0, np.asarray(sem, dtype=np.float64))
    s_lex = np.maximum(0.0, np.asarray(lex_dated, dtype=np.float64))
    s_char = np.maximum(0.0, np.asarray(char_s, dtype=np.float64))
    sizes_arr = np.asarray(sizes)

    w = 0.90 if budget <= 2048 else 0.65
    if intent.is_temporal:
        w = max(0.35, w - 0.30)

    # A particularly sharp lexical peak is useful evidence even when the
    # query otherwise calls for semantic retrieval.
    if n >= 5 and not intent.is_temporal:
        top_lex = np.partition(s_lex, n - 5)[n - 5:]
        peak = float(np.max(top_lex))
        fifth = float(np.min(top_lex))
        if peak > 0 and peak > 2.5 * max(fifth, 1e-12):
            w -= 0.05

    scores = w * s_sem + (1.0 - w) * (
        0.72 * s_lex + 0.28 * s_char
    )

    user_mask = np.asarray(is_user, dtype=bool)
    if user_mask.any():
        if intent.is_preference:
            scores = scores * np.where(user_mask, 1.30, 1.0)
        elif np.median(sizes_arr) > 180 and not intent.is_temporal:
            scores = scores * np.where(user_mask, 1.15, 1.0)

    if n > 1:
        same = np.array([
            session_keys[i] is not None
            and session_keys[i] == session_keys[i + 1]
            for i in range(n - 1)
        ], dtype=bool)
        adj = scores.copy()
        adj[1:] += 0.40 * scores[:-1] * same
        adj[:-1] += 0.40 * scores[1:] * same
        if n > 2:
            same2 = same[:-1] & same[1:]
            adj[2:] += 0.06 * scores[:-2] * same2
            adj[:-2] += 0.08 * scores[2:] * same2
    else:
        adj = scores.copy()

    # Use entities from strong anchors to find modest cross-session bridges.
    # Only anchor entities are indexed, keeping the work linear in input size.
    if n > 2 and unit_entities is not None:
        anchor_count = min(12, n)
        anchors = np.argsort(-scores, kind="stable")[:anchor_count]
        entity_anchors = {}
        for idx in anchors:
            i = int(idx)
            if scores[i] <= 0:
                continue
            entities = unit_entities[i]
            if entities is None:
                continue
            for entity in entities:
                if entity not in entity_anchors:
                    entity_anchors[entity] = (i, float(scores[i]))
                if len(entity_anchors) >= 60:
                    break

        if entity_anchors:
            counts = {}
            matches = []
            for i in range(n):
                entities = unit_entities[i]
                if entities is None:
                    continue
                for entity in entities:
                    if entity in entity_anchors:
                        counts[entity] = counts.get(entity, 0) + 1
                        matches.append((i, entity))

            bridge = np.zeros(n, dtype=np.float64)
            for i, entity in matches:
                count = counts[entity]
                if count < 2 or count > 20:
                    continue
                anchor, value = entity_anchors[entity]
                if (session_keys[i] is not None
                        and session_keys[anchor] is not None
                        and session_keys[i] != session_keys[anchor]):
                    gain = value / math.sqrt(count)
                    if gain > bridge[i]:
                        bridge[i] = gain
            adj += 0.12 * bridge

    if budget > 2048:
        ratio = np.maximum(1.0, sizes_arr.astype(np.float64) / 360.0)
        adj = adj / np.power(ratio, 0.25)
    elif np.median(sizes_arr) > 360:
        ratio = np.maximum(1.0, sizes_arr.astype(np.float64) / 500.0)
        adj = adj / np.power(ratio, 0.12)

    # Restrict packing to the most promising candidates.
    pool_size = min(n, 150)
    if n > pool_size:
        pool = np.argpartition(-adj, pool_size - 1)[:pool_size]
        pool = pool[np.argsort(-adj[pool], kind="stable")]
    else:
        pool = np.argsort(-adj, kind="stable")

    chosen = []
    remaining = int(budget)
    for idx in pool:
        i = int(idx)
        if adj[i] <= 0:
            break
        size = int(sizes_arr[i])
        if 0 <= size <= remaining:
            chosen.append(i)
            remaining -= size

    chosen.sort()
    return chosen
