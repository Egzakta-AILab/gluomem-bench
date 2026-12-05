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
    size_arr = np.asarray(sizes, dtype=np.float64)
    median_size = float(np.median(size_arr))

    w = 0.90 if budget <= 2048 else 0.65
    if intent.is_temporal:
        w = max(0.35, w - 0.30)
    scores = w * s_sem + (1.0 - w) * (0.72 * s_lex + 0.28 * s_char)

    user_mask = np.asarray(is_user, dtype=bool)
    has_user = bool(user_mask.any())
    if has_user and (intent.is_preference or median_size >= 100):
        scores = scores * np.where(user_mask, 1.30, 1.0)

    if n > 1:
        same = np.array([
            session_keys[i] is not None and session_keys[i] == session_keys[i + 1]
            for i in range(n - 1)
        ], dtype=bool)
        adj = scores.copy()
        if has_user:
            adj[1:] += 0.43 * scores[:-1] * same
            adj[:-1] += 0.37 * scores[1:] * same
        else:
            adj[1:] += 0.40 * scores[:-1] * same
            adj[:-1] += 0.40 * scores[1:] * same
        if n > 2:
            same2 = same[:-1] & same[1:]
            adj[2:] += 0.06 * scores[:-2] * same2
            adj[:-2] += 0.06 * scores[2:] * same2
    else:
        adj = scores.copy()

    peak = float(np.max(scores))
    if peak > 0 and unit_entities is not None and len(unit_entities) == n:
        k = min(12, n)
        anchors = np.argpartition(-scores, k - 1)[:k]
        anchor_entities = {}
        for idx in anchors:
            i = int(idx)
            if scores[i] < 0.55 * peak or not unit_entities[i]:
                continue
            for entity in unit_entities[i]:
                if entity not in anchor_entities:
                    anchor_entities[entity] = []
                anchor_entities[entity].append(i)

        if anchor_entities:
            counts = Counter()
            matches = []
            for i in range(n):
                if not unit_entities[i]:
                    continue
                found = set(unit_entities[i]).intersection(anchor_entities)
                if found:
                    matches.append((i, found))
                    for entity in found:
                        counts[entity] += 1

            for i, found in matches:
                if scores[i] < 0.15 * peak:
                    continue
                gain = 0.0
                for entity in found:
                    count = counts[entity]
                    if count > 16:
                        continue
                    for j in anchor_entities[entity]:
                        if session_keys[i] != session_keys[j]:
                            gain = max(gain, scores[j] / math.sqrt(max(1, count)))
                adj[i] += 0.16 * gain

    if budget > 2048:
        ratio = np.maximum(1.0, size_arr / 360.0)
        adj = adj / np.power(ratio, 0.25)
    elif median_size > 100:
        ratio = np.maximum(1.0, size_arr / 500.0)
        adj = adj / np.power(ratio, 0.15)

    pool_size = min(n, 150)
    if n > pool_size:
        pool = np.argpartition(-adj, pool_size - 1)[:pool_size]
        order = pool[np.argsort(-adj[pool], kind="stable")]
    else:
        order = np.argsort(-adj, kind="stable")

    chosen = []
    rem = int(budget)

    if not has_user and not intent.is_temporal and median_size < 100:
        values = adj[order].copy()
        pool_sizes = size_arr[order]
        pool_sessions = [session_keys[int(i)] for i in order]
        session_counts = {}
        while True:
            eligible = (pool_sizes >= 0) & (pool_sizes <= rem) & (values > 0)
            if not eligible.any():
                break
            pos = int(np.argmax(np.where(eligible, values, -1.0)))
            i = int(order[pos])
            chosen.append(i)
            rem -= int(sizes[i])
            values[pos] = -1.0
            key = pool_sessions[pos]
            if key is not None:
                count = session_counts.get(key, 0) + 1
                session_counts[key] = count
                if count >= 2:
                    for j in range(len(order)):
                        if values[j] > 0 and pool_sessions[j] == key:
                            values[j] *= 0.95
    else:
        for idx in order:
            i = int(idx)
            if adj[i] <= 0:
                break
            sz = int(sizes[i])
            if 0 <= sz <= rem:
                chosen.append(i)
                rem -= sz

    chosen.sort()
    return chosen
