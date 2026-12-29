"""Bounded, token-identity-free features for a local continuation ranker."""


def candidate_features(history):
    """Return at most 16 next-token choices from the last 32 matching triples.

    A triple must already have a continuation in this request. Exact token
    IDs stay local to the verifier. Only the four normalized features per
    choice need to cross into the ranker.
    """
    n = len(history)
    suffix = history[-3:]
    candidates = {}
    matched = 0
    for pos in range(n - 1, 2, -1):
        if history[pos - 1] != suffix[-1] or history[pos - 3:pos] != suffix:
            continue
        token = history[pos]
        if token not in candidates and len(candidates) == 16:
            continue
        length = 3
        while length < min(pos, 16) and history[pos - length - 1] == history[-length - 1]:
            length += 1
        best, gap, count = candidates.get(token, (0, n - pos - 1, 0))
        candidates[token] = (max(length, best), gap, count + 1)
        matched += 1
        if matched == 32:
            break
    return {token: (best / 16, 16 / (16 + gap), count / 32, count / matched)
            for token, (best, gap, count) in candidates.items()}
