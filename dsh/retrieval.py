import numpy as np


def retrieval_metrics(query, database=None, *, exclude_self=False, top_k=10, chunk_size=64):
    """Evaluate binary Hamming rankings, with database order used to break ties."""
    if top_k < 1 or chunk_size < 1:
        raise ValueError("top_k and chunk_size must be positive")
    if exclude_self and database is not None:
        raise ValueError("self exclusion requires a single shared query/database file")
    if database is None:
        database = query
    q, d = (np.asarray(x["binary"], dtype=np.float32) * 2 - 1 for x in (query, database))
    ql, dl = (np.asarray(x["labels"]) for x in (query, database))
    if q.ndim != 2 or d.ndim != 2 or q.shape[1] != d.shape[1] or not len(q) or not len(d):
        raise ValueError("query and database need nonempty codes of the same width")
    if (ql.ndim not in (1, 2) or len(ql) != len(q) or len(dl) != len(d)
            or ql.shape[1:] != dl.shape[1:]):
        raise ValueError("query and database labels must match their code counts and label widths")
    k = min(top_k, len(d) - int(exclude_self))
    if not k:
        raise ValueError("database is empty after self exclusion")
    if ql.ndim == 2:
        ql, dl = (x.astype(np.float32) for x in (ql, dl))
    recall = np.linspace(0.05, 1.0, 20)
    ap_sum = hits_sum = 0.0
    precision_sum = np.zeros_like(recall)
    no_matches = 0
    for start in range(0, len(q), chunk_size):
        stop = min(start + chunk_size, len(q))
        scores = q[start:stop] @ d.T
        if exclude_self:
            scores[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")
        if exclude_self:
            order = order[:, :-1]
        relevant = (
            ql[start:stop, None] == dl[None, :]
            if ql.ndim == 1
            else (ql[start:stop] @ dl.T) > 0
        )
        for matches in np.take_along_axis(relevant, order, axis=1):
            ranks = np.flatnonzero(matches) + 1
            hits_sum += matches[:k].sum()
            if not len(ranks):
                no_matches += 1
                continue
            ap_sum += (np.arange(1, len(ranks) + 1) / ranks).mean()
            needed = np.ceil(recall * len(ranks) - 1e-12).astype(int)
            precision_sum += needed / ranks[needed - 1]
    return {
        "mAP": float(ap_sum / len(q)),
        "precision_at_k": float(hits_sum / (k * len(q))),
        "k": k,
        "queries": len(q),
        "queries_without_relevant_items": no_matches,
        "recall": recall.tolist(),
        "precision": (precision_sum / len(q)).tolist(),
    }
