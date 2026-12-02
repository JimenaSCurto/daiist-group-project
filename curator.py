"""Component C — CURATOR: a small exhibition built around the uploaded painting.

Not just "the k most similar works": a set of works chosen for how well they hang
together AND for the visitors such a show can be expected to draw, with guardrails so
a prestigious museum never trades scholarship for footfall.

    score(S) = (1 - λ) · coherence(S) + λ · payoff(S)          λ ∈ [0, MAX_LAMBDA]

coherence(S)  0.6 × mean link of each work to the anchor painting (the pair model's
              same-hand probability and the embedding similarity, half each)
            + 0.4 × mean similarity among the works themselves (does the room read
              as one argument, not five separate echoes of the anchor?)
payoff(S)     the payoff model's predicted capture rate for a sala C/D show of S
              (payoff.py: room, run length and how past shows with similar content
              did), scaled 0–1 between the 10th and 90th percentile of the counted
              sala C/D shows.

Guardrails (hard constraints, not weights):
  * curatorial floor: only the POOL_SIZE works most connected to the anchor are eligible,
    so no amount of λ can bring in a famous but unrelated picture;
  * λ is capped at MAX_LAMBDA = 0.5: visitors can at most weigh as much as coherence;
  * at most MAX_PER_ARTIST works by one artist;
  * at least one "discovery": a work with no Wikipedia article in any language, so each
    show also brings a lesser-known picture to the public.

Greedy selection (k ≤ 8 from ~30 eligible works) and, for transparency, the same
selection with λ = 0 (curatorial only), so the user sees what the payoff term changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import payoff
import tabular

MAX_LAMBDA = 0.5
DEFAULT_LAMBDA = 0.25
DEFAULT_K = 6
POOL_SIZE = 30
N_CANDIDATES = 80
MAX_PER_ARTIST = 3
SAME_IMAGE_COSINE = 0.985   # the anchor itself, if it is in the collection
VERSION = "curator-v1 (greedy, coherence + λ·payoff, guardrails)"


def _rescale_cos(c):
    return np.clip((np.asarray(c, dtype=float) - 0.30) / 0.60, 0.0, 1.0)


def _theme(rows: pd.DataFrame, shared: list[str]) -> str:
    def top(col):
        v = rows[col].dropna()
        if v.empty:
            return None
        lab, n = v.value_counts().index[0], v.value_counts().iloc[0]
        return lab if n >= 0.5 * len(rows) else None
    parts = [p for p in (top("school"), top("genre")) if p]
    yrs = rows["date_mid"].dropna()
    span = f"{int(yrs.min())}–{int(yrs.max())}" if len(yrs) else None
    creators = rows["creator"].dropna()
    lead = creators.value_counts().index[0] if len(creators) else None
    text = " ".join(parts).strip() or "Mixed schools"
    if lead and (creators == lead).sum() >= 0.5 * len(rows):
        text += f", around {lead}"
    if span:
        text += f", {span}"
    if shared:
        text += f"; shared motifs: {', '.join(m.replace('_', ' ') for m in shared[:3])}"
    return text


def _select(lam, k, coh, cos_mat, rows, model, cab_q, work_fame, creators):
    chosen: list[int] = []
    n = len(coh)

    def score(S):
        S = list(S)
        c_anchor = coh[S].mean()
        c_inner = (cos_mat[np.ix_(S, S)].sum() - len(S)) / (len(S) * (len(S) - 1)) if len(S) > 1 else c_anchor
        C = 0.6 * c_anchor + 0.4 * c_inner
        if lam == 0 or model is None:
            return C, C, None
        f = payoff.features_from_works(rows.iloc[S], model)
        pr = payoff.predict(f, model)
        logc = np.log(max(pr["capture"], 1e-6))
        V = float(np.clip((logc - cab_q[0]) / (cab_q[1] - cab_q[0]), 0, 1))
        return (1 - lam) * C + lam * V, C, V

    for _ in range(min(k, n)):
        best, best_s = None, -np.inf
        for i in range(n):
            if i in chosen or (creators[i] and sum(creators[j] == creators[i] for j in chosen) >= MAX_PER_ARTIST):
                continue
            s = score(chosen + [i])[0]
            if s > best_s:
                best, best_s = i, s
        if best is None:
            break
        chosen.append(best)

    def feasible(S):
        return all(sum(creators[j] == creators[i] for j in S) <= MAX_PER_ARTIST for i in S if creators[i])

    # local search: swap one work in/out while the score improves (greedy alone can miss
    # a better set, which would make the λ = 0 "curatorial only" reference look worse than it is)
    for _ in range(3):
        cur = score(chosen)[0]
        best_S, best_s = None, cur + 1e-9
        for pos in range(len(chosen)):
            for i in range(n):
                if i in chosen:
                    continue
                S = chosen[:pos] + [i] + chosen[pos + 1:]
                if feasible(S) and (s := score(S)[0]) > best_s:
                    best_S, best_s = S, s
        if best_S is None:
            break
        chosen = best_S
    # discovery guardrail: swap the weakest non-discovery work for the best discovery
    if chosen and not any(work_fame[i] == 0 for i in chosen):
        disc = [i for i in range(n) if i not in chosen and work_fame[i] == 0]
        if disc:
            best_swap, best_s = None, -np.inf
            for out in chosen:
                for d in disc:
                    S = [d if j == out else j for j in chosen]
                    s = score(S)[0]
                    if s > best_s:
                        best_swap, best_s = S, s
            chosen = best_swap
    total, C, V = score(chosen) if chosen else (np.nan, np.nan, None)
    return chosen, total, C, V


def build(q_emb, q_meas, q_motif_flags, context: dict, data=None, lam: float = DEFAULT_LAMBDA,
          k: int = DEFAULT_K, exclude_key: str | None = None) -> dict:
    data = data or tabular.load()
    model = payoff.load()
    lam = float(np.clip(lam, 0.0, MAX_LAMBDA))
    k = int(np.clip(k, 3, 8))

    idx, sims = tabular.candidates(q_emb, data, exclude_key, k=N_CANDIDATES)
    anchor_in_collection = bool(len(sims) and sims[0] >= SAME_IMAGE_COSINE)
    keep = sims < SAME_IMAGE_COSINE
    idx, sims = idx[keep], sims[keep]
    P = tabular.pair_features(q_emb, q_meas, q_motif_flags, idx, data)
    prob = data["models"]["link"].predict_proba(P[tabular.PAIR_COLS].to_numpy())[:, 1]
    coh_all = 0.5 * prob + 0.5 * _rescale_cos(sims)
    pool = np.argsort(-coh_all)[:POOL_SIZE]                       # curatorial floor
    idx, sims, prob, coh = idx[pool], sims[pool], prob[pool], coh_all[pool]
    rows = data["col"].iloc[idx]
    E = data["E"][idx]
    cos_mat = _rescale_cos(E @ E.T)
    np.fill_diagonal(cos_mat, 1.0)
    work_fame = np.array([(model or {}).get("work_fame_by_qid", {}).get(q, 0) for q in rows["qid"]])
    creators = [c if isinstance(c, str) and c.startswith("Q") else None for c in rows["creator_qid"]]
    cab_q = (model or {}).get("cabinet_logc_q10_q90", (-6.0, -3.0))

    chosen, total, C, V = _select(lam, k, coh, cos_mat, rows, model, cab_q, work_fame, creators)
    base, _, C0, _ = _select(0.0, k, coh, cos_mat, rows, model, cab_q, work_fame, creators)
    if C is not None and C0 is not None and C > C0:      # both searches are heuristics: the
        base, C0 = list(chosen), C                       # reference is the most coherent set found

    def summary(S):
        if not S or model is None:
            return None
        return payoff.predict(payoff.features_from_works(rows.iloc[S], model), model)

    names = np.array(data["motif_cols"])
    shared_all = []
    if q_motif_flags is not None and chosen:
        M = data["M"][idx[chosen]] == 1
        common = M.sum(0) >= max(2, len(chosen) // 2)
        shared_all = [n[2:] for n in names[common & (np.asarray(q_motif_flags) == 1)]]

    cards = []
    fame_by_qid = (model or {}).get("fame_by_qid", {})
    for i in chosen:
        r = rows.iloc[i]
        card = tabular._card(r, prob[i], sims[i], [])
        role = "discovery (no Wikipedia article)" if work_fame[i] == 0 else (
            "well-known" if work_fame[i] >= 5 or (fame_by_qid.get(creators[i]) or 0) >= 120 else "core")
        card |= {"coherence": round(float(coh[i]), 3), "role": role,
                 "work_wikipedia_articles": int(work_fame[i]),
                 "in_curatorial_only_set": bool(i in base)}
        cards.append(card)

    pay, pay0 = summary(chosen), summary(base)
    swapped_in = [rows.iloc[i]["key"] for i in chosen if i not in base]
    return {
        "version": VERSION, "lambda": lam, "k": len(chosen), "max_lambda": MAX_LAMBDA,
        "anchor_in_collection": anchor_in_collection,
        "theme": _theme(rows.iloc[chosen], shared_all) if chosen else None,
        "works": cards,
        "coherence": None if C is None or np.isnan(C) else round(float(C), 3),
        "payoff_score": None if V is None else round(float(V), 3),
        "payoff": pay,
        "curatorial_only": {"coherence": None if C0 is None or np.isnan(C0) else round(float(C0), 3),
                            "payoff": pay0, "keys": [rows.iloc[i]["key"] for i in base]},
        "changed_by_payoff": swapped_in,
    }
