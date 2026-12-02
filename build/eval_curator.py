"""
What the curator's visitor weight changes, and what the idea mode proposes.

    uv run python build/eval_curator.py

For every painting case in eval/cases.csv (normal + hard), run the pipeline once (not
logged; Gemini answers come from eval/gemini_cache.json) and rebuild the 6-work
exhibition at each λ the website offers. For each λ: mean coherence, mean expected
visitors and their change against the λ = 0 (curatorial-only) room, how many works the
visitor term swapped in, and how many works are "discoveries" (no Wikipedia article).
Then the website's eight example ideas at λ = 0.2 and λ = 0.

Writes eval/curator_eval.json. There is no ground truth for "a good room", so this
measures behaviour (the trade-off the slider makes), not quality.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import curator  # noqa: E402
import env  # noqa: E402
import pipeline  # noqa: E402
import tabular  # noqa: E402

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
K = 6
IDEAS = [
    ("The penitent Magdalene", {"subject": "Magdalene"}),
    ("Spanish still lifes", {"school": "Spanish", "genre": "Still life"}),
    ("Saints and skulls", {"genre": "Religious", "motif": "skull"}),
    ("Goya's portraits", {"artist": "Francisco de Goya", "genre": "Portrait"}),
    ("Flemish landscapes", {"school": "Flemish", "genre": "Landscape"}),
    ("Music in painting", {"motif": "musical_instrument"}),
    ("Dogs", {"subject": "dog"}),
    ("Court portraits, 1600s", {"genre": "Portrait", "motif": "order_insignia", "year_from": 1600, "year_to": 1699}),
]


def discoveries(c: dict) -> int:
    return sum(w["role"].startswith("discovery") for w in c["works"])


def main() -> None:
    env.load_env()
    with (ROOT / "eval" / "cases.csv").open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if r["kind"] in ("normal", "hard")]
    per = {lam: [] for lam in LAMBDAS}
    for i, r in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        c = (pipeline.run(str(ROOT / r["input"]))["outputs"].get("component_c") or {})
        if not c.get("collection"):
            continue
        for lam in LAMBDAS:
            x = pipeline.rebuild_collection(c["query_id"], lam, K)
            per[lam].append({"coherence": x["coherence"], "visitors": x["payoff"]["visitors"],
                             "swapped": len(x["changed_by_payoff"]), "discoveries": discoveries(x)})
    base = np.array([p["visitors"] for p in per[0.0]], dtype=float)
    by_lambda = []
    for lam in LAMBDAS:
        rows = per[lam]
        v = np.array([p["visitors"] for p in rows], dtype=float)
        sw = np.array([p["swapped"] for p in rows])
        by_lambda.append({
            "lambda": lam, "rooms": len(rows),
            "mean_coherence": round(float(np.mean([p["coherence"] for p in rows])), 3),
            "mean_visitors": int(round(v.mean(), -2)),
            "visitors_vs_lambda0_pct": round(float(np.mean(v / base - 1) * 100), 1),
            "mean_works_swapped": round(float(sw.mean()), 2),
            "share_rooms_changed": round(float((sw > 0).mean()), 2),
            "mean_discoveries": round(float(np.mean([p["discoveries"] for p in rows])), 2)})
    data = tabular.load()
    ideas = []
    for name, brief in IDEAS:
        c = curator.build_from_brief(brief, data, lam=0.2, k=K)
        c0 = curator.build_from_brief(brief, data, lam=0.0, k=K)
        ideas.append({"idea": name, "brief": c["brief"], "matches": c["matches"], "coherence": c["coherence"],
                      "visitors": c["payoff"]["visitors"], "lo80": c["payoff"]["lo80"], "hi80": c["payoff"]["hi80"],
                      "visitors_lambda0": c0["payoff"]["visitors"], "swapped": len(c["changed_by_payoff"]),
                      "discoveries": discoveries(c), "artists": len({w["creator"] for w in c["works"]})})
    out = ROOT / "eval" / "curator_eval.json"
    out.write_text(json.dumps({"k": K, "cases": "eval/cases.csv normal + hard", "by_lambda": by_lambda,
                               "ideas_lambda_0.2": ideas}, ensure_ascii=False, indent=1))
    print(f"\nWrote {out.relative_to(ROOT)}")
    for b in by_lambda:
        print(b)
    for x in ideas:
        print(x)


if __name__ == "__main__":
    main()
