# Report edits and code suggestions for the Art Discovery Engine

Hi Jimena, here is what I changed in REPORT.md and what I'd suggest for the code. Nothing is committed or pushed. I wanted you to check first.

**One thing to decide first.** The README says: "After the deadline you may only fix things that keep the app running." The deadline was 30 Nov. If the `final` tag has already been pushed, these report edits may not count, or may even be against the rules. In that case, use them as speaking notes for the Q&A instead of committing them. If `final` isn't tagged yet, please check with the professor before pushing. Only code fix 1 below clearly falls under "keeps the app running".

**How I checked.** I ran `uv run python check.py` on a copy of the repo with a dummy Gemini key (Gemini answers came from the cache). All 5 checks pass. The only warning is that `eval/human_labels.csv` has 0 labels. I also read the live `/api/monitoring` on 2 Dec at 10:44 UTC: 5 requests, 0 ratings, median latency 24 s.

---

## Part 1 — REPORT.md edits (already made locally, not pushed)

`REPORT_changes.diff` holds the exact diff (`git diff REPORT.md` shows the same thing). Every number I added comes from a file already in the repo, the check.py re-run, or the live monitoring endpoint. Nothing was invented.

| # | Section | Change | Source | Risk |
|---|---|---|---|---|
| 1 | Business case, Value | Says plainly that the 45 min and the 10 queries a day are assumptions | — | None (wording) |
| 2 | Architecture diagram | Adds component C (curator) and notes that the required chain is A → B, while C is extra tabular ML, not a third module | `curator.py`, `pipeline.py` | None. It stops a grader thinking we claim three modules |
| 3 | Architecture, "One request" | Explains how B's scores feed C, plus a new paragraph on coherence, payoff, the payoff-model formula and the λ = 0 comparison | `curator.py` and `payoff.py` docstrings | Please check the formula matches your intent |
| 4 | Data table | Two new rows: exhibitions dataset (73 shows, 861 works, 23 counted) and monthly attendance (Jan 2008 – Oct 2026, Nov partial) | `data/exhibitions/README.md`, `data/visitors/` | Please check the source wording |
| 5 | Evaluation, Components | Two new rows: visitor inference M4 (0.33 / 0.60 vs 0.40 / 0.59) and payoff model (0.219 / 0.52 vs 0.285; base 0.248 / 0.41), plus a paragraph: star power weight 0, seasonal lift fails, "directional, not a forecast" | `eval/payoff_model_eval.json`, `eval/exhibition_visitors_eval.json`, data README | None, numbers copied |
| 6 | End to end | New caveat: the thresholds were tuned on the same cases, so the rates are optimistic | `pipeline.py` comment "tuned on eval/cases.csv" | None. Better that we say it before the professor does |
| 7 | Cost and latency | New row: live median 24 s over the first 5 requests, with the likely causes (Render sleep, Gemini free tier) | `/api/monitoring` | Based on only 5 requests. Update or remove it after the demo traffic |
| 8 | Operations, logging | Adds the curator output and versions to the list of what is logged; notes that rebuilds aren't logged; notes that uploads are sent to Gemini (Google), so no photos of people | `pipeline.py`, `app.py`, `web.py`, `vision.py` | Please confirm you agree with the privacy wording |
| 9 | Drift demo | Top-similarity PSI on shifted inputs: 0.88 → **1.08** (fresh check.py run) | check.py output | None. The embedding-only feature doesn't depend on Gemini |
| 10 | Decision | New condition 5: proposed exhibitions are drafts, and the visitor estimate is never used alone (it rests on 16 shows). The old 5 (No-go) becomes 6 | — | It's a decision, so please agree with it |
| 11 | RL, Reward | Notes that 👍/👎 rates the whole page while the arm only reorders the top 5, so the reward is noisy for this action | `rl.py`, `app.py` | None. It strengthens the "reward is justified" criterion |
| 12 | RL, Simulated vs real | Replaces the placeholder with the real state on 2 Dec (5 requests: style 4, iconography 1, serendipity 0; 0 ratings) and keeps a **TODO** to update after demo traffic | `/api/monitoring` | **Must be updated before submitting.** As written it admits no real learning yet, which costs the bonus |

### Second pass: numbers checked against the committed files

I recomputed every number in the report from `eval/results.csv`, `eval/summary.json`, `eval/motif_eval.csv`, `assets/collection.pkl` and `monitor.py`. These are the corrections:

| # | Where | Was | Now | How I checked |
|---|---|---|---|---|
| 13 | Data, images | PD 3,935 / CC BY-SA 61 / CC0 7 (adds up to 4,003, not 3,976) | PD 3,909 / CC BY-SA 60 / CC0 7 | `collection.img_licence.value_counts()` |
| 14 | Data, `eval/inputs/` | "170 holdout paintings + 4 synthetic" | 110 images: 102 holdout paintings (20 + 6 + 6 + 50 + 20) + 4 synthetic + 4 examples | file count, `inputs_index.csv` (102 unique keys) |
| 15 | Data + How to run | `assets/` 33 MB | 34 MB | 35.6 million bytes (34.0 MiB) |
| 16 | Components, reading | false positives "hats, tables and crosses" | top false positives: landscape/trees 20, architecture 18, nudes 10, hats 8, crosses 6; recall = 41/50 | `motif_eval.csv` (tables had only 4) |
| 17 | End to end | example `n01` = "Spanish, 1600-1649" | Italian, 1650-1699, Religious, Andrea Vaccaro | `cases.csv` |
| 18 | End to end | hard = "4 anonymous / attributed / copy" | 3 anonymous + 1 copy (+ 2 tiny photos) | `cases.csv` notes |
| 19 | Product-vs-baseline table | rates only | rates plus counts (e.g. 15/26); school is out of 23, because 3 anonymous works have no school | `results.csv` |
| 20 | End to end | — | the eval runs with the fixed `style` ranking, so the bandit doesn't affect the numbers | `evaluate.py` calls `pipeline.run` without style |
| 21 | Cost | latency "(36 cases)" | "(106 requests: 36 cases + 70 sweep paintings)" | `evaluate.py` computes latency over `results + sweep_res` |
| 22 | Drift check | "100 requests: 0.48" | **wrong**: 2 × 4 × (1/50 + 1/100) = 0.24, so at 100 requests the bar is the 0.25 floor; 50 requests: 0.32 | `monitor.psi_noise` formula, reference has 50 rows |
| 23 | Other alerts | 60% review alert justified only by "normal rate 45%" | also cites 53% on all 36 cases | `summary.json` (0.528) |
| 24 | Failures | "Confident but wrong" | confidence was 0.505–0.69, just above the 0.50 bar; 6 of 7 predicted Spanish, 4 predicted 1600–1649 | per-case outputs in `results.csv` |
| 25 | Failures | detail crops not caught | adds their best-match scores (0.87, 0.71 > 0.65) | `results.csv` |
| 26 | Failures | "balanced class weights 0.23 → 0.32" | marked as a development run that isn't saved in `eval/` | not in any committed file. **Jimena: confirm or delete** |
| 27 | Decision | "all 70 ≥ 0.46, non-paintings ≤ 0.29" | ≥ 0.458 and ≤ 0.292 (the rounded versions were wrong) | `summary.json` |
| 28 | Decision | — | the sweep uses 70 paintings (50 reference + 20 normal); of 15 auto-handled paintings, 8 were right | `evaluate.py`, `results.csv` |
| 29 | RL | serendipity shown "~5%" at start; live P(best) 0.67/0.29/0.05 | ~4%; P(best) 0.63/0.33/0.04 from 400k exact draws (the 0.64 → 0.68 local-test claim checks out) | own computation from the Beta parameters |

**Kept as written but can't be checked from the repo:** 634 anonymous / 114 copies (the imaged collection has 165 anonymous and 78 "copy after", so the 634 must be the full 6,419-painting catalogue); 1,424 painters; the 47.5% MdP finding; ONNX cosine 0.985; confidence PSI 0.62; 415 MB peak. Jimena, please confirm these come from your MdP project.

**Not touched, because they need your or the team's input:** team name, section and final commit in the header; CONTRIBUTIONS.md (only you are listed); `eval/human_labels.csv` (empty).

---

## Part 2 — code suggestions (NOT changed; for you to decide)

Ordered by value. None of them is needed to pass `check.py`.

**1. A non-image upload in the Gradio tab gives a raw error.** Low risk; it keeps the app running.
`app.on_run` only catches `ValueError`. If someone uploads a file PIL can't read, `vision.load_image` raises `UnidentifiedImageError`/`OSError`, and Gradio shows a generic error. The custom site (`web.py`) already checks this; the Gradio tab doesn't.
Fix: in `pipeline.run`, wrap `vision.see(path)` in `try/except (UnidentifiedImageError, OSError)` and `raise ValueError("That file can't be read as a photo…")`.
To test: upload a renamed .txt in the Gradio tab, then run `check.py`.

**2. Live latency: an env-only change, no code.** Very low risk.
Online, a Gemini call can take up to 20 s, plus a 5 s wait, plus a retry (about 45 s worst case). On Render's Environment page, set `GEMINI_TIMEOUT_S=8` and `GEMINI_MAX_ATTEMPTS=1`. The trade-off: more requests finish without motifs (status `error`, ranked by style only). The evaluation uses the cache, so its numbers don't change. Also open the app a few minutes before presenting so Render's cold start doesn't hit the demo.

**3. Exhibition rebuilds aren't logged.** Medium value, low-to-medium risk.
When the user moves the visitor-weight slider, `pipeline.rebuild_collection` runs but nothing is logged. So the Monitoring tab can't show how C is used, or whether λ choices drift.
Fix: either write a small event to the `feedback` table, or add a third table. Don't remove or rename any `REQUIRED_FIELDS`. If there's no time, leave it; the report now says so.

**4. Default λ differs between the two front ends.** Low risk.
The Gradio slider defaults to `curator.DEFAULT_LAMBDA = 0.25`; the custom site defaults to 0.2 (step 0.1, values snapped to 0.0–0.5). Also, the Gradio tab builds the exhibition twice per request: once inside `run()` at the default, and once in `on_rebuild` at the slider value. Fix: use one default (e.g. set `DEFAULT_LAMBDA = 0.2`, or make the site read it), and/or skip the build in `run()` when the caller is about to rebuild. Cosmetic, and it changes logged outputs slightly, so maybe after the presentation.

**5. Thread safety of `pipeline._QUERIES`.** Low risk, low likelihood.
Concurrent requests can modify the dict while `pop(next(iter(...)))` runs, which can raise `RuntimeError`. Fix: protect the insert/evict with a `threading.Lock()`, as `rl.py` and `vision.py` already do.

**6. File handle left open in `vision.see`.** Trivial.
`im = Image.open(path)`, used to read the original size, is never closed. Fix: `with Image.open(path) as im0: orig_size = im0.size`.

**7. Feedback endpoint accepts any request id.** Discussion point, not urgent.
`/api/feedback` doesn't check that `request_id` exists or limit who rates. "Latest feedback wins" stops one person from stuffing a single request, but a script could rate every request. For the course, mention it as a reward-hacking risk rather than fix it.

**7b. The site's P(best) uses the same random seed for every arm.** Low risk, small fix.
In `web.py` (line ~333), `np.random.default_rng(0).beta(...)` builds a new generator with seed 0 for each arm. All three arms then draw from the same underlying random stream, so their draws are correlated and the P(best) shown on the site is biased. With no ratings it shows iconography 0.67, where an exact computation gives 0.63. `rl.policy_table` (Gradio tab) and `rl.choose` (the real policy) use one shared generator, so the bandit's actual choices are fine. Fix: create `rng = np.random.default_rng(0)` once, before the loop.

**8. The drift reference is clean museum scans.** Design discussion, not a bug.
Real curators will upload phone photos taken in galleries, which could set off the drift alert even on legitimate use. That fits decision condition 3 ("treat as unreviewed"), but be ready for the question. Longer term, add some real phone photos (no people) to `eval/reference.csv`.

---

## Before the presentation (no code)

- Run about 25–30 requests on the live site and rate most of them. That fills the Monitoring tab (drift needs 20 or more) and gives the bandit real feedback. Then update RL TODO (#12).
- Fill in the REPORT.md header and CONTRIBUTIONS.md.
- Optional: 20 quick "useful lead yes/no" labels on hidden connections in `eval/human_labels.csv`. That clears the check.py warning and backs the 17% claim with our own judgement.
