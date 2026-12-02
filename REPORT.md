# Group Assignment Report — Art Discovery Engine

- **Team** (Blackboard group name): TODO
- **Section**: TODO [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): <https://art-discovery-engine.onrender.com>
- **Final commit** (tag `final`): TODO

*Numbers below come from `eval/summary.json`, `eval/component_metrics.json`, `eval/results.csv`, `eval/threshold_sweep.csv` and `eval/motif_eval.csv` (re-run with `uv run python main.py evaluate`), and for the curator from `eval/payoff_model_eval.json` and `eval/exhibition_visitors_eval.json` (re-run with the `build/` scripts listed in `data/exhibitions/README.md`); all committed. The run used Gemini `gemini-3.1-flash-lite`; its answers are cached in `eval/gemini_cache.json`, so re-runs make no new calls.*

## Business case

**Who and what.** Curators, registrars and researchers at an art museum (our test collection is the Museo del Prado's 3,976 imaged paintings). The product supports one task: *given a painting, find the works in the collection it is related to* — by the same hand or workshop, or sharing style, composition or iconography — and surface **"hidden connections"**: strong visual links to works from another school or more than a century apart. These are leads for attribution research (634 Prado paintings are anonymous and 114 are copies), catalogue entries and new exhibition narratives.

**Today (baseline).** A curator searches the catalogue by known metadata (artist, school, date, subject) and by memory and visual browsing. For an unattributed or newly arrived work there is no metadata to search with: the default guess is the collection's majority (Spanish, 1600–1649, Religious) and no related works are proposed until someone spends time on it. We estimate **~45 minutes** of an expert's time per work to assemble a first list of comparable works (assumption from curatorial practice; not measured).

**Success metric.** (1) *Same-artist hit@5*: does the top-5 related list contain another work by the same painter? (an objective proxy for "useful related works"); (2) accuracy of the context hints (school, date within ±50 years, genre); (3) share of cases the product can hand over without review; (4) curator 👍 share in the live app.

**Value (rough).** Both the 45 minutes and the 10 queries a day are assumptions, not measurements; the estimate scales linearly with either. At 10 queries a day for a research department, 220 working days, saving ~35 of 45 minutes per query (a curator still checks ~10 minutes of leads) at ~€35/hour loaded cost: 10 × 220 × 0.58 h × €35 ≈ **€45k/year** of expert time, before counting the value of exhibition ideas. Running cost is negligible: ≈ €0.0004 of Gemini per request at paid-tier prices (€0.42 per 1,000 requests; €0 on the free tier), plus free or €7-a-month hosting.

## Architecture

```
painting image (photo / scan)
   │
   ▼  A. VISION  (vision.py) — "what does it look like?"
   │   A1 DINOv2-small, exported to ONNX and quantised int8 (24 MB) → 768-d style embedding
   │   A2 Gemini (flash-lite) vision, structured JSON → which of 33 motifs/symbols are present
   │   A3 colour / light / sharpness measures in OKLab (numpy port of MdP code)
   │
   ▼  B. TABULAR ML  (tabular.py) — "where does it fit, what is it related to?"
   │   B1 three logistic regressions on [PCA-64(embedding) + 11 measures]
   │      → school, period (half-century), genre with probabilities
   │   B2 cosine search over the 3,802 searchable collection embeddings → 50 candidates
   │   B3 pair model (logistic regression on cosine, rank, colour/light differences,
   │      shared motifs) → P(same hand) → top-5 related works + hidden connections
   │
   ▼  C. CURATOR  (curator.py, payoff.py, visitors.py) — "what small show could it anchor?"
   │   greedy + local-search choice of 3–8 works maximising
   │      (1 − λ) · coherence + λ · predicted visitor payoff,   λ ≤ 0.5
   │   guardrails: only the 30 works most linked to the anchor, ≤ 3 per artist,
   │      ≥ 1 "discovery" (a work with no Wikipedia article)
   │
   ▼  decision (pipeline.py): out of scope? weak match? low confidence? → curator review
```

The required chain is A → B (vision → tabular ML, two course modules). C is an extra step on top of B's scores; it is also tabular ML, so it does not add a third module. It is skipped for out-of-scope inputs.

**One request.** The App tab uploads an image → `vision.see()` crops flat borders and padding (as MdP did), embeds it with the ONNX model, measures colour and light, and asks Gemini for motif tags (cached by image hash; with no key or an API error it returns no tags and the request still completes). These outputs are the *input row* of the tabular component: the embedding (via PCA) and the measures feed the three classifiers; the embedding retrieves candidates; embedding, measures and Gemini's motif flags together form the pair features the link model scores. The ranking style (`style`, `iconography`, `serendipity`) is chosen by the bandit (`rl.py`). B's link probabilities and embedding similarities are then the input of the curator (C), which proposes a small exhibition around the painting with an expected-visitor estimate; the user can change the visitor weight λ and the size, and the exhibition is rebuilt without re-reading the image. The result, the versions, latency, tokens and cost are logged (`logbook.py`).

**The curator and its payoff model.** *Coherence* = 0.6 × the mean link of each chosen work to the anchor (half pair-model probability, half rescaled cosine) + 0.4 × the mean similarity among the chosen works, so the room reads as one argument. *Payoff* = the predicted capture rate (exhibition visitors ÷ museum visitors during the run) of a 90-day sala C/D show with that content, rescaled 0–1 between the 10th and 90th percentile of past counted shows. The payoff model (`payoff.py`, trained in `build/train_payoff.py`) is log capture = base(room, log days open) + 0.5 × the similarity-weighted residual of the 5 past shows with the closest school/genre/period mix; predictions are clipped to the range of capture rates actually seen. The same search with λ = 0 is shown beside it, so the user sees which works the visitor term changed.

**Why these models.** DINOv2 is self-supervised on images only, so its neighbours reflect visual style rather than captions; on this collection a painting's nearest neighbour is by the same painter 47.5% of the time against 3.8% by chance (MdP finding). Torch does not fit in Render's 512 MB, so the model is exported to ONNX and quantised (cosine to the original 0.985 median; the whole collection was re-embedded with the same int8 model so uploads and collection are comparable). Gemini adds *iconography*, which the embedding does not name and which curators reason with. Logistic regressions are small, fast, calibrated enough to drive a review threshold (ECE 0.02–0.06) and easy to explain.

**Reuse.** Data, image-measurement code (`measure.py`, `quality.py`) and the embedding recipe come from Jimena Sanchez's own project *Computational Analysis of the Museo del Prado* (not a course assignment); the code was ported into `vision.py` and the build scripts in `build/`. The template's logging, monitoring and check scripts are the course's.

## Data

| Data | Source / licence | Size | Used for |
|---|---|---|---|
| Catalogue metadata (title, creator, date, genre, depicts, provenance) | Wikidata (CC0), snapshot 28/11/2026, via the MdP project | 6,419 paintings; 3,976 with an image | labels, motif ground truth, display |
| Painting images | Wikimedia Commons, 1,024 px working copies (Public domain 3,909, CC BY-SA 60, CC0 7) | 3,976 images, 1.2 GB (not in repo) | embeddings and measures (build time) |
| Painter school | Wikidata nationality (MdP `creators.csv`) | 1,424 painters | school label |
| `assets/` | derived here | 34 MB | what the app loads |
| `eval/inputs/` | 110 images: 102 public-domain holdout paintings (20 normal, 6 hard, 6 detail crops, 50 reference, 20 shifted), 4 synthetic non-paintings drawn with PIL, 4 App-tab examples | 12.8 MB | cases, reference, shifted, examples |
| Prado exhibitions, Dec 2020 – Dec 2026 (`data/exhibitions/`) | Prado annual reports (Memoria de Actividades 2021–2025), BOE indemnity orders, sponsors' dossiers, press, Wikipedia/Wikidata; every record lists its URLs | 73 exhibitions, 861 listed works; 23 with a counted visitor figure | payoff model (C) |
| Prado monthly attendance (`data/visitors/`) | Museum's official attendance figures (Excel and website) | Jan 2008 – Oct 2026 complete (Nov 2026 partial), 4 ticket buckets | museum traffic, inferring visitors per show (C) |

**Holdout.** 174 public-domain paintings are excluded from training *and* from the searchable index (`holdout=True`), so the evaluation never matches a painting to itself. Splits for B1 are grouped by artist.

**No personal data.** Inputs are paintings (historical works; portraits are artworks, not photos of people) and synthetic images. Logs store an image hash, aspect, brightness and colour — never the pixels or the file name — plus model outputs. Works whose painter may still be alive or that are in copyright are never shown (`public_domain` flag) and none are in `eval/inputs/`.

## Evaluation

### Components

| Component | Test data | Metric | Result | Reference point |
|---|---|---|---|---|
| A1 embedding | 154 holdout paintings vs 3,802 searchable | same-artist work in 5 nearest neighbours | **0.41** | chance 0.03 |
| A1 embedding | same | nearest neighbour has the same genre | **0.71** | chance 0.32 |
| A2 Gemini motifs | 46 holdout paintings with Wikidata depicts | micro precision / recall / F1 vs depicts | 0.26 / **0.82** / 0.40 | depicts is incomplete → precision is a lower bound |
| A2 Gemini "is it a painting?" | 36 end-to-end cases | non-paintings flagged / paintings flagged | **4 of 4** / 0 of 32 | — |
| B1 school | 3,491 paintings, 5-fold CV grouped by artist | accuracy / balanced acc. | 0.62 / 0.23 | majority 0.62 / 0.17 |
| B1 period (half-century) | 3,791, grouped CV | accuracy / balanced acc. | **0.45** / 0.38 | majority 0.23 / 0.11 |
| B1 genre | 2,757, grouped CV | accuracy / balanced acc. | **0.80** / 0.53 | majority 0.50 / 0.13 |
| B1 on holdout (154) | — | school / period / genre accuracy | 0.57 / 0.53 / 0.82 | — |
| B3 link model | 100,000 candidate pairs from 2,000 anchors, grouped CV | PR-AUC (same painter) | **0.092** | cosine alone 0.065; base rate 0.041 |
| B3 link model | same | same-artist hit@5 / hit@1 | **0.60** / 0.31 | cosine ranking 0.58 |
| C visitors per show (inferred, M4 hybrid ridge) | 23 counted Prado shows, leave-one-out | mean abs. log error / rank corr. | **0.33** / 0.60 | one capture rate for all 0.40 / 0.59 |
| C payoff model | 16 counted shows outside COVID limits, published figures, leave-one-out | mean abs. log error on capture / rank corr. | **0.219** / 0.52 | constant 0.285; room + run length 0.248 / 0.41 |

Reading: Gemini finds most motifs that Wikidata lists (recall 0.82 = 41 of 50 tagged motifs; book, skull, Christ and the Virgin are all found). Most of its 116 "false positives" are things that are really in the picture but that Wikidata's volunteers rarely tag: landscape and trees (20), architecture (18), nudes (10), hats (8), crosses (6); so precision is understated (`eval/motif_eval.csv` has the per-motif table). The vision embedding carries real signal about the hand and the genre; the date is learnable (2× the majority); **school for a painter the model has never seen is barely better than "Spanish"** — the Prado is 62% Spanish and schools share styles. The pair model adds a modest gain over raw cosine (PR-AUC +40%), mostly from colour, contrast and format differences (coefficients in `eval/component_metrics.json`).

For C (`data/exhibitions/README.md`, `eval/payoff_model_eval.json`, `eval/exhibition_visitors_eval.json`): the payoff model is right to within a factor of about 1.24 on a typical show (80% interval ≈ ×0.7–×1.45), better than a constant or room-and-length alone. "Star power" (the Wikipedia reach of the best-known artist) was tested and, constrained to be non-negative, gets weight 0: within a room, shows built around famous names did not draw more visitors, so the payoff term does not reward fame for its own sake. Of the visitor-inference methods, a seasonal-lift method failed (rank corr. −0.01) because since 2022 the museum runs near capacity and shows redistribute visitors rather than add them. All of this rests on 16–23 shows: the visitor estimate is directional, not a forecast.

### End to end

`eval/cases.csv` has **36 cases**: 20 *normal* (untouched holdout paintings), 6 *hard* (3 anonymous works, 1 copy after Rubens/Jordaens and 2 tiny 180-px photos), 6 *review* (details cropped to ~20% of a painting — a curator should look), 4 *out_of_scope* (a gradient, a text screenshot, a bar chart, noise). Two examples: `n01` — `school=Italian; period=1650-1699; genre=Religious; creator=Andrea Vaccaro`; `o03` — synthetic bar chart, `expected=out_of_scope`. A case is *correct* when the product does the right thing: out-of-scope flagged; review case sent to review; a painting handled automatically with the right school and a date within ±50 years, **or** sent to review when that prediction would have been wrong.

| Kind | Cases | Sent to review | Correct decision |
|---|---|---|---|
| normal | 20 | 45% | 65% |
| hard | 6 | 33% | 50% |
| review | 6 | 67% | 67% |
| out_of_scope | 4 | 100% | 100% |

| On the 26 paintings (normal + hard) | Product | Baseline (majority guess, manual search) |
|---|---|---|
| Same-artist work in the top 5 | **0.58** (15/26) | 0 (no list until a curator builds one) |
| Genre | **0.88** (23/26) | 0.62 (16/26) |
| School (23 with a known school; the 3 anonymous works have none) | 0.61 (14/23) | 0.57 (13/23) |
| Date within ±50 years | 0.54 (14/26) | 0.69 (18/26) |
| Date exact half-century | 0.38 (10/26) | 0.27 (7/26) |
| Time to a first list | **~1.5 s** (median) | ~45 min |

All 36 cases were run with the default `style` ranking (`evaluate.py` calls `pipeline.run` directly), so the bandit does not affect these numbers.

The product clearly beats the baseline where it matters for the task — related works and genre — and in time. It does **not** beat the majority guess on the date within ±50 years on this small set (the window 1550–1699 covers half of the Prado), and school is only marginally better: the context hints are hints, not attributions. There is no free-text output, so no LLM judge was needed (and `eval/human_labels.csv` is left empty; `check.py` only warns about it).

**Caveat.** The review and out-of-scope thresholds (0.40, 0.65, 0.50) were chosen by looking at these same cases and the reference set, so the end-to-end decision rates above are somewhat optimistic. A fresh set of holdout works not used for tuning would give an unbiased figure; condition 4 of the decision asks for exactly that check.

### Cost and latency

| | Per request |
|---|---|
| Latency, components A1+A3+B only (local, warm) | median 0.11 s, p95 0.16 s; first request ~2.5 s (model load) |
| Latency, whole request with Gemini (106 requests: the 36 cases + the 70 paintings of the threshold sweep) | median 1.5 s, p95 11.7 s. The tail comes from free-tier rate limits (HTTP 429, retried with back-off); each call times out after 20 s |
| Gemini motifs (A2) | ≈ 1,350 tokens per uncached request (image + prompt + JSON answer); ≈ **€0.0004** at paid-tier prices ($0.25/M input, $1.50/M output), €0 on the free tier and for cached images |
| Latency, live app on Render (first 5 logged requests, 2 Dec 2026) | median 24 s. Too few requests to separate the causes: Render's free plan sleeps after 15 minutes idle and needs about a minute to wake, and Gemini's free tier rate-limits (one retry after 5 s, 20 s timeout) |
| Hosting | Render free plan (512 MB; measured peak ≈ 415 MB locally on macOS) |

At 10 queries a day the Gemini bill is about €0.10 a month even at paid-tier prices; caching by image hash makes repeated queries free. If Gemini is down or slow, the request still gets an answer without motifs (status `error: …`, ranking by style only).

## Operations

**Logged per request** (`logbook.py`, Postgres on Render): image hash and summary (no pixels), five input features, every component's outputs (context with probabilities, related works, hidden connections, motif tags and their status, review reasons, confidence, ranking style, and the curator's proposed exhibition as first built; later rebuilds with another visitor weight or size are not logged), model and prompt versions (including the curator and the ranking policy), latency, tokens, cost, and the user's 👍/👎. The uploaded image itself is never stored by the app, but it is sent to Google's Gemini API for the motif reading, so users should not upload photos that show people.

**Quality signals** (Monitoring tab): share sent to review, share 👎 of rated requests and mean confidence over time; the predicted-school mix of recent requests; each request's input features over time; the bandit's posterior per ranking style.

**Drift check.** Features: brightness `mean_L`, colour `mean_chroma`, `contrast_rms`, `log_sharpness` and `top_similarity` (how close the best collection match is). Reference: 50 holdout paintings (`eval/reference.csv` → `monitoring/reference_features.csv`). PSI over 5 quantile bins with half-a-count smoothing per bin (without it, one empty bin in a 20-request window alone added ~2 to the PSI). **Alert** when PSI > max(0.25, 2 × the PSI expected from sampling noise): 0.25 is the usual "large shift" level; the noise term (`(bins−1)(1/n_ref + 1/n_cur)`) makes the bar 0.56 for a 20-request window (2 × 4 × (1/50 + 1/20)) so small windows do not cry wolf; it falls as the window fills (50 requests: 0.32) and reaches the 0.25 floor at about 100 requests (2 × 4 × (1/50 + 1/100) = 0.24). We first also watched the model's confidence, but at n = 20 its distribution swung with the mix of schools (PSI 0.62 on normal inputs), so it is a quality signal, not a drift feature.

**Drift demo.** `eval/shifted.csv`: 20 holdout paintings re-photographed "badly" — brightness × 0.35–0.5, colour × 0.3–0.5, Gaussian blur, 560 px, JPEG quality 35 (a phone in a dim gallery). Result: normal inputs PSI 0.06–0.13 on every feature against a bar of 0.56 (quiet); shifted inputs PSI 2.6–2.8 on brightness, colour, contrast and sharpness and 1.08 on top similarity (alert; re-run of `check.py` on 2 Dec 2026). False alarms on the normal set: 0 of 5 features.

**Other alerts:** 👎 share > 40% of ≥ 20 rated requests; > 60% of the window sent to review (in the evaluation 45% of normal cases and 53% of all 36 cases went to review, so 60% is above what we saw even with hard and out-of-scope inputs mixed in).

## Failures

12 of 36 decisions were wrong:

| Cause | Component | Cases | Count |
|---|---|---|---|
| Wrong school or date but not sent to review, because confidence was just above 0.50 (0.505–0.69); 6 of the 7 predicted "Spanish" and 4 predicted 1600–1649 (a Dutch landscape, a French religious scene, an 18th-c. still life, a 16th-c. altarpiece) | B1 classifier (class imbalance, unseen painter) | n05 n09 n11 n14 n20 h03 h06 | 7 |
| Detail crop not recognised as a fragment (best match 0.87 and 0.71, above the 0.65 weak-match bar, so it looks like a whole painting to the embedding) | A1 → B hand-off | r01 r05 | 2 |
| Sent to review although right (cost, not risk) | review rule | n16 n18 h01 | 3 |

What we would fix first: (1) the school classifier — in a development run (not saved in `eval/`) balanced class weights raised balanced accuracy from 0.23 to 0.32 but lowered accuracy and calibration; a hierarchical model (date first, then school given date) or more non-Spanish training data from other open collections would help more; (2) a fragment/detail detector (Gemini can say "detail of a larger work"); (3) A2 is not yet in the B1 features because the collection's motifs come from Wikidata and the uploads' from Gemini — aligning both sides (tagging the collection with Gemini) is the next step.

## Decision

**Review rule** (`pipeline.py`): a case goes to a curator if (a) the best collection match has cosine < 0.40 or Gemini says it is not a painting → *out of scope* (the 70 normal paintings of the sweep all score ≥ 0.458, the 4 non-paintings ≤ 0.292); or (b) the best match < 0.65 → *weak match*, the related list is a poor lead (details, fragments, bad photos); or (c) confidence = min(P(school), P(date within ±50 years)) < 0.50. On the threshold sweep (`eval/threshold_sweep.csv`, 70 normal paintings: the 50 reference + the 20 normal cases) 0.50 sends 36% of normal paintings to review on confidence alone and the automatically handled ones are right 53% of the time against 24% for the reviewed ones; 0.60 would raise that to 67% but send 61% to review. With the weak-match rule, **45% of normal cases** go to review: at 10 queries a day, **~4–5 cases a day** for a curator (~5 a day at the 53% rate of all 36 cases). Of the 15 normal and hard paintings handled automatically, 8 (53%) had both school and date right.

**Go with conditions.** Go as a *research-lead generator*, not as an attribution tool:
1. The related works and hidden connections are the product (same-artist hit@5 0.58 vs 0; genre 0.88 vs 0.62; 45 minutes → seconds). School and date are shown as hints with their probabilities, never written to the catalogue without a curator.
2. Every hidden connection used in an exhibition or publication is verified by a curator (only ~17% of flagged pairs are truly by the same hand — they are leads, which is their purpose).
3. The drift alert gates trust: if it fires (e.g. phone photos in poor light), results are treated as unreviewed until the input quality is fixed.
4. Monthly check on fresh holdout works: same-artist hit@5 ≥ 0.5 and live 👎 share ≤ 40%; otherwise retrain or roll back.
5. Proposed exhibitions are drafts for a curator. The visitor estimate is shown with its 80% interval and the λ = 0 (curatorial only) set beside it, and it is never used alone to choose between shows: it rests on 16 past exhibitions.
6. **No-go** for automated attribution or dating: on our cases the product does not beat the majority guess on the date within ±50 years.

## Bonus: reinforcement learning

**The loop.** For each request the bandit (`rl.py`) chooses how the related works are ranked: `style` (by P(same hand)), `iconography` (+ shared motifs) or `serendipity` (+ bonus for other schools or centuries). The curator's 👍/👎 is logged with the chosen arm; every 30 s (and on each Monitoring refresh) the posterior is rebuilt from the logs; the next request samples from it. The Monitoring tab shows the counts and P(best) per arm, so the change in behaviour is visible: after one 👍 on `iconography` in our local test its posterior mean rose from 0.70 to 0.72 and P(best) from 0.64 to 0.68.

**Reward.** 1 for 👍, 0 for 👎, nothing for unrated requests (silence is not treated as failure). It rewards *lists a curator finds useful*. By accident it can reward attractive images or famous names (a list full of Velázquez gets 👍 for the wrong reason) and it ignores whether a lead later proved true; the true reward — a confirmed attribution or an exhibition — arrives months later and is not observed. Our simulator's reward (same painter or a shared Wikidata motif in the top 5) is itself hackable: the `iconography` arm optimises shared motifs directly, which is why it wins the simulation (0.74 vs 0.65 vs 0.43). The reward is also noisy for this action: the 👍/👎 rates the whole result page (context, related works, hidden connections, exhibition), while the arm only changes the order of the top-5 related works, so much of the variation in ratings is not caused by the arm and the bandit needs more ratings to tell the arms apart.

**Exploration.** Thompson sampling on Beta posteriors: it explores in proportion to uncertainty, needs no tuning (unlike ε) and keeps exploring cheaply when arms are close. Cost: a user who gets a worse arm still sees a full list of real related works — only the order changes — so the cost of exploring is small; `serendipity` (the worst arm in simulation) is shown ~4% of the time at the start (its P(best) under the prior).

**Simulated vs real.** The prior (`assets/bandit_prior.json`, from `build/simulate_bandit.py` on 112 holdout paintings) is worth 10 ratings per arm, so ~10 real ratings outweigh it. Everything learned after that comes from the app's own logs (`rl.real_counts`, shown in the Monitoring tab as "shown (real) / 👍 real / 👎 real"). On 2 Dec 2026 (10:44 UTC) the live logs held 5 requests (`style` shown 4 times, `iconography` 1, `serendipity` 0) and **0 ratings**, so the live posterior was still the simulated prior: posterior means 0.70 (iconography), 0.63 (style), 0.44 (serendipity); P(best) 0.63, 0.33 and 0.04 (computed from the Beta posteriors with 400,000 draws). **[TODO: update with the counts after the demo traffic, from the Monitoring tab or `/api/monitoring`.]**

**Risks.** Feedback loop: the arm shown most gets rated most, so a poor early estimate can persist (Thompson sampling mitigates this by still sampling the others). Who rates: a few enthusiastic users, or only unhappy ones, bias the reward; ratings are per request, not per user, so one person can dominate. Calibration: the simulated prior is not calibrated to real curators, which is why it is down-weighted.

## How to run it

Follow SETUP.md. Keys: `GEMINI_API_KEY` (motif reading; without it the app works but ranks by style only and says so). Everything the app needs is in the repo (`assets/`, 34 MB); no download at start. First request after a cold start takes ~2–3 s (model load); Render's free plan also needs ~1 minute to wake after 15 minutes idle. `build/` scripts rebuild the assets from the MdP project (`MDP_ROOT=…`); they are not needed to run or grade the app.

## AI use

Claude (Anthropic) helped write code (porting the MdP vision code, the pipeline, evaluation, monitoring views and the bandit) and drafted parts of this report. All numbers come from the committed evaluation files; design decisions (holdout, thresholds, the ±50-year date tolerance, removing confidence from the drift features) were reviewed by the team.
