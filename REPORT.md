# Group Assignment Report — Art Discovery Engine

- **Team** (Blackboard group name): TODO
- **Section**: TODO [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): <https://art-discovery-engine.onrender.com>
- **Final commit** (tag `final`): TODO

*Numbers below come from `eval/summary.json`, `eval/component_metrics.json`, `eval/results.csv` and `eval/threshold_sweep.csv` (all committed; re-run with `uv run python main.py evaluate`). The run used Gemini `gemini-3.1-flash-lite`; its answers are cached in `eval/gemini_cache.json`, so re-runs make no new calls.*

## Business case

**Who and what.** Curators, registrars and researchers at an art museum (our test collection is the Museo del Prado's 3,976 imaged paintings). The product supports one task: *given a painting, find the works in the collection it is related to* — by the same hand or workshop, or sharing style, composition or iconography — and surface **"hidden connections"**: strong visual links to works from another school or more than a century apart. These are leads for attribution research (634 Prado paintings are anonymous and 114 are copies), catalogue entries and new exhibition narratives.

**Today (baseline).** A curator searches the catalogue by known metadata (artist, school, date, subject) and by memory and visual browsing. For an unattributed or newly arrived work there is no metadata to search with: the default guess is the collection's majority (Spanish, 1600–1649, Religious) and no related works are proposed until someone spends time on it. We estimate **~45 minutes** of an expert's time per work to assemble a first list of comparable works (assumption from curatorial practice; not measured).

**Success metric.** (1) *Same-artist hit@5*: does the top-5 related list contain another work by the same painter? (an objective proxy for "useful related works"); (2) accuracy of the context hints (school, date within ±50 years, genre); (3) share of cases the product can hand over without review; (4) curator 👍 share in the live app.

**Value (rough).** At 10 queries a day for a research department, 220 working days, saving ~35 of 45 minutes per query (a curator still checks ~10 minutes of leads) at ~€35/hour loaded cost: 10 × 220 × 0.58 h × €35 ≈ **€45k/year** of expert time, before counting the value of exhibition ideas. Running cost is negligible: ≈ €0.0004 of Gemini per request at paid-tier prices (€0.42 per 1,000 requests; €0 on the free tier), plus free or €7-a-month hosting.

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
   ▼  decision (pipeline.py): out of scope? weak match? low confidence? → curator review
```

**One request.** The App tab uploads an image → `vision.see()` crops flat borders and padding (as MdP did), embeds it with the ONNX model, measures colour and light, and asks Gemini for motif tags (cached by image hash; with no key or an API error it returns no tags and the request still completes). These outputs are the *input row* of the tabular component: the embedding (via PCA) and the measures feed the three classifiers; the embedding retrieves candidates; embedding, measures and Gemini's motif flags together form the pair features the link model scores. The ranking style (`style`, `iconography`, `serendipity`) is chosen by the bandit (`rl.py`). The result, the versions, latency, tokens and cost are logged (`logbook.py`).

**Why these models.** DINOv2 is self-supervised on images only, so its neighbours reflect visual style rather than captions; on this collection a painting's nearest neighbour is by the same painter 47.5% of the time against 3.8% by chance (MdP finding). Torch does not fit in Render's 512 MB, so the model is exported to ONNX and quantised (cosine to the original 0.985 median; the whole collection was re-embedded with the same int8 model so uploads and collection are comparable). Gemini adds *iconography*, which the embedding does not name and which curators reason with. Logistic regressions are small, fast, calibrated enough to drive a review threshold (ECE 0.02–0.06) and easy to explain.

**Reuse.** Data, image-measurement code (`measure.py`, `quality.py`) and the embedding recipe come from Jimena Sanchez's own project *Computational Analysis of the Museo del Prado* (not a course assignment); the code was ported into `vision.py` and the build scripts in `build/`. The template's logging, monitoring and check scripts are the course's.

## Data

| Data | Source / licence | Size | Used for |
|---|---|---|---|
| Catalogue metadata (title, creator, date, genre, depicts, provenance) | Wikidata (CC0), snapshot 28/11/2026, via the MdP project | 6,419 paintings; 3,976 with an image | labels, motif ground truth, display |
| Painting images | Wikimedia Commons, 1,024 px working copies (Public domain 3,935, CC BY-SA 61, CC0 7) | 3,976 images, 1.2 GB (not in repo) | embeddings and measures (build time) |
| Painter school | Wikidata nationality (MdP `creators.csv`) | 1,424 painters | school label |
| `assets/` | derived here | 33 MB | what the app loads |
| `eval/inputs/` | 170 public-domain holdout paintings (+4 synthetic non-paintings drawn with PIL) | 12.8 MB | cases, reference, shifted, examples |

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

Reading: Gemini finds most motifs that Wikidata lists (recall 0.82: book, skull, sword, Christ, the Virgin...). Most of its "false positives" are objects that are really in the picture but that Wikidata's volunteers never tagged, such as hats, tables and crosses, so precision is understated (`eval/motif_eval.csv` has the per-motif table). The vision embedding carries real signal about the hand and the genre; the date is learnable (2× the majority); **school for a painter the model has never seen is barely better than "Spanish"** — the Prado is 62% Spanish and schools share styles. The pair model adds a modest gain over raw cosine (PR-AUC +40%), mostly from colour, contrast and format differences (coefficients in `eval/component_metrics.json`).

### End to end

`eval/cases.csv` has **36 cases**: 20 *normal* (untouched holdout paintings), 6 *hard* (4 anonymous / attributed / copy works and 2 tiny 180-px photos), 6 *review* (details cropped to ~20% of a painting — a curator should look), 4 *out_of_scope* (a gradient, a text screenshot, a bar chart, noise). Two examples: `n01` — `school=Spanish; period=1600-1649; genre=Religious; creator=…`; `o03` — synthetic bar chart, `expected=out_of_scope`. A case is *correct* when the product does the right thing: out-of-scope flagged; review case sent to review; a painting handled automatically with the right school and a date within ±50 years, **or** sent to review when that prediction would have been wrong.

| Kind | Cases | Sent to review | Correct decision |
|---|---|---|---|
| normal | 20 | 45% | 65% |
| hard | 6 | 33% | 50% |
| review | 6 | 67% | 67% |
| out_of_scope | 4 | 100% | 100% |

| On the 26 paintings (normal + hard) | Product | Baseline (majority guess, manual search) |
|---|---|---|
| Same-artist work in the top 5 | **0.58** | 0 (no list until a curator builds one) |
| Genre | **0.88** | 0.62 |
| School | 0.61 | 0.57 |
| Date within ±50 years | 0.54 | 0.69 |
| Date exact half-century | 0.38 | 0.27 |
| Time to a first list | **~1.5 s** (median) | ~45 min |

The product clearly beats the baseline where it matters for the task — related works and genre — and in time. It does **not** beat the majority guess on the date within ±50 years on this small set (the window 1550–1699 covers half of the Prado), and school is only marginally better: the context hints are hints, not attributions. There is no free-text output, so no LLM judge was needed.

### Cost and latency

| | Per request |
|---|---|
| Latency, components A1+A3+B only (local, warm) | median 0.11 s, p95 0.16 s; first request ~2.5 s (model load) |
| Latency, whole request with Gemini (36 cases) | median 1.5 s, p95 11.7 s. The tail comes from free-tier rate limits (HTTP 429, retried with back-off); each call times out after 20 s |
| Gemini motifs (A2) | ≈ 1,350 tokens per uncached request (image + prompt + JSON answer); ≈ **€0.0004** at paid-tier prices ($0.25/M input, $1.50/M output), €0 on the free tier and for cached images |
| Hosting | Render free plan (512 MB; measured peak ≈ 415 MB locally on macOS) |

At 10 queries a day the Gemini bill is about €0.10 a month even at paid-tier prices; caching by image hash makes repeated queries free. If Gemini is down or slow, the request still gets an answer without motifs (status `error: …`, ranking by style only).

## Operations

**Logged per request** (`logbook.py`, Postgres on Render): image hash and summary (no pixels), five input features, both components' outputs (context with probabilities, related works, hidden connections, motif tags and their status, review reasons, confidence, ranking style), model and prompt versions, latency, tokens, cost, and the user's 👍/👎.

**Quality signals** (Monitoring tab): share sent to review, share 👎 of rated requests and mean confidence over time; the predicted-school mix of recent requests; each request's input features over time; the bandit's posterior per ranking style.

**Drift check.** Features: brightness `mean_L`, colour `mean_chroma`, `contrast_rms`, `log_sharpness` and `top_similarity` (how close the best collection match is). Reference: 50 holdout paintings (`eval/reference.csv` → `monitoring/reference_features.csv`). PSI over 5 quantile bins with half-a-count smoothing per bin (without it, one empty bin in a 20-request window alone added ~2 to the PSI). **Alert** when PSI > max(0.25, 2 × the PSI expected from sampling noise): 0.25 is the usual "large shift" level; the noise term (`(bins−1)(1/n_ref + 1/n_cur)`) makes the bar 0.56 for a 20-request window so small windows do not cry wolf, and falls towards 0.25 as the window fills (100 requests: 0.48). We first also watched the model's confidence, but at n = 20 its distribution swung with the mix of schools (PSI 0.62 on normal inputs), so it is a quality signal, not a drift feature.

**Drift demo.** `eval/shifted.csv`: 20 holdout paintings re-photographed "badly" — brightness × 0.35–0.5, colour × 0.3–0.5, Gaussian blur, 560 px, JPEG quality 35 (a phone in a dim gallery). Result: normal inputs PSI 0.06–0.13 on every feature (quiet); shifted inputs PSI 2.6–2.8 on brightness, colour, contrast and sharpness and 0.88 on top similarity (alert). False alarms on the normal set: 0 of 5 features.

**Other alerts:** 👎 share > 40% of ≥ 20 rated requests; > 60% of the window sent to review (the evaluation's normal rate is 45%).

## Failures

12 of 36 decisions were wrong:

| Cause | Component | Cases | Count |
|---|---|---|---|
| Confident but wrong school/date, mostly collapsing to "Spanish, 1600–1649" (a Dutch landscape, a French religious scene, an 18th-c. still life, a 16th-c. altarpiece) | B1 classifier (class imbalance, unseen painter) | n05 n09 n11 n14 n20 h03 h06 | 7 |
| Detail crop not recognised as a fragment (looks like a whole painting to the embedding) | A1 → B hand-off | r01 r05 | 2 |
| Sent to review although right (cost, not risk) | review rule | n16 n18 h01 | 3 |

What we would fix first: (1) the school classifier — balanced class weights raise balanced accuracy from 0.23 to 0.32 but lower accuracy and calibration; a hierarchical model (date first, then school given date) or more non-Spanish training data from other open collections would help more; (2) a fragment/detail detector (Gemini can say "detail of a larger work"); (3) A2 is not yet in the B1 features because the collection's motifs come from Wikidata and the uploads' from Gemini — aligning both sides (tagging the collection with Gemini) is the next step.

## Decision

**Review rule** (`pipeline.py`): a case goes to a curator if (a) the best collection match has cosine < 0.40 or Gemini says it is not a painting → *out of scope* (all 70 normal paintings ≥ 0.46, all non-paintings ≤ 0.29); or (b) the best match < 0.65 → *weak match*, the related list is a poor lead (details, fragments, bad photos); or (c) confidence = min(P(school), P(date within ±50 years)) < 0.50. On the threshold sweep (`eval/threshold_sweep.csv`) 0.50 sends 36% of normal paintings to review on confidence alone and the automatically handled ones are right 53% of the time against 24% for the reviewed ones; 0.60 would raise that to 67% but send 61% to review. With the weak-match rule, **45% of normal cases** go to review: at 10 queries a day, **~4–5 cases a day** for a curator.

**Go with conditions.** Go as a *research-lead generator*, not as an attribution tool:
1. The related works and hidden connections are the product (same-artist hit@5 0.58 vs 0; genre 0.88 vs 0.62; 45 minutes → seconds). School and date are shown as hints with their probabilities, never written to the catalogue without a curator.
2. Every hidden connection used in an exhibition or publication is verified by a curator (only ~17% of flagged pairs are truly by the same hand — they are leads, which is their purpose).
3. The drift alert gates trust: if it fires (e.g. phone photos in poor light), results are treated as unreviewed until the input quality is fixed.
4. Monthly check on fresh holdout works: same-artist hit@5 ≥ 0.5 and live 👎 share ≤ 40%; otherwise retrain or roll back.
5. **No-go** for automated attribution or dating: on our cases the product does not beat the majority guess on the date within ±50 years.

## Bonus: reinforcement learning

**The loop.** For each request the bandit (`rl.py`) chooses how the related works are ranked: `style` (by P(same hand)), `iconography` (+ shared motifs) or `serendipity` (+ bonus for other schools or centuries). The curator's 👍/👎 is logged with the chosen arm; every 30 s (and on each Monitoring refresh) the posterior is rebuilt from the logs; the next request samples from it. The Monitoring tab shows the counts and P(best) per arm, so the change in behaviour is visible: after one 👍 on `iconography` in our local test its posterior mean rose from 0.70 to 0.72 and P(best) from 0.64 to 0.68.

**Reward.** 1 for 👍, 0 for 👎, nothing for unrated requests (silence is not treated as failure). It rewards *lists a curator finds useful*. By accident it can reward attractive images or famous names (a list full of Velázquez gets 👍 for the wrong reason) and it ignores whether a lead later proved true; the true reward — a confirmed attribution or an exhibition — arrives months later and is not observed. Our simulator's reward (same painter or a shared Wikidata motif in the top 5) is itself hackable: the `iconography` arm optimises shared motifs directly, which is why it wins the simulation (0.74 vs 0.65 vs 0.43).

**Exploration.** Thompson sampling on Beta posteriors: it explores in proportion to uncertainty, needs no tuning (unlike ε) and keeps exploring cheaply when arms are close. Cost: a user who gets a worse arm still sees a full list of real related works — only the order changes — so the cost of exploring is small; `serendipity` (the worst arm in simulation) is shown ~5% of the time at the start.

**Simulated vs real.** The prior (`assets/bandit_prior.json`, from `build/simulate_bandit.py` on 112 holdout paintings) is worth 10 ratings per arm, so ~10 real ratings outweigh it. Everything learned after that comes from the app's own logs (`rl.real_counts`, shown in the Monitoring tab as "shown (real) / 👍 real / 👎 real"). **[Real-log numbers to add after the live demo traffic.]**

**Risks.** Feedback loop: the arm shown most gets rated most, so a poor early estimate can persist (Thompson sampling mitigates this by still sampling the others). Who rates: a few enthusiastic users, or only unhappy ones, bias the reward; ratings are per request, not per user, so one person can dominate. Calibration: the simulated prior is not calibrated to real curators, which is why it is down-weighted.

## How to run it

Follow SETUP.md. Keys: `GEMINI_API_KEY` (motif reading; without it the app works but ranks by style only and says so). Everything the app needs is in the repo (`assets/`, 33 MB); no download at start. First request after a cold start takes ~2–3 s (model load); Render's free plan also needs ~1 minute to wake after 15 minutes idle. `build/` scripts rebuild the assets from the MdP project (`MDP_ROOT=…`); they are not needed to run or grade the app.

## AI use

Claude (Anthropic) helped write code (porting the MdP vision code, the pipeline, evaluation, monitoring views and the bandit) and drafted parts of this report. All numbers come from the committed evaluation files; design decisions (holdout, thresholds, the ±50-year date tolerance, removing confidence from the drift features) were reviewed by the team.
