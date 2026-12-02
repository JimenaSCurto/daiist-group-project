# Group Assignment Report — Collection Scout (Art Discovery Engine)

- **Team** (Blackboard group name): TODO
- **Section**: TODO [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): <https://art-discovery-engine.onrender.com> (website at `/`, the Gradio app with its App and Monitoring tabs at `/gradio`)
- **Final commit** (tag `final`): TODO

*The product is called **Collection Scout** on the website; the repository and the Render service keep the working name "Art Discovery Engine". Numbers below come from committed files: `eval/summary.json`, `eval/component_metrics.json`, `eval/results.csv` and `eval/threshold_sweep.csv` for the vision and tabular components (re-run with `uv run python main.py evaluate`), and `eval/exhibition_visitors_eval.json`, `eval/payoff_model_eval.json` and `eval/curator_eval.json` for the exhibition curator (re-run with the `build/` scripts listed under "How to run it"). The evaluation run used Gemini `gemini-3.1-flash-lite`; its answers are cached in `eval/gemini_cache.json`, so re-runs make no new calls.*

## Business case

**Who and what.** Curators, registrars and researchers at an art museum (our test collection is the Museo del Prado's 3,976 imaged paintings). The product supports two linked tasks:

1. *Given a painting, find the works in the collection it is related to*: by the same hand or workshop, or sharing style, composition or iconography. It also surfaces **"hidden connections"**: strong visual links to works from another school or more than a century apart. These are leads for attribution research (634 Prado paintings are anonymous and 114 are copies) and for catalogue entries.
2. *Turn those leads into a small exhibition*: a room of 4–8 works that hang together and, with a weight the curator sets, that can be expected to draw visitors. The room can be built around an uploaded painting or **from an idea** (a subject or character, school, genre, artist, motif and years), and Gemini drafts a title, wall text and one line per work for the curator to edit.

**Today (baseline).** A curator searches the catalogue by known metadata (artist, school, date, subject) and by memory and visual browsing. For an unattributed or newly arrived work there is no metadata to search with: the default guess is the collection's majority (Spanish, 1600–1649, Religious) and no related works are proposed until someone spends time on it. We estimate **~45 minutes** of an expert's time per work to assemble a first list of comparable works (assumption from curatorial practice; not measured). For exhibitions, attendance is known only after the show: the Prado publishes visitor counts per exhibition in its annual reports, months later, and only for its Jerónimos rooms.

**Success metric.** (1) *Same-artist hit@5*: does the top-5 related list contain another work by the same painter? (an objective proxy for "useful related works"); (2) accuracy of the context hints (school, date within ±50 years, genre); (3) share of cases the product can hand over without review; (4) for the exhibition, how far the expected-visitors estimate is from the counts the Prado published (leave-one-out on past shows); (5) the share of live requests that users rate useful.

**Value (rough).** At 10 queries a day for a research department, 220 working days, saving ~35 of 45 minutes per query (a curator still checks ~10 minutes of leads) at ~€35/hour loaded cost: 10 × 220 × 0.58 h × €35 ≈ **€45k/year** of expert time. We put no number on the exhibition drafts: their value is an early, evidence-based view of what a room could look like and how many people similar rooms drew, not time saved on a task that exists today. Running cost is negligible: ≈ €0.0004 of Gemini per painting request at paid-tier prices (€0.42 per 1,000 requests; €0 on the free tier), plus free or €7-a-month hosting.

## Architecture

```
painting image (photo / scan)                      or   an idea (subject, school, genre,
   │                                                     artist, motif, years)
   ▼  A. VISION  (vision.py) — "what does it look like?"          │
   │   A1 DINOv2-small, exported to ONNX and quantised int8        │
   │      (24 MB) → 768-d style embedding                          │
   │   A2 Gemini (flash-lite) vision, structured JSON → which of   │
   │      33 motifs/symbols are present; is it a painting?         │
   │   A3 colour / light / sharpness measures in OKLab             │
   │                                                               │
   ▼  B. TABULAR ML  (tabular.py) — "where does it fit, what is it related to?"
   │   B1 three logistic regressions on [PCA-64(embedding) + 11 measures]
   │      → school, period (half-century), genre with probabilities
   │   B2 cosine search over the 3,802 searchable collection embeddings → candidates
   │   B3 pair model (logistic regression on cosine, rank, colour/light differences,
   │      shared motifs) → P(same hand) → top-5 related works + hidden connections
   │                                                               │
   ▼  C. CURATOR  (curator.py, payoff.py, visitors.py) — "what room could we hang?"
   │   the 30 works most connected to the painting (or the works matching the idea)
   │   → greedy selection of k works maximising (1−λ)·coherence + λ·expected visitors,
   │     with guardrails → the proposed room, the same room at λ = 0, expected visitors
   │     with an 80 % interval, the closest past Prado shows
   │   → (website) pitch.py: Gemini drafts a title, wall text and one line per work
   │
   ▼  decision (pipeline.py): out of scope? weak match? low confidence? → curator review
```

**One request.** The user uploads an image (or picks a sample) on the website (`site/index.html`, served by `web.py`) or in the Gradio App tab. Both call the same `app.serve()`, so logging, bandit and review rule are identical. `vision.see()` crops flat borders and padding, embeds the image with the ONNX model, measures colour and light, and asks Gemini for motif tags (cached by image hash; with no key or an API error it returns no tags and the request still completes). These outputs are the *input row* of the tabular component: the embedding (via PCA) and the measures feed the three classifiers; the embedding retrieves candidates; embedding, measures and Gemini's motif flags together form the pair features the link model scores. The ranking style (`style`, `iconography`, `serendipity`) is chosen by the bandit (`rl.py`).

The curator then takes component B's output: the candidates and their P(same hand) are its eligible pool and part of its coherence score. Its result is in the same logged record (`component_c`). The result, the versions of all three components, latency, tokens and cost are logged (`logbook.py`). Moving the website's "weight on expected visitors" or "number of works" controls re-runs only the curator on the stored query (`pipeline.rebuild_collection`), without reading the image or logging again. Out-of-scope inputs get no exhibition.

**The curator (component C).**
- *Score:* `(1 − λ) · coherence + λ · payoff`.
  - Coherence is 0.6 × how strongly each work links to the anchor painting (half the pair model's same-hand probability, half embedding similarity) plus 0.4 × how similar the works are to each other, so the room reads as one argument and not as five separate echoes of the anchor.
  - Payoff is the predicted share of museum visitors who would see a 90-day show of these works in sala C or D. It is scaled 0–1 between the 10th and 90th percentile of the counted shows in those rooms.
- *Guardrails (hard constraints, not weights):*
  - only the 30 works most connected to the painting are eligible, so no λ can bring in a famous but unrelated picture;
  - λ is capped at 0.5, so visitors can weigh at most as much as coherence (default 0.25 in the Gradio app, 0.2 on the website);
  - at most 3 works by one artist, lifted to 8 when an idea names the artist;
  - at least one "discovery": a work with no Wikipedia article in any language.
- *Transparency:* the same selection is also run with λ = 0. The page shows which works the visitor term swapped in and how coherence and expected visitors changed.
- *From an idea* (`curator.build_from_brief`): the works matching the filters (subject in English or Spanish with synonyms, school, genre, artist, motif, years) form the pool, and each work's coherence is measured against that set. Selection, payoff and guardrails are the same, and a room needs at least 4 matching works. These requests read no image, so they skip components A and B. For the same reason they are not logged.

**Why these models.** DINOv2 is self-supervised on images only, so its neighbours reflect visual style rather than captions; on this collection a painting's nearest neighbour is by the same painter 47.5% of the time against 3.8% by chance (finding from the MdP project, see Reuse). Torch does not fit in Render's 512 MB, so the model is exported to ONNX and quantised (cosine to the original 0.985 median; the whole collection was re-embedded with the same int8 model so uploads and collection are comparable). Gemini adds *iconography*, which the embedding does not name and which curators reason with. Logistic regressions are small, fast, calibrated enough to drive a review threshold (ECE 0.02–0.06) and easy to explain. The payoff model is deliberately small (two base features plus a nearest-past-shows adjustment, shrunk by half) because it rests on 16 shows; a ridge on all candidate features did worse leave-one-out (see Evaluation). The curator is a greedy search because the pool is ~30 works and k ≤ 8: it is instant, and every choice can be explained.

**Reuse.** The Prado data, the image-measurement code (`measure.py`, `quality.py`) and the embedding recipe come from Jimena Sanchez's own project *Computational Analysis of the Museo del Prado* (not a course assignment). The code was ported into `vision.py` and the build scripts in `build/`. The two projects are independent: the inputs the build scripts need were copied into this repo's git-ignored `data/source/`, and nothing reads from the other project. The Prado's monthly and annual attendance series in `data/visitors/` were compiled by Jimena Sanchez from the museum's published figures. The template's logging, monitoring and check scripts are the course's.

## Data

| Data | Source / licence | Size | Used for |
|---|---|---|---|
| Catalogue metadata (title, creator, date, genre, depicts, provenance) | Wikidata (CC0), snapshot 28/11/2026, via the MdP project | 6,419 paintings; 3,976 with an image | labels, motif ground truth, display |
| Painting images | Wikimedia Commons, 1,024 px working copies (Public domain 3,935, CC BY-SA 61, CC0 7) | 3,976 images, 1.2 GB (local copy in `data/source/`, git-ignored) | embeddings and measures (build time) |
| Painter school | Wikidata nationality (MdP `creators.csv`) | 1,424 painters | school label |
| Prado exhibitions (`data/exhibitions/`) | Prado annual reports (*Memoria de Actividades* 2021–2025), BOE state-indemnity orders, sponsors' press dossiers, the art press, Wikipedia, Wikidata; every record lists its URLs | 73 temporary exhibitions open between 1 Dec 2020 and 2 Dec 2026; 861 listed works (228 matched to the catalogue, 200 of them searchable in the app) | the payoff model's training data, "closest past shows" |
| Visitors per exhibition | the annual reports (23 counts, Jerónimos rooms only); the rest inferred (below) | 73 rows: 21 published, 2 interim scaled to the full run, 5 inferred, 45 not counted | payoff model target |
| Museum attendance (`data/visitors/`) | Museo del Prado official figures (monthly by ticket type, annual totals) | monthly Jan 2008 – Nov 2026; annual 2011–2026 | traffic during a show, projection for a proposed show |
| Fame (`artist_fame.csv`, `wikidata_sitelinks.csv`) | Wikidata sitelinks (CC0) | 225 artists; paintings and artists | "discovery" guardrail, testing star power |
| `assets/` | derived here | 33 MB (+ `payoff.joblib`) | what the app loads |
| `eval/inputs/` | 170 public-domain holdout paintings (+4 synthetic non-paintings drawn with PIL) | 12.8 MB | cases, reference, shifted, examples, website samples |

**Holdout.** 174 public-domain paintings are excluded from training *and* from the searchable index (`holdout=True`), so the evaluation never matches a painting to itself. Splits for B1 are grouped by artist.

**Exhibition visitors.** No ticket type corresponds to exhibitions (the general ticket includes them), so visitors had to be inferred for the shows the Prado did not count. `build/infer_exhibition_visitors.py` scores five methods leave-one-out on the 23 counted shows, on the log of the capture rate (visitors ÷ museum visitors while the show was open). The 45 displays in the Villanueva galleries are not counted by the museum: they get the museum's traffic during their run as an upper bound and `visitors_basis = not_counted`. No number is invented for them, and they are not used to train the payoff model. Monthly, not weekly, data is used because weekly totals exist only for November 2026. Where press and the annual report disagree, the report wins (e.g. *Reversos*: 151,348 in a sponsor release, 103,058 in the report). Work lists are complete for only 14 shows.

**No personal data.** Inputs are paintings (historical works; portraits are artworks, not photos of people) and synthetic images. Logs store an image hash, aspect, brightness and colour — never the pixels or the file name — plus model outputs. Works whose painter may still be alive or that are in copyright are never shown (`public_domain` flag) and none are in `eval/inputs/`. The exhibition records name curators and lenders only in their public, professional role, as the museum's own publications do; none of this goes into the logs.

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
| C visitor inference | 23 counted exhibitions, leave-one-out | mean abs. log error / 90th pct | **0.329** / **0.52** (hybrid M4) | one capture rate for all 0.401 / 0.93 |
| C payoff model | 16 counted shows outside COVID limits, published figures, leave-one-out | mean abs. log error / rank corr. | **0.219** / 0.52 (typically off by ×1.24) | constant 0.285 (×1.33); room + run length 0.248 / 0.41 |

Reading: Gemini finds most motifs that Wikidata lists (recall 0.82: book, skull, sword, Christ, the Virgin...). Most of its "false positives" are objects that are really in the picture but that Wikidata's volunteers never tagged, such as hats, tables and crosses, so precision is understated (`eval/motif_eval.csv` has the per-motif table). The vision embedding carries real signal about the hand and the genre; the date is learnable (2× the majority); **school for a painter the model has never seen is barely better than "Spanish"** — the Prado is 62% Spanish and schools share styles. The pair model adds a modest gain over raw cosine (PR-AUC +40%), mostly from colour, contrast and format differences (coefficients in `eval/component_metrics.json`).

**Visitor inference (C, `eval/exhibition_visitors_eval.json`).** Five methods were compared on the 23 counted shows:

| Method | Mean abs. log error | 90th pct | Rank corr. |
|---|---|---|---|
| M0 one capture rate for all | 0.401 | 0.93 | 0.59 |
| M1 capture rate by room/format | 0.384 | 0.98 | 0.61 |
| M2 "otros precios" ticket spike | 0.472 | 0.93 | 0.58 |
| M3 seasonal lift, excess visitors shared among open shows | 0.686 | 1.63 | −0.01 |
| **M4 hybrid: room + size + run length + both lift signals + COVID share (ridge)** | **0.329** | **0.52** | 0.60 |

M3 fails because since 2022 the Prado's monthly totals barely move: the museum runs near capacity, and shows redistribute visitors rather than add them. M4 has the smallest large errors and fills the 5 counted 2026 shows without a published figure. The two interim figures (counts at 31 Dec 2025 for shows still open) are scaled to the full run.

**Payoff model (C, `eval/payoff_model_eval.json`).** Of the candidates, the chosen model — room and run length plus how the 5 most similar past shows (school, genre and period mix) did against their room and length, halved — has the lowest leave-one-out error. A ridge on all candidate features scored 0.231, and adding star power scored 0.247. **Star power** (the Wikipedia reach of the best-known artist), constrained to be non-negative, **gets weight 0**: within a room, shows built around famous names did not draw more visitors. Guadalupe (+72 % vs what its room and length predict) and Veronese (+47 %) did best; Polke and *Reversos* did worst. So the payoff term never rewards fame for its own sake; it rewards content profiles that have drawn people before. The 80 % interval shown to the user is about ×0.7–×1.45.

**What the visitor weight changes (C, `eval/curator_eval.json`, from `build/eval_curator.py`).** The 26 test paintings (normal + hard), a 6-work room at each λ the website offers, compared with the curatorial-only room (λ = 0):

| λ | Mean coherence | Mean expected visitors | vs λ = 0 | Works swapped in (mean) | Rooms changed |
|---|---|---|---|---|---|
| 0 (curatorial only) | 0.579 | 62,000 | — | 0 | 0% |
| 0.1 | 0.577 | 63,300 | +2.1% | 0.54 | 38% |
| **0.2 (website default)** | 0.574 | 64,500 | **+4.0%** | 0.96 | 58% |
| 0.3 | 0.570 | 64,700 | +4.4% | 1.54 | 73% |
| 0.5 (cap) | 0.565 | 65,100 | +5.2% | 2.19 | 77% |

Reading: at the default the visitor term swaps about one work in a little over half the rooms, for +4% expected visitors at a cost of 0.005 coherence; even at the cap the gain is +5%. That is well inside the payoff model's own error (about ±25%), so the slider is a nudge between rooms of similar quality, not a lever on attendance, and the guardrails keep it that way. It also shows that the "at least one discovery" rule rarely binds: on average 5.2–5.3 of the 6 works already have no Wikipedia article, because most of the Prado's collection has none.

The eight example ideas on the website all produce a room (22 to 105 matching works each); at λ = 0.2 the visitor term changes the room in 3 of 8 (one work in *Saints and skulls* and *Court portraits*, four in *Dogs*), and only *Goya's portraits* names an artist, so only it is a single-artist room. Coherence for an idea is measured against the matching set, not against a painting, so it is not comparable with the table above.

**Not evaluated.** The curator's *selection* has no ground truth — no dataset says which rooms are good — so coherence is a design choice, shown next to the λ = 0 room so a curator can judge what the visitor term changed. Gemini's wall text (`pitch.py`) is the product's only free-text output and has **not** been evaluated: no LLM judge or human rating was run on it. It is shown as a draft for a curator to edit, the prompt forbids facts the catalogue record does not give, and the page shows its own plain text first.

### End to end

`eval/cases.csv` has **36 cases**: 20 *normal* (untouched holdout paintings), 6 *hard* (4 anonymous / attributed / copy works and 2 tiny 180-px photos), 6 *review* (details cropped to ~20% of a painting — a curator should look), 4 *out_of_scope* (a gradient, a text screenshot, a bar chart, noise). Two examples: `n01` — `school=Spanish; period=1600-1649; genre=Religious; creator=…`; `o03` — synthetic bar chart, `expected=out_of_scope`. A case is *correct* when the product does the right thing: out-of-scope flagged; review case sent to review; a painting handled automatically with the right school and a date within ±50 years, **or** sent to review when that prediction would have been wrong. The end-to-end run predates component C, so these cases score components A and B and the review rule; the exhibition is evaluated through its payoff model above.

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

The product clearly beats the baseline where it matters for the task — related works and genre — and in time. It does **not** beat the majority guess on the date within ±50 years on this small set (the window 1550–1699 covers half of the Prado), and school is only marginally better: the context hints are hints, not attributions.

### Cost and latency

| | Per request |
|---|---|
| Latency, components A1+A3+B only (local, warm) | median 0.11 s, p95 0.16 s; first request ~2.5 s (model load) |
| Latency, whole request with Gemini (36 cases) | median 1.5 s, p95 11.7 s. The tail comes from free-tier rate limits (HTTP 429, retried with back-off); each call times out after 20 s |
| Gemini motifs (A2) | ≈ 1,350 tokens per uncached request (image + prompt + JSON answer); ≈ **€0.0004** at paid-tier prices ($0.25/M input, $1.50/M output), €0 on the free tier and for cached images |
| Gemini wall text (website) | one text-only call per distinct room, cached in memory (moving the controls back to a room already drafted costs nothing). Prompt ≈ 970–1,150 input tokens (counted on three rooms); the answer is ~250 words, so roughly €0.001 per call at paid-tier prices. Not yet logged; 2–18 s under load, so the page shows its own text first |
| Hosting | Render free plan (512 MB; measured peak ≈ 415 MB locally on macOS) |

At 10 queries a day the Gemini motif bill is about €0.10 a month even at paid-tier prices; caching by image hash makes repeated queries free. If Gemini is down or slow, the request still gets an answer without motifs (status `error: …`, ranking by style only), and the website keeps its own plain text instead of the drafted wall text.

## Operations

**Logged per request** (`logbook.py`, Postgres on Render): image hash and summary (no pixels), five input features, all three components' outputs (context with probabilities, related works, hidden connections, motif tags and their status, the proposed exhibition with its coherence, expected visitors and the λ = 0 comparison), review reasons, confidence, ranking style, model and prompt versions of components A, B and C, latency, tokens, cost, and the user's 👍/👎 (the website's "useful / not useful"). Not logged: rebuilding an exhibition with other controls, exhibitions from an idea (no image, no features to monitor) and the wall-text calls.

**Quality signals** (Monitoring tab in Gradio, and the Monitoring page of the website, both from the same logs): share sent to review, share 👎 of rated requests and mean confidence over time; the predicted-school mix of recent requests; each request's input features over time; the bandit's posterior per ranking style.

**Drift check.** Features: brightness `mean_L`, colour `mean_chroma`, `contrast_rms`, `log_sharpness` and `top_similarity` (how close the best collection match is). Reference: 50 holdout paintings (`eval/reference.csv` → `monitoring/reference_features.csv`). PSI over 5 quantile bins with half-a-count smoothing per bin (without it, one empty bin in a 20-request window alone added ~2 to the PSI). **Alert** when PSI > max(0.25, 2 × the PSI expected from sampling noise): 0.25 is the usual "large shift" level; the noise term (`(bins−1)(1/n_ref + 1/n_cur)`) makes the bar 0.56 for a 20-request window so small windows do not cry wolf, and falls towards 0.25 as the window fills (50 requests: 0.32; at 100 requests 2 × 0.12 = 0.24, so the 0.25 floor applies). We first also watched the model's confidence, but at n = 20 its distribution swung with the mix of schools (PSI 0.62 on normal inputs), so it is a quality signal, not a drift feature.

**Drift demo.** `eval/shifted.csv`: 20 holdout paintings re-photographed "badly" — brightness × 0.35–0.5, colour × 0.3–0.5, Gaussian blur, 560 px, JPEG quality 35 (a phone in a dim gallery). Result: normal inputs PSI 0.06–0.13 on every feature (quiet); shifted inputs PSI 2.6–2.8 on brightness, colour, contrast and sharpness and 0.88 on top similarity (alert). False alarms on the normal set: 0 of 5 features.

**Other alerts:** 👎 share > 40% of ≥ 20 rated requests; > 60% of the window sent to review (the evaluation's normal rate is 45%).

**Keeping the payoff model current.** The visitor model is trained on the shows the Prado counted up to 2025. Each new annual report adds counts. When one is published, the plan is to rerun `build/compile_exhibitions.py` → `build/infer_exhibition_visitors.py` → `build/train_payoff.py` and to check the leave-one-out error against `eval/payoff_model_eval.json` before replacing `assets/payoff.joblib`.

## Failures

12 of 36 decisions were wrong:

| Cause | Component | Cases | Count |
|---|---|---|---|
| Confident but wrong school/date, mostly collapsing to "Spanish, 1600–1649" (a Dutch landscape, a French religious scene, an 18th-c. still life, a 16th-c. altarpiece) | B1 classifier (class imbalance, unseen painter) | n05 n09 n11 n14 n20 h03 h06 | 7 |
| Detail crop not recognised as a fragment (looks like a whole painting to the embedding) | A1 → B hand-off | r01 r05 | 2 |
| Sent to review although right (cost, not risk) | review rule | n16 n18 h01 | 3 |

**Known limits of the exhibition curator.** The payoff model rests on 16 shows and is typically off by about ×1.25, so its estimate is an order of magnitude, not a forecast. It only knows the Jerónimos rooms, so a proposal is always scored as a sala C/D show of 90 days. Most past shows have partial work lists, so "similar past shows" compares content profiles, not checklists. And the Prado's own publications are the only source of counts, so displays in the Villanueva galleries can never be learned from.

What we would fix first:
1. *The school classifier.* Balanced class weights raise balanced accuracy from 0.23 to 0.32, but they lower accuracy and calibration. A hierarchical model (date first, then school given date) or more non-Spanish training data from other open collections would help more.
2. *A fragment/detail detector.* Gemini can say "detail of a larger work".
3. *Motifs in B1.* A2 is not yet in the B1 features, because the collection's motifs come from Wikidata and the uploads' from Gemini. Tagging the collection with Gemini would align both sides.
4. *Evaluating the wall text.* Rate a sample of drafts for invented facts before relying on it.
5. *Logging the wall-text calls,* so their cost appears in the logs.

## Decision

**Review rule** (`pipeline.py`): a case goes to a curator if (a) the best collection match has cosine < 0.40 or Gemini says it is not a painting → *out of scope* (all 70 normal paintings ≥ 0.46, all non-paintings ≤ 0.29); or (b) the best match < 0.65 → *weak match*, the related list is a poor lead (details, fragments, bad photos); or (c) confidence = min(P(school), P(date within ±50 years)) < 0.50. On the threshold sweep (`eval/threshold_sweep.csv`) 0.50 sends 36% of normal paintings to review on confidence alone and the automatically handled ones are right 53% of the time against 24% for the reviewed ones; 0.60 would raise that to 67% but send 61% to review. With the weak-match rule, **45% of normal cases** go to review: at 10 queries a day, **~4–5 cases a day** for a curator. Out-of-scope inputs get no exhibition.

**Go with conditions.** Go as a *research-lead and exhibition-drafting tool*, not as an attribution or attendance-forecasting tool:
1. The related works and hidden connections are the product (same-artist hit@5 0.58 vs 0; genre 0.88 vs 0.62; 45 minutes → seconds). School and date are shown as hints with their probabilities, never written to the catalogue without a curator.
2. Every hidden connection used in an exhibition or publication is verified by a curator (only ~17% of flagged pairs are truly by the same hand — they are leads, which is their purpose).
3. The proposed exhibition is a draft. Its visitor figure is shown with its 80 % interval and the past shows it rests on, and the weight on visitors stays capped at half the score. The wall text is edited by a curator before any use, because it has not been evaluated.
4. The drift alert gates trust: if it fires (e.g. phone photos in poor light), results are treated as unreviewed until the input quality is fixed.
5. Monthly check on fresh holdout works: same-artist hit@5 ≥ 0.5 and live 👎 share ≤ 40%; otherwise retrain or roll back. Retrain the payoff model when a new annual report adds counts, and keep it only if its leave-one-out error does not get worse.
6. **No-go** for automated attribution or dating: on our cases the product does not beat the majority guess on the date within ±50 years. **No-go** for using the visitor estimate as a budget forecast: it is typically off by ×1.25.

## Bonus: reinforcement learning

**The loop.** For each request the bandit (`rl.py`) chooses how the related works are ranked: `style` (by P(same hand)), `iconography` (+ shared motifs) or `serendipity` (+ bonus for other schools or centuries). The curator's 👍/👎 (on the website, "useful / not useful") is logged with the chosen arm; every 30 s (and on each Monitoring refresh) the posterior is rebuilt from the logs; the next request samples from it. The Monitoring tab shows the counts and P(best) per arm, so the change in behaviour is visible: after one 👍 on `iconography` in our local test its posterior mean rose from 0.70 to 0.72 and P(best) from 0.64 to 0.68.

**Reward.** 1 for 👍, 0 for 👎, nothing for unrated requests (silence is not treated as failure). It rewards *lists a curator finds useful*. By accident it can reward attractive images or famous names (a list full of Velázquez gets 👍 for the wrong reason) and it ignores whether a lead later proved true; the true reward — a confirmed attribution or an exhibition — arrives months later and is not observed. On the website the rating sits below the exhibition as well, so a 👍 may partly reward the proposed room rather than the ranking; the bandit only changes the ranking. Our simulator's reward (same painter or a shared Wikidata motif in the top 5) is itself hackable: the `iconography` arm optimises shared motifs directly, which is why it wins the simulation (0.74 vs 0.65 vs 0.43).

**Exploration.** Thompson sampling on Beta posteriors: it explores in proportion to uncertainty, needs no tuning (unlike ε) and keeps exploring cheaply when arms are close. Cost: a user who gets a worse arm still sees a full list of real related works — only the order changes — so the cost of exploring is small; `serendipity` (the worst arm in simulation) is shown ~5% of the time at the start.

**Simulated vs real.** The prior (`assets/bandit_prior.json`, from `build/simulate_bandit.py` on 112 holdout paintings) is worth 10 ratings per arm, so ~10 real ratings outweigh it. Everything learned after that comes from the app's own logs (`rl.real_counts`, shown in the Monitoring tab as "shown (real) / 👍 real / 👎 real"). **[Real-log numbers to add after the live demo traffic.]**

**Risks.** Feedback loop: the arm shown most gets rated most, so a poor early estimate can persist (Thompson sampling mitigates this by still sampling the others). Who rates: a few enthusiastic users, or only unhappy ones, bias the reward; ratings are per request, not per user, so one person can dominate. Calibration: the simulated prior is not calibrated to real curators, which is why it is down-weighted.

## How to run it

Follow SETUP.md. Keys: `GEMINI_API_KEY` (motif reading and wall text; without it the app works, ranks by style only and says so, and the website keeps its own plain text). `uv run python app.py` serves the website at `/` and the Gradio app at `/gradio`; its `/run` endpoint is what `check.py` calls. Everything the app needs is in the repo (`assets/`, 33 MB, plus `data/visitors/` and `data/exhibitions/`); no download at start. The first request after a cold start takes ~2–3 s (model load); Render's free plan also needs ~1 minute to wake after 15 minutes idle.

Rebuilding (not needed to run or grade):
- *Vision and tabular assets:* the `build/` scripts read the local copy of the Prado data in `data/source/` (git-ignored, 1.2 GB): `export_onnx.py`, `quantise_onnx.py`, `make_collection.py`, `train_tabular.py`, `make_eval_inputs.py`, `simulate_bandit.py`.
- *Exhibition data and payoff model:* `build/compile_exhibitions.py` → `build/infer_exhibition_visitors.py` → `build/train_payoff.py`, from `data/exhibitions/` and `data/visitors/`. `build/eval_curator.py` measures what the visitor weight changes (`eval/curator_eval.json`).
- *Website example:* `build/make_site_example.py` regenerates the precomputed example the website opens with (`site/example.json`). `design/site/` holds the static design prototype the website was built from.

## AI use

Claude (Anthropic) helped write code (porting the MdP vision code, the pipeline, evaluation, monitoring views, the bandit, the exhibition curator and payoff model, the idea mode, the website and the wall-text call) and drafted parts of this report. All numbers come from the committed evaluation files; design decisions (holdout, thresholds, the ±50-year date tolerance, removing confidence from the drift features, the curator's guardrails and the cap on the visitor weight) were reviewed by the team. At run time, Gemini drafts the website's exhibition title and wall text, and the page labels them as drafted by Gemini.
