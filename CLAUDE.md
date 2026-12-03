# CLAUDE.md — lead_scoring_arena

Guidance for Claude Code (and any agent) working in this repo. Read before writing code.

---

## 1. What this project is

An educational **"101" portfolio project** that builds a lead-scoring **arena** on a fully
**synthetic but causally coherent sales funnel** and uses it to prove one decision-theoretic claim:

> Ranking leads by **conversion probability** is the wrong objective under a contact-capacity
> limit. It floods a scarce team with cheap, easy, low-value wins and starves the slow, rare,
> high-value accounts that carry the revenue. Rank by **expected value** instead and the same
> headcount captures far more realized value.

**The decision score (the whole point):**

```
EV = P(convert) · E[LTV | convert] · margin − contact_cost
```

The funnel walks a cohort through real stages — **Prospect → Contact history → Conversion →
Customer → Sales** — and **plants, on every prospect, a true conversion propensity AND a true
lifetime value**. Because the truth is known by construction, every model and every ranking
policy is scored against an **oracle** that ranks by the planted truth (the ceiling). The central
claim is therefore *measured*, not asserted.

**Deliberate design tension — remember this everywhere:** ease and value are **weakly or
negatively aligned**. Small accounts convert fast and cheap; enterprise accounts convert slowly
and rarely but are worth multiples more. If you ever make `true_propensity` and `true_ltv`
positively correlated, the project's thesis collapses — that misalignment is the engine.

Format: GitHub repo with a data generator, 6 Jupyter notebooks, a `src/` library, and a Streamlit
app. Audience: data scientists who reach for a conversion classifier when asked to "score the leads."

---

## 2. Status — built and green

The full project exists and `make ci` is green: the `src/` library, `config/settings.yaml`,
24 passing tests, all six notebooks (executed, with outputs), the Streamlit app, and 17
figures + 17 JSON files in `outputs/`. The PRD (`.llm/PRD_lead_scoring_arena.md`) remains the
spec of record; this file governs day-to-day work.

Headline results at the tuned config (full scale, ~40% held-out test): misalignment Spearman
≈ **−0.36**; propensity recovery ρ ≈ **0.61** (Brier 0.22, ECE 0.02); LTV recovery ρ ≈ **0.79**;
at 5% capacity expected-value ranking captures **~56%** of the oracle vs **~19%** for
probability-only (**≈2.9×**), with a **~97%** top-decile reshuffle.

**Data dependency:** notebooks and the app read `data/` (git-ignored). Run `make generate`
before `make notebooks` or `make run`. The config is tuned — change coefficients in
`config/settings.yaml` deliberately and re-run `make test`, which pins the headline claims.

---

## 3. Commands

Use the Makefile; it wraps `uv`. Never call `pip` or a bare `python` — always `uv run`.

| Command | What it does |
|---|---|
| `make setup` | First-time: install `uv`, `uv sync --all-extras`, register the Jupyter kernel |
| `make sync` | `uv sync --all-extras` |
| `make generate` | Build the synthetic funnel: `uv run python -m src.generate.funnel` → `data/` |
| `make lint` | `format` + `check` + `typecheck` (run before every commit) |
| `make format` | `uv run ruff format src/ tests/ app/` |
| `make check` | `uv run ruff check --fix src/ tests/ app/` |
| `make typecheck` | `uv run ty check src/` |
| `make test` | `uv run pytest` |
| `make test-cov` | pytest with coverage |
| `make notebooks` | Execute all `notebooks/0*.ipynb` (nbconvert, 240 s timeout each) |
| `make run` | Streamlit app on port 8501 |
| `make lab` | JupyterLab, no-browser, port 8888 |
| `make ci` | `sync` + `lint` + `test` (what CI runs) |
| `make dev` | `lint` + `test` (fast local loop) |

Definition of done for any change: **`make lint` and `make test` pass with zero errors.**
`make generate` must succeed before running notebooks or the app (they read `data/`).

---

## 4. Architecture & data flow

```
config/settings.yaml   ──▶  src/config.py  ──▶  everything (cohort sizes, distributions,
                                                 latent-truth params, funnel rates, capacity,
                                                 margins, costs, seeds)

src/schema.py          pydantic v2 models for every table (typed, documented)

src/generate/          THE SYNTHETIC FUNNEL — the core deliverable
  prospects.py         lead master records + PLANTED true_propensity & true_ltv (misaligned)
  marketing.py         campaign responses + social-media lead gen (feeds latent truths)
  activities.py        calls/emails/visits — contact = CONFOUNDED TREATMENT (uplift, dim. returns)
  qualification.py     BANT + rejection — rejected leads are CENSORED (selection bias)
  opportunities.py     CRM stages: MQL → SQL → Opp → Proposal → Won/Lost
  conversion.py        pursued lead → customer (true propensity + contact uplift, time window)
  sales.py             orders/renewals/expansion/churn → REALIZED LTV (BG/NBD-/Gamma-Gamma-like)
  funnel.py            orchestrates the pipeline; emits linked tables to data/

src/models/
  propensity.py        calibrated P(convert | features)
  ltv.py               two-part / hurdle E[LTV | convert]
  expected_value.py    EV = P · LTV · margin − contact_cost  (the decision score)
  baselines.py         random, probability-only, LTV-only, rule-based (BANT)

src/policy/
  ranking.py           capacity-constrained prioritization (top-K the team can work)
  oracle.py            planted-truth optimal ranking — the ceiling

src/evaluation/
  captured_value.py    realized value captured vs the oracle, by policy & capacity
  calibration.py       reliability of P(convert)
  gains.py             cumulative VALUE / gains curves (value, not response)
  comparison.py        arena harness across policies

src/visualisation.py   shared plotting helpers
app/streamlit_app.py   lead explorer · priority queue · policy arena · what-if
notebooks/01..06       narrative build-up (see §7)
```

**Dependency direction:** `config → schema → generate → models → policy → evaluation → (notebooks,
app)`. Keep it one-way. Notebooks and the app consume `src/`; never put logic that belongs in
`src/` inside a notebook or the app.

---

## 5. Domain invariants — the contract (do not break these)

These are asserted in tests. Treat them as the spec.

- **Planted truths exist on every prospect:** `true_propensity` ∈ [0,1] and `true_ltv` > 0 (heavy-
  tailed, lognormal). They are ground truth, visible to the oracle and tests, and **must never leak
  as features** into the propensity/LTV/EV models.
- **Ease ⟂ value:** `corr(true_propensity, true_ltv)` is weakly or negatively aligned, as configured.
  (`test_truth_structure.py`.)
- **Funnel integrity:** every activity, opportunity, and sale links back to a prospect; stage counts
  conserve. (`test_generate.py`.)
- **Contact is a treatment, not a feature:** contact carries a real diminishing-returns uplift on
  conversion, but the *amount* of contact was allocated by the lead's apparent promise → confounded.
  Honest modeling estimates uplift; naive "more calls ⇒ convert" conflates effort with lead quality.
- **Rejected leads are censored:** rejected/disqualified leads get no further contact and no observed
  conversion outcome → training labels exist only for pursued leads (selection bias). Ignoring it
  measurably biases estimates. (`test_selection_bias.py`.)
- **Calibration matters because P is multiplied by value.** A miscalibrated P corrupts EV.
- **Oracle = ceiling.** Policies are scored as realized value captured *relative to the oracle*.
- **Report VALUE, not AUC.** The headline metrics are captured value vs capacity and value-gains
  curves — not AUC/ROC. AUC measures ranking of yes/no, which is the wrong objective here.
- **EV beats probability under capacity K** is asserted (`test_ev_beats_prob.py`), as is propensity
  recovery (`test_propensity.py`) and LTV recovery (`test_ltv.py`).
- **"Never rank by probability" is wrong too.** Probability ranking is fine when leads are roughly
  equal-value or value is unknowable. The real rule is *rank by expected captured value*, which
  reduces to probability when value is constant. Notebook 06 must say this.

---

## 6. Conventions

- **Python 3.11+.** Package & env manager: **`uv`** (lockfile `uv.lock` committed).
- **Typing:** pydantic v2 (`pydantic`, `pydantic-settings`) for all table schemas and config; type-
  check with **`ty`** (`make typecheck`). Prefer explicit, documented models over bare DataFrames at
  boundaries.
- **Lint/format:** `ruff`, line-length 99, rules `E,F,W,I,UP,N,B,A,SIM,PTH`, `E501` ignored. `PTH`
  is on → **use `pathlib`, not `os.path`**.
- **Reproducibility is mandatory.** Every stochastic step takes a seed from `config/settings.yaml`.
  Pass explicit `numpy` `Generator`s (`np.random.default_rng(seed)`); never rely on global RNG state.
  Generation and splits must be deterministic so the asserted results are stable.
- **Config-driven, no magic numbers.** Cohort sizes, distributions, funnel rates, capacity, margins,
  costs, and seeds live in `config/settings.yaml`, loaded via `src/config.py`. Don't hardcode them in
  generators, models, or notebooks.
- **Synthetic only.** No external data, no API, no keys, no network, no privacy concerns. If a task
  seems to need external data, it's wrong — generate it. Optional `lifetimes` (BG/NBD, Gamma-Gamma)
  and `shap` are the only "extras", installed via `uv sync --all-extras`; both are open-source/keyless.
- **CPU-only, 2 cores / 8 GB.** Scale is tens of thousands of prospects. Keep generation and model
  fitting to seconds–minutes. Multi-table funnel in pandas; parquet via `pyarrow` for data on disk.
- **Data location:** generated tables go to `data/` (git-ignored); figures to `outputs/figures/`,
  the numbers behind them to `outputs/data/`.
- **Every figure goes through `viz.save_fig(fig, stem, data=...)`** (from `src/visualisation.py`),
  which writes the PNG and, when `data` is given, the matching JSON. Use the shared style
  (`viz.setup()`) and the fixed `viz.POLICY_COLORS` so a policy keeps its colour across charts.
  Keep the **total figure count ≤ 19** (currently 17); charts must be legible — large fonts,
  readable labels, colorblind-safe palette.

---

## 7. Notebooks

Six notebooks tell the story in order; each must execute end-to-end in **< 4 minutes** on 2 cores
(`make notebooks` enforces a 240 s timeout). Keep heavy logic in `src/`; notebooks orchestrate,
narrate, and plot.

1. `01_the_funnel_and_the_truth` — build the funnel; reveal the planted truths & their misalignment.
2. `02_who_are_the_leads` — EDA; surface the two traps (censored rejects, promise-allocated contact).
3. `03_will_they_convert` — calibrated probability model; confirm propensity recovery; selection bias.
4. `04_what_are_they_worth` — two-part LTV model; LTV recovery; heavy tail; optional BG/NBD cross-check.
5. `05_who_to_call_first` — **the showpiece**: EV vs probability vs LTV-only vs BANT vs random, scored
   against the oracle under capacity; show the top-decile reshuffle.
6. `06_the_decision_in_production` — the honest framework: EV under capacity, contact-as-treatment
   (→ `causal_inference_101`), selection-aware training, LTV as a range (→ `prediction_intervals_arena`),
   consent/fairness/cost-to-serve; when probability ranking *is* fine.

---

## 8. Testing

Tests encode the claims — they are the project's credibility. Keep them meaningful, not cosmetic.

- `test_generate.py` — tables link up; funnel conserves counts; truths recoverable.
- `test_truth_structure.py` — planted ease-vs-value misalignment holds.
- `test_propensity.py` — classifier recovers ranking of true propensity.
- `test_ltv.py` — LTV model recovers ranking of true value.
- `test_ev_beats_prob.py` — under capacity K, EV ranking captures more realized value than prob-only.
- `test_selection_bias.py` — ignoring rejected-lead censoring measurably biases the estimate.

When you change a generator or model, re-run the relevant assertion test and keep it green; if an
invariant genuinely must change, change the test deliberately and say why in the commit.

---

## 9. Guardrails — do / don't

**Do**
- Keep the propensity↔value misalignment intact.
- Route all randomness and parameters through config + seeds.
- Put reusable logic in `src/`; import it from notebooks and the app.
- Measure policies against the oracle in *value* terms.

**Don't**
- Leak `true_propensity` / `true_ltv` (or anything derived from them) into model features.
- Make ease and value positively correlated.
- Treat contact count as a clean feature, or train on pursued leads as if rejects didn't exist.
- Report AUC as the headline result.
- Add external data sources, network calls, API keys, or GPU dependencies.
- Overstate the "captures X% more value" figure as universal — it's planted and illustrative; the
  transferable point is the *objective* (EV under capacity), not the multiple.

---

## 10. Token discipline

- **Caveman mode: ON.** Terse, code-first replies; minimal prose unless asked to explain.
- Prefer small, focused diffs; one concern per change.
- `/compact` at notebook boundaries to keep context lean.

---

## Cross-links (sibling [Dima806](https://github.com/Dima806) projects)

The PRD names `causal_inference_101`; the actual repo is **`causal_ml_101`** — use that.

- [causal_ml_101](https://github.com/Dima806/causal_ml_101) — contact is a **treatment**, not a feature.
- [prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena) — carry **LTV as a range**, not a point.
- [market_basket_arena](https://github.com/Dima806/market_basket_arena) — acts on existing high-value customers; this acts on acquisition.
- [metrics_101](https://github.com/Dima806/metrics_101) — a ranking metric (AUC) is **not** the business objective; report captured value.
- [calibration_arena](https://github.com/Dima806/calibration_arena) — calibration matters because P is **multiplied by value**.
- [threshold_lab](https://github.com/Dima806/threshold_lab) — turning a probability into an action (the decision step).

The README's "Related projects" section carries these same links with one-line descriptions.
