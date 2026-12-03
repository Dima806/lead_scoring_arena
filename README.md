# lead_scoring_arena

**Lead Scoring 101: your highest-probability leads are the wrong ones to call first.**

A hands-on arena built on a fully **synthetic but causally coherent** sales funnel —
Prospect → Contact history → Conversion → Customer → Sales — where every lead carries
a **planted true conversion propensity** and a **planted true lifetime value**. Because
the truth is known by construction, every model and every ranking policy can be scored
against an **oracle** that knows it.

The point it proves, measured rather than asserted:

> A sales team's scarce resource is the **time to work leads**, not leads. Ranking the
> queue by **conversion probability** — the universal practice — spends that scarce
> capacity on cheap, easy, low-value wins and starves the slow, rare, high-value
> accounts that carry the revenue. Rank by **expected value** instead and the same
> headcount captures far more realized value.

```
EV = P(convert) × E[LTV | convert] × margin − contact_cost
```

Everything runs on **2 CPU cores / 8 GB** with no GPU, no external data, no API keys.

---

## The result

Fit a calibrated probability model and a lifetime-value model on the funnel, impose a
weekly contact capacity, and rank the queue by each policy. Measured against the oracle
ceiling at **5% capacity** (the headline numbers from the notebooks):

| Policy | Share of the oracle's value captured |
|---|---|
| Oracle (planted truth) | 100% |
| **Expected value** | **56%** |
| LTV only | 56% |
| BANT rule | 41% |
| **Probability only** | **19%** |
| Random | 18% |

**Expected-value ranking captures ~2.9× the value that probability ranking does** —
and a well-built, calibrated probability model (which here captures barely more than
random) is not broken: it answers *who is most likely to say yes* accurately, and is
then used to answer *who should I call first*, a different question with a different
answer. **97%** of the probability model's top-decile leads are not in the value
top-decile at all.

![Captured value vs capacity](outputs/figures/05_captured_vs_capacity.png)

The engine of the whole result is a **deliberate misalignment** between ease and value
(Spearman ρ ≈ **−0.36**): small accounts convert easily and cheaply, enterprise accounts
convert rarely but are worth multiples more, and value is heavy-tailed (the top 10% of
accounts hold **45%** of the value).

![The reshuffle](outputs/figures/05_reshuffle.png)

---

## Quickstart

```bash
make setup       # install uv, sync deps (+ extras), register the Jupyter kernel
make generate    # build the synthetic funnel into data/  (~0.5s for 20k prospects)
make test        # 24 assertions: funnel integrity + every headline claim
make notebooks   # execute all six notebooks (~45s total, <4 min each)
make run         # launch the Streamlit app
```

`make ci` runs `sync → lint → test`. `make lint` runs ruff format, ruff check, and `ty`.

---

## What's inside

**The synthetic funnel** (`src/generate/`) — a seeded, causally coherent generator that
emits seven linked tables and plants the two truths on every lead:

- `prospects` — lead master records + **planted** `true_propensity` & `true_ltv` (misaligned)
- `marketing` — campaign responses + social lead generation
- `activities` — calls/emails/visits; contact is a **confounded treatment**, not a feature
- `qualification` — BANT + rejection; rejected leads are **censored** (selection bias)
- `opportunities` — the CRM pipeline (MQL → SQL → Opportunity → Proposal → Won/Lost)
- `conversion` — pursued lead → customer (true propensity + contact uplift)
- `sales` — orders/renewals/churn → **realized LTV**

**The models and decision layer** (`src/models/`, `src/policy/`, `src/evaluation/`) — a
calibrated conversion model, a two-part (hurdle) LTV model, the expected-value score, the
baselines (random, probability-only, LTV-only, BANT), the capacity-constrained ranking,
the planted-truth oracle, and the arena harness that scores captured value vs the oracle.

**Six notebooks** that build the argument end to end:

| # | Notebook | What it shows |
|---|---|---|
| 01 | The Funnel and the Truth | build the funnel; reveal the planted truths and their misalignment |
| 02 | Who Are the Leads | EDA; the two traps — censored rejects, promise-allocated contact |
| 03 | Will They Convert | a calibrated probability model (Brier 0.22, ECE 0.02; recovers ρ≈0.61) |
| 04 | What Are They Worth | a two-part LTV model (recovers ρ≈0.79); the heavy tail |
| 05 | **Who to Call First** | the showpiece — EV vs probability against the oracle under capacity |
| 06 | The Decision in Production | contact as treatment, LTV as a range, when probability ranking *is* fine |

Each figure is saved to `outputs/figures/*.png` and the numbers behind it to
`outputs/data/*.json`.

**A Streamlit app** (`app/streamlit_app.py`) — lead explorer, the probability-vs-EV
priority queue, the policy arena, and a live what-if.

---

## Repository layout

```
config/settings.yaml   every tunable: cohorts, distributions, truths, rates, capacity, costs, seeds
src/
  config.py            typed (pydantic) config loaded from the YAML
  schema.py            pydantic row-models for every table
  generate/            the synthetic funnel (prospects … funnel orchestrator)
  models/              propensity, ltv, expected_value, baselines
  policy/              ranking (top-K), oracle (the ceiling)
  evaluation/          captured_value, calibration, gains, comparison (arena)
  visualisation.py     shared chart style + PNG/JSON export
notebooks/             01 … 06
app/streamlit_app.py   the interactive tour
tests/                 funnel integrity + each headline claim, asserted
outputs/figures/*.png  figures   |   outputs/data/*.json  the numbers behind them
```

---

## Why it's all synthetic

The whole project depends on knowing each lead's *true* conversion propensity and *true*
lifetime value, so ranking policies can be scored against an oracle — which real CRM data
can never provide (you only observe outcomes for the leads you pursued, and value only for
those who converted). The generator's assumptions — heavy-tailed value, ease-versus-value
misalignment, contact confounding, rejection censoring — are stated plainly and drawn from
how real funnels behave. The takeaway is a **decision-theoretic fact** (rank by expected
value under capacity when value varies), so it transfers regardless of the exact numbers.

---

## Related projects

Part of the [Dima806](https://github.com/Dima806) "101 / arena" series. The ones this
project leans on:

- [causal_ml_101](https://github.com/Dima806/causal_ml_101) — causal ML and where (not) to use it. Here: **sales contact is a treatment, not a feature** — its allocation was driven by a lead's apparent promise.
- [prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena) — five honest ways to put an uncertainty range on a regression. Here: **carry lifetime value as a range, not a point**.
- [market_basket_arena](https://github.com/Dima806/market_basket_arena) — acting on existing high-value customers; the retention-side sibling to this acquisition-side project.
- [metrics_101](https://github.com/Dima806/metrics_101) — the classification numbers everyone reports and few can defend. Here: **a ranking metric like AUC is not the business objective** — report captured value.
- [calibration_arena](https://github.com/Dima806/calibration_arena) — five probability-calibration methods. Here: calibration matters because the probability is **multiplied by value**.
- [threshold_lab](https://github.com/Dima806/threshold_lab) — turning a probability into an action, the decision step most tutorials skip.

---

## License

[Apache-2.0](LICENSE).
