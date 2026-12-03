"""Lead Scoring Arena — a lightweight Streamlit tour of the decision.

Four views: a lead explorer, the probability-vs-expected-value priority queue,
the policy arena against the oracle, and a live what-if. Everything runs off the
generated funnel in ``data/`` and the models fit on the fly (seconds on 2 cores).

Run with:  make run
"""

from __future__ import annotations

import streamlit as st

from src.config import get_config
from src.evaluation.comparison import POLICY_LABELS, run_arena
from src.generate.funnel import build_funnel, load_funnel

st.set_page_config(page_title="Lead Scoring Arena", page_icon="🎯", layout="wide")


@st.cache_resource
def _load():
    cfg = get_config()
    try:
        tables = load_funnel()
    except FileNotFoundError:
        tables = build_funnel(cfg)
    arena = run_arena(tables, cfg, test_size=0.4)
    return cfg, tables, arena


cfg, tables, arena = _load()
test = arena.test.copy()
test["p_hat"] = arena.p_hat
test["ltv_hat"] = arena.ltv_hat
test["ev_hat"] = arena.ev_hat

st.title("🎯 Lead Scoring Arena")
st.caption(
    "Your highest-probability leads are the wrong ones to call first. "
    "Rank by expected value, not probability of a yes."
)

view = st.sidebar.radio(
    "View",
    ["Lead explorer", "Priority queue", "Policy arena", "What-if"],
)
econ = cfg.economics
st.sidebar.markdown(
    f"**Economics**\n\nmargin = {econ.margin:.0%}  \ncontact cost = ${econ.contact_cost:,.0f}"
)


def _ev(p: float, ltv: float) -> float:
    return p * ltv * econ.margin - econ.contact_cost


if view == "Lead explorer":
    st.subheader("Inspect a lead")
    lead = st.selectbox("Lead id", test["lead_id"].head(500))
    row = test[test["lead_id"] == lead].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("P(convert)", f"{row['p_hat']:.1%}")
    c2.metric("E[LTV | convert]", f"${row['ltv_hat']:,.0f}")
    c3.metric("Expected value", f"${row['ev_hat']:,.0f}")
    st.write(
        row[
            [
                "industry",
                "company_size_band",
                "region",
                "seniority",
                "source",
                "channel",
                "engagement_score",
                "qualification_score",
            ]
        ]
    )

elif view == "Priority queue":
    st.subheader("Who to call first — probability vs expected value")
    k = st.slider("Weekly capacity (leads worked)", 10, len(test), arena.headline_k, step=10)
    by_prob = test.sort_values("p_hat", ascending=False).head(k)
    by_ev = test.sort_values("ev_hat", ascending=False).head(k)
    moved = set(by_ev["lead_id"]) - set(by_prob["lead_id"])
    c1, c2 = st.columns(2)
    c1.metric("Captured value — probability queue", f"${arena.true_v[by_prob.index].sum():,.0f}")
    c2.metric("Captured value — expected-value queue", f"${arena.true_v[by_ev.index].sum():,.0f}")
    st.caption(
        f"{len(moved):,} of the top {k:,} leads differ between the two queues "
        f"({len(moved) / k:.0%} reshuffle)."
    )
    st.dataframe(
        by_ev[["lead_id", "company_size_band", "p_hat", "ltv_hat", "ev_hat"]]
        .rename(columns={"p_hat": "P(convert)", "ltv_hat": "E[LTV]", "ev_hat": "EV"})
        .reset_index(drop=True)
    )

elif view == "Policy arena":
    st.subheader("Realized value captured vs the oracle")
    curve = arena.summary.pivot_table(
        index="capacity_frac", columns="label", values="captured_value"
    )
    order = [POLICY_LABELS[p] for p in ["oracle", "expected_value", "probability", "random"]]
    st.line_chart(curve[[c for c in order if c in curve.columns]])
    st.dataframe(arena.summary_at().round(3))

else:  # What-if
    st.subheader("What-if: move one lead's inputs and watch its expected value")
    p = st.slider("P(convert)", 0.0, 1.0, 0.2, 0.01)
    ltv = st.slider("E[LTV | convert]", 500, 200_000, 20_000, 500)
    ev = _ev(p, float(ltv))
    c1, c2 = st.columns(2)
    c1.metric("Expected value", f"${ev:,.0f}")
    rank = int((arena.ev_hat > ev).sum()) + 1
    c2.metric("Rank in the current queue", f"#{rank:,} of {len(test):,}")
    st.caption(
        "A high probability with a small LTV ranks far below a rare, large account — "
        "which is exactly the point."
    )
