"""The funnel links up and conserves counts; the truths are recoverable."""

from __future__ import annotations


def test_one_row_per_lead(tables, cfg):
    prospects = tables["prospects"]
    assert len(prospects) == cfg.n_prospects
    assert prospects["lead_id"].is_unique
    assert len(tables["qualification"]) == cfg.n_prospects
    assert len(tables["conversion"]) == cfg.n_prospects


def test_every_child_links_to_a_prospect(tables):
    ids = set(tables["prospects"]["lead_id"])
    for name in (
        "marketing",
        "activities",
        "qualification",
        "opportunities",
        "conversion",
        "sales",
    ):
        child_ids = set(tables[name]["lead_id"])
        assert child_ids <= ids, f"{name} has lead_ids not in prospects"


def test_pursued_iff_qualified(tables):
    qualified = tables["qualification"].set_index("lead_id")["qualified"]
    conv = tables["conversion"].set_index("lead_id")
    assert (conv["pursued"] == qualified.loc[conv.index]).all()
    # contacts happen only for pursued leads
    assert (conv.loc[~conv["pursued"], "n_contacts"] == 0).all()
    assert (conv.loc[conv["pursued"], "n_contacts"] >= 1).all()


def test_activities_conserve_contacts(tables):
    conv = tables["conversion"]
    activities = tables["activities"]
    assert len(activities) == int(conv["n_contacts"].sum())
    # every contacted lead is a pursued lead
    pursued_ids = set(conv.loc[conv["pursued"], "lead_id"])
    assert set(activities["lead_id"]) <= pursued_ids


def test_opportunities_only_for_qualified(tables):
    qualified_ids = set(tables["qualification"].query("qualified")["lead_id"])
    opp_ids = set(tables["opportunities"]["lead_id"])
    assert opp_ids <= qualified_ids
    assert len(tables["opportunities"]) == len(qualified_ids)


def test_sales_only_for_converted(tables):
    converted_ids = set(tables["conversion"].query("converted")["lead_id"])
    sale_ids = set(tables["sales"]["lead_id"])
    assert sale_ids <= converted_ids
    # every converted customer realizes at least one order
    assert sale_ids == converted_ids


def test_closed_won_matches_conversion(tables):
    conv = tables["conversion"].set_index("lead_id")["converted"]
    opp = tables["opportunities"]
    won = opp[opp["stage"] == "Closed Won"]
    assert conv.loc[won["lead_id"]].all()
    assert (opp["is_won"] == conv.loc[opp["lead_id"]].to_numpy()).all()


def test_no_nulls_in_key_columns(tables):
    p = tables["prospects"]
    for col in ("true_propensity", "true_ltv", "promise", "engagement_score"):
        assert p[col].notna().all()
    assert (p["true_ltv"] > 0).all()
    assert p["true_propensity"].between(0, 1).all()
