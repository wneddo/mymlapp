import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
from lets_plot import *

# 1. Initialize lets-plot
LetsPlot.setup_html()

HERE = Path(__file__).parent

st.set_page_config(page_title="C-Store Shopper Segments", layout="wide")

# Numeric features carried in segment_sample.csv (labels for display)
FEATURE_LABELS = {
    "GRAND_TOTAL_AMOUNT": "Basket total ($)",
    "ITEM_COUNT": "Items in visit",
    "TRANSACTION_COUNT": "Transaction count",
    "TENDER": "Tender amount ($)",
    "CHANGE": "Change ($)",
    "DISCOUNT_AMOUNT": "Discount ($)",
    "QUANTITY": "Quantity",
    "CHAIN_SIZE": "Store chain size",
    "census_median_home_value": "Census median home value",
    "census_vacancy_rate": "Census vacancy rate",
    "poverty_rate": "ZIP poverty rate",
    "median_household_income": "Median household income",
    "median_family_income": "Median family income",
    "pct_over_21": "% over 21",
    "afternoon_spend_share": "Afternoon spend share",
    "alcohol_spend_share": "Alcohol spend share",
    "txn_x_poverty": "Txns x poverty",
    "cash_vs_peers": "Cash vs peers",
    "stability_vs_peers": "Stability vs peers",
    "median_home_value": "Median home value",
    "pct_drive_alone": "% drive alone",
    "nearby_traffic": "Nearby traffic",
    "road_class": "Road class",
    # store-level features from challenges 4 + 5 (recomputed on Mountain West data)
    "avg_transaction_value": "Avg transaction value ($)",
    "fuel_revenue_share": "Fuel revenue share",
    "loyalty_penetration": "Loyalty penetration",
    "F1_DISCOUNT_ITEM_RATE": "Discounted line rate",
    "UNIQUE_SHOPPERS": "Unique shoppers (store)",
    "F2_REPEAT_SHOPPER_RATE": "Repeat shopper rate",
    "items_per_basket": "Items per basket",
    "products_per_day": "Products per day",
    "pct_ebt": "EBT payment share",
    "avg_qty": "Avg quantity per line",
    "avg_discount": "Avg discount ($)",
    "pct_cat_fuel": "% lines: fuel",
    "pct_cat_services": "% lines: services",
    "pct_cat_merchandise": "% lines: merchandise",
    "pct_cat_lottery": "% lines: lottery",
    "pct_cat_foodservice": "% lines: foodservice",
    "discount_pct": "Discount usage (discount_pct)",
    "item_lines": "Item lines (store)",
    "median_basket_size": "Median basket size",
    "store_txn_count": "Store transaction count",
    "region_dominant_payment_share": "Region dominant payment share",
    "store_dominant_payment_share": "Store dominant payment share",
    "store_region_payment_gap": "Store vs region payment gap",
    "region_avg_txn_per_store": "Region avg txns/store",
    "region_avg_traffic": "Region avg traffic",
    "traffic_relative_txn": "Traffic-relative txn index",
    "store_discount_qty": "Store discounted units",
    "traffic_per_discount_qty": "Traffic per discounted unit",
}
FEATURES = list(FEATURE_LABELS)


# 2. Load the pre-scored sample (cached so it doesn't reload on every click)
@st.cache_data
def load_data():
    df = pd.read_csv(HERE / "segment_sample.csv")
    df["segment"] = df["prediction"].astype(int).map(lambda c: f"Segment {c}")
    return df


df = load_data()


@st.cache_resource
def segment_stats(df):
    counts = df["segment"].value_counts().sort_index()
    means = df.groupby("segment")[FEATURES].mean()
    mu = df[FEATURES].mean()
    sd = df[FEATURES].std(ddof=0).replace(0, 1.0)
    return counts, means, mu, sd


counts, means, mu, sd = segment_stats(df)


@st.cache_resource
def load_model():
    import pickle

    try:
        with open(HERE / "model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None


MODEL = load_model()

# --- My written insights --------------------------------------
# Each text appears under its chart in the app. Rewrite them in your own words.
INSIGHTS = {
    "segment_sizes": (
        "The sample is stratified (~6,100 shoppers per segment) so every segment "
        "is well represented. In the full population the shares are very "
        "different: 25.2% / 50.2% / 24.6% — Segment 1, the Mainstream Mountain-West "
        "Regulars, is the largest, while the two actionable archetypes — the "
        "desert-Southwest value segment and the affluent enclaves — each cover "
        "about a quarter of shoppers."
    ),
    "feature_explorer": (
        "The dropdown lists only the model's ten most important features — "
        "and not one of them is a basket trait. What separates shoppers is "
        "where their stores sit: income, poverty, home values, vacancy and "
        "road traffic. Basket size and spend barely register in the model, "
        "which is why the segments read as store-area archetypes rather "
        "than shopping styles."
    ),
    "feature_importance": (
        "The model's own ranking of what mattered. Geography and area "
        "demographics dominate: store-area traits beat basket behavior, which "
        "is why the segments act as store-area archetypes rather than distinct "
        "basket types."
    ),
}

st.title("C-Store Shopper Segments — Mountain West")
st.caption(
    "Unsupervised Random Forest (Breiman proximities) + Ward clustering, "
    "scored with a distilled Spark model over 8,013,141 shoppers "
    "(Oct 2024 - Sep 2026). This app ships with a stratified sample of "
    f"{len(df):,} of those shoppers and their cluster assignments."
)

with st.expander("Model overview — feature table (X) and target (Y)"):
    st.markdown(
        "**Business question:** which Mountain West convenience-store shoppers "
        "should be targeted differently, and how?\n\n"
        "**X (features):** one row per shopper's sampled visit — 65 features "
        "built in Databricks (basket attributes, store context, ZIP/PUMA area "
        "demographics, and Challenge 4/5 store operations), then pruned by a "
        "feature-importance selection step down to the 20 features the final "
        "model actually trains on. Saved as `challenge6_x_table` plus "
        "`challenge6_store_features` in Unity Catalog.\n\n"
        "**Y (target):** a segment assignment (0/1/2) for all 8,013,141 "
        "shoppers (100% of the cohort). Unsupervised random-forest "
        "proximities (Breiman) + Ward clustering on a 39,959-shopper sample, "
        "scaled to the population with a distilled Spark "
        "RandomForestClassifier (`customer_segments_4tb`).\n\n"
        "**Unique insight:** the model separated shoppers mainly by *where "
        "and in what kind of store* they shop — geography and area "
        "demographics, not basket behavior. See the Insights tab for the "
        "three personas and what to do about each."
    )


# Render a lets-plot figure inside Streamlit (no extra libraries needed)
def show(plot, height=420):
    components.html(plot.to_html(), height=height, scrolling=True)


# --- Overview ---------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Shoppers sampled", f"{len(df):,}")
c2.metric("Segments", df["segment"].nunique())
c3.metric("Avg basket ($)", f"{df['GRAND_TOTAL_AMOUNT'].mean():.2f}")
c4.metric("Avg items / visit", f"{df['ITEM_COUNT'].mean():.1f}")

sizes = counts.rename_axis("segment").reset_index(name="shoppers")
show(
    ggplot(sizes, aes("segment", "shoppers", fill="segment"))
    + geom_bar(stat="identity")
    + ggtitle("Segment sizes (stratified sample)")
)
st.markdown(INSIGHTS["segment_sizes"])

# --- Tabs -------------------------------------------------------------------
tab_explore, tab_profiles, tab_insights, tab_predict = st.tabs(
    ["Feature explorer", "Segment profiles", "Insights", "Predict a shopper"]
)


# --- Feature explorer ------------------------------------------------------
with tab_explore:
    # Dropdown limited to the model's top 10 features by importance
    if MODEL is not None:
        _imp = (
            pd.Series(MODEL["model"].feature_importances_, index=MODEL["features"])
            .sort_values(ascending=False)
        )
        TOP_FEATURES = [c for c in _imp.index if c in FEATURE_LABELS][:10]
    else:
        # no model shipped: rank by how much each feature separates the segments
        TOP_FEATURES = (
            ((means - mu).abs() / sd).max(axis=0).sort_values(ascending=False).index[:10].tolist()
        )
    st.caption("The dropdown lists the model's 10 most important features.")
    with st.expander("How to read these charts"):
        st.markdown(
            "**Violin** — one shape per segment; the shape is widest where "
            "most of that segment's shoppers sit on the feature. A violin "
            "that stretches higher than the others means that segment's "
            "shoppers occupy a different band (e.g. higher home values).\n\n"
            "**Density** — the same distributions as curves: a peak is where "
            "shoppers concentrate; two separated peaks across segments mean "
            "the feature genuinely splits them.\n\n"
            "**Boxplot** — center line = median, box = middle 50% of shoppers, "
            "whiskers = typical range. A box shifted up or down vs the others "
            "is the cleanest median comparison.\n\n"
            "Rule of thumb: a feature only earns a bullet on the Insights "
            "tab when the standardized deviation passes |z| > 0.3."
        )
    label = st.selectbox("Feature", [FEATURE_LABELS[c] for c in TOP_FEATURES])
    col = [c for c in TOP_FEATURES if FEATURE_LABELS[c] == label][0]
    d = df[["segment", col]].dropna()

    dist_chart = st.selectbox("Distribution chart type", ["Violin", "Density"])
    left, right = st.columns(2)
    with left:
        if dist_chart == "Violin":
            fig = (
                ggplot(d, aes("segment", col, fill="segment"))
                + geom_violin(alpha=0.7)
                + ggtitle(f"{label} — violin by segment")
            )
        else:
            fig = (
                ggplot(d, aes(col, fill="segment"))
                + geom_density(alpha=0.3)
                + ggtitle(f"{label} — density by segment")
            )
        show(fig, height=380)
    with right:
        show(
            ggplot(d, aes("segment", col, fill="segment"))
            + geom_boxplot()
            + ggtitle(f"{label} — boxplot by segment"),
            height=380,
        )
    st.markdown(INSIGHTS["feature_explorer"])


# --- Segment profiles ------------------------------------------------------
with tab_profiles:
    share = (counts / counts.sum()).rename("share of shoppers")
    prof = means.round(3).rename(columns=FEATURE_LABELS)
    prof.insert(0, "share of shoppers", (share * 100).round(1).astype(str) + "%")
    st.dataframe(prof)
    st.markdown(
        "Each cell is the mean value of that feature for shoppers in the "
        "segment. Big differences across a row are what separates the segments."
    )


# --- Insights (live differentiators + personas from the current model) ------
# The differentiator bullets are computed live from the shipped sample (each
# segment's mean vs the whole-sample mean, standardized), so they stay correct
# if the model is re-scored. The persona text was written from the current
# model run (unsupervised RF on a ~40k-shopper proximity sample, Dec 2026).
PERSONAS = {
    "Segment 0": {
        "name": "Southwest Metro Value Shoppers",
        "blurb": (
            "Shoppers at stores in the lower-income desert Southwest — "
            "Arizona, New Mexico and Nevada (41% / 38% / 21% of the segment) — "
            "where household income runs $56K vs $76K overall, poverty is 19% "
            "vs 13%, and home values sit around $240K vs $391K. Their stores "
            "sit on the busiest corridors (61K vehicles/day nearby vs 46K "
            "typical) and run cash-heavier than peer stores."
        ),
        "recs": [
            "Fuel + services bundles (car wash / ATM promo with a fill-up)",
            "Debit-linked loyalty incentives (cash back on signature debit)",
            "Entry-level price points and multipack value messaging",
        ],
    },
    "Segment 1": {
        "name": "Mainstream Mountain-West Regulars",
        "blurb": (
            "The mass segment (50% of shoppers), spread across all eight "
            "states — quieter-area shoppers (nearby traffic 28K vs 46K overall) "
            "in higher-vacancy areas (17% vs 13%), with a credit-leaning mix "
            "(63% credit). No single feature deviates much (top |z| = 0.33), "
            "which is what makes them mainstream."
        ),
        "recs": [
            "Everyday low price / loyalty points on staples",
            "Targeted discounts on higher-margin categories",
            "Store-level assortment tuned to younger households",
        ],
    },
    "Segment 2": {
        "name": "Affluent Enclave Quick-Stops",
        "blurb": (
            "The wealthiest segment — $99K household income, $521K census "
            "home values, 8% poverty, just 5% vacancy — anchored in Colorado "
            "(43%) with affluent Arizona, Utah and Nevada enclaves (22% / "
            "21% / 15%), on busy corridors (67K vehicles/day) with the "
            "highest-volume stores (518 transactions vs 444 typical)."
        ),
        "recs": [
            "Premium grab-and-go / fresh SKUs and coffee programs",
            "Credit-card rewards tie-ins (points multipliers)",
            "Upscale lottery and impulse placement at the register",
        ],
    },
}


def _fmt(v):
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.3f}".rstrip("0").rstrip(".")


with tab_insights:
    st.markdown(
        "For each segment, the bullets are generated live from the shipped "
        "sample — the segment mean vs the whole-sample mean, standardized "
        "(z-score). Only meaningful deviations (|z| > 0.3) are shown."
    )
    with st.expander("How the AI segments were built — and what is hand-written"):
        st.markdown(
            "**The segments (the model's Y)** were not hand-labeled. No one told "
            "the model what the groups should be: it measured how often pairs of "
            "shoppers end up together in the same random-forest leaves (Breiman "
            "proximities), clustered those similarities (Ward), and a second, "
            "distilled random forest was trained on those cluster labels to "
            "score all 8,013,141 shoppers.\n\n"
            "**What's computed vs written:** the 'What makes them different' "
            "bullets are generated live from the shipped sample — segment mean "
            "vs whole-sample mean, standardized. Only the persona names, blurbs "
            "and recommendations are written by us, and each one cites the "
            "numbers it was built from."
        )
    for seg in counts.index:
        z_seg = (means.loc[seg] - mu) / sd
        top = z_seg.reindex(z_seg.abs().sort_values(ascending=False).index)
        top = top[top.abs() > 0.3].head(6)
        p = PERSONAS.get(seg, {"name": seg, "blurb": "", "recs": []})
        with st.expander(
            f"{seg} — {p['name']} ({counts[seg]:,} shoppers in sample)",
            expanded=(seg == counts.index[0]),
        ):
            if p["blurb"]:
                st.markdown(p["blurb"])
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**What makes them different**")
                if top.empty:
                    st.markdown(
                        "_No feature clears the |z| > 0.3 bar — this segment's "
                        "store areas look like the overall average, which is "
                        "itself the finding (the mainstream archetype)._"
                    )
                for c, zv in top.items():
                    arrow = "\u2191" if zv > 0 else "\u2193"
                    st.markdown(
                        f"- {arrow} **{FEATURE_LABELS[c]}**: "
                        f"{_fmt(means.loc[seg, c])} vs {_fmt(mu[c])} overall (z = {zv:+.2f})"
                    )
            with col2:
                st.markdown("**How to reach them**")
                for r in p["recs"]:
                    st.markdown(f"- {r}")
                d_seg = df[df["segment"] == seg]
                pay_mix = (
                    d_seg["PAYMENT_TYPE"].value_counts(normalize=True)
                    .mul(100).round(0).astype(int)
                )
                st.markdown(
                    "**Payment mix:** "
                    + ", ".join(f"{k} {v}%" for k, v in pay_mix.head(3).items())
                )
                st_mix = (
                    d_seg["STATE"].value_counts(normalize=True)
                    .mul(100).round(0).astype(int)
                )
                st.markdown(
                    "**Top states:** "
                    + ", ".join(f"{k} {v}%" for k, v in st_mix.head(3).items())
                )
    st.info(
        "How to read this: the random-forest proximities separated shoppers "
        "mostly by where and in what kind of store they shop — geography and "
        "area demographics carried the top feature importances — so these "
        "segments are best described as store-area archetypes rather than "
        "distinct basket behaviors."
    )
    with st.expander("Why this matters when the chain already tracks its customers"):
        st.markdown(
            "Loyalty and deal data answer **what a known shopper buys** — they "
            "optimize offers for people already identified, mostly for "
            "retention. These segments answer a different question: **what "
            "kind of trade area is this store in?** The model separated "
            "shoppers by where their stores sit — income, poverty, home "
            "values, vacancy, road traffic — not by basket. That means:\n\n"
            "- The segmentation covers **anonymous walk-ins** (cash and credit "
            "shoppers who never opt in), not just loyalty members.\n"
            "- It drives **store-level decisions** — assortment, pricing, "
            "services by archetype — not only per-customer coupons.\n"
            "- It supports **acquisition and site strategy** (which archetypes "
            "to grow in), which purchase-history deals cannot see because "
            "they only look backward at customers who already transacted."
        )
    with st.expander("What this model does NOT capture (known limits)"):
        st.markdown(
            "- **No time series:** each shopper is scored on one sampled visit "
            "from an Oct 2024 – Sep 2026 window. Seasonality, trends and habit "
            "change are not modeled — per-shopper rollups over time are the "
            "natural next step.\n"
            "- **Store-area archetypes, not individuals:** two shoppers at the "
            "same store share nearly every area feature, so the model separates "
            "trade areas more than people — exactly why basket traits barely "
            "register.\n"
            "- **One visit, not a relationship:** rows are deduplicated to one "
            "per shopper, so visit frequency enters only indirectly (store "
            "repeat-shopper rates, visit stability).\n"
            "- **The app's live numbers come from the stratified sample shipped "
            "with it;** the full 8,013,141-shopper scoring lives in Databricks "
            "(`customer_segments_4tb`)."
        )

    # --- What drives the model: feature importances + why --------------------
    st.header("What drives the model — most important features")
    st.markdown(INSIGHTS["feature_importance"])
    if MODEL is not None:
        imp = (
            pd.Series(MODEL["model"].feature_importances_, index=MODEL["features"])
            .sort_values(ascending=False)
            .head(12)
        )
        imp_df = imp.rename_axis("feature").reset_index(name="importance")
        imp_df["label"] = imp_df["feature"].map(FEATURE_LABELS)
        show(
            ggplot(imp_df, aes("label", "importance"))
            + geom_bar(stat="identity", fill="#4c78a8")
            + coord_flip()
            + ggtitle("Top 12 feature importances (distilled model)"),
            height=440,
        )
        WHY = {
            "census_median_home_value": "Home values track the affluence split — now the model's #1 feature: $240K in Segment 0's areas vs $521K in Segment 2's ($391K overall).",
            "median_household_income": "Area income — roughly $56K in Segment 0's areas vs $99K in Segment 2's ($76K overall).",
            "LATITUDE": "Store latitude — a compact geography proxy: the affluent Segment 2 leans Colorado/Utah while Segment 0 sits in the southern desert states.",
            "census_vacancy_rate": "Area vacancy — affluent low-vacancy neighborhoods define Segment 2 (5% vs 13% overall); higher-vacancy areas lean the mainstream Segment 1 (17%).",
            "LONGITUDE": "Store longitude — the east-west counterpart of latitude, separating the Colorado/Utah mountain stores from the Arizona/New Mexico desert stores.",
            "txn_x_poverty": "Store volume x area poverty — a mid-ranked feature; the affluent Segment 2 pairs high store volume with low-poverty areas (z = +0.26).",
            "poverty_rate": "ZIP poverty rate — Segment 0 areas sit around 19% vs 13% overall; Segment 2's sit at 8%.",
            "median_home_value": "Home values (block-group measure) track the same affluence split as the census ZCTA values.",
            "stability_vs_peers": "Visit stability vs peers — how regular a shopper's visits are relative to others; a mid-ranked model feature (#9 of the top 10) even though no segment's mean shifts far on it.",
            "nearby_traffic": "Vehicles passing the store daily — Segment 0 (61K) and the affluent Segment 2 (67K) sit on busier corridors than the 46K typical store; mainstream Segment 1 sits quieter (28K).",
        }
        st.markdown("**Why each matters**")
        for feat, val in imp.items():
            why = WHY.get(
                feat,
                "An area-demographic / store-context feature that helped separate the store archetypes.",
            )
            st.markdown(f"- **{FEATURE_LABELS[feat]}** (importance {val:.3f}): {why}")
    else:
        st.info("model.pkl is not shipped, so feature importances are unavailable.")


# --- Predict a shopper (distilled sklearn model, centroid fallback) -------
with tab_predict:
    if MODEL is not None:
        st.markdown(
            "Describe a shopper's store area with the sliders. Predictions "
            "use **model.pkl** — a distilled sklearn random forest trained "
            "on the scored sample (unspecified features default to the "
            "sample median). The sliders are the model's top features, so "
            "each one actually moves the prediction — including the basket "
            "total: nudge it and watch how little it changes, because "
            "geography and area demographics, not baskets, separate the "
            "segments."
        )
        st.markdown(
            "**Try it live:** sweep the area sliders (income, home value, "
            "poverty, vacancy) to an extreme and watch the prediction move; "
            "then drag the basket total end-to-end and watch it barely "
            "change — that contrast is the finding."
        )
    else:
        st.markdown(
            "Describe a shopper's store area with the sliders. model.pkl "
            "was not shipped, so the app scores them against each segment "
            "centroid in the shipped sample (standardized Euclidean "
            "distance) — a lightweight stand-in for the full Spark model "
            "that lives in Databricks."
        )

    # Slider set = the distilled model's top features (importance-ranked),
    # so every control actually moves the prediction. GRAND_TOTAL_AMOUNT is
    # kept on purpose: it barely moves the needle, which is the point.
    PREDICT_SLIDERS = [
        "txn_x_poverty",
        "poverty_rate",
        "median_household_income",
        "census_median_home_value",
        "census_vacancy_rate",
        "stability_vs_peers",
        "GRAND_TOTAL_AMOUNT",
    ]

    inputs = {}
    left_s, right_s = st.columns(2)
    for i, col in enumerate(PREDICT_SLIDERS):
        lo = float(np.nanpercentile(df[col], 1))
        hi = float(np.nanpercentile(df[col], 99))
        if hi <= lo:  # degenerate: >99% of shoppers share one value
            hi = max(abs(lo), 1.0)
            lo = min(lo, 0.0)
        mid = float(np.clip(np.nanmedian(df[col]), lo, hi))
        target = left_s if i % 2 == 0 else right_s
        inputs[col] = target.slider(FEATURE_LABELS[col], lo, hi, mid)

    # Live: recomputed on every slider change (one row, sub-second).
    if MODEL is not None:
        row = pd.Series(MODEL["medians"], index=MODEL["features"])
        for c, v in inputs.items():
            row[c] = v
        proba = MODEL["model"].predict_proba(row.to_frame().T)[0]
        classes = MODEL["model"].classes_
        res = pd.DataFrame(
            {
                "segment": [f"Segment {c}" for c in classes],
                "probability": proba.round(3),
            }
        ).sort_values("probability", ascending=False)
        winner = res.iloc[0]["segment"]
        st.subheader(f"Predicted segment: {winner}")
        show(
            ggplot(res, aes("segment", "probability", fill="segment"))
            + geom_bar(stat="identity")
            + coord_flip()
            + ggtitle("Segment probabilities for this shopper"),
            height=300,
        )
        st.dataframe(res.reset_index(drop=True))
    else:
        provided = [c for c in inputs if np.isfinite(inputs[c])]
        z_in = {c: (inputs[c] - mu[c]) / sd[c] for c in provided}
        rows = []
        for seg in means.index:
            dist = np.sqrt(
                np.mean([(z_in[c] - (means.loc[seg, c] - mu[c]) / sd[c]) ** 2 for c in provided])
            )
            rows.append({"segment": seg, "distance": round(dist, 3)})
        res = pd.DataFrame(rows).sort_values("distance")
        winner = res.iloc[0]["segment"]
        st.subheader(f"Predicted segment: {winner}")
        st.dataframe(res.reset_index(drop=True))
