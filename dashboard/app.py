"""Interactive headphone product intelligence dashboard."""

import json
import os
from html import escape

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Product Risk Intelligence", page_icon="🎧", layout="wide")

API = os.environ.get("PROADAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
POSITIVE = "#54d6b8"
NEGATIVE = "#ff8f91"
NEUTRAL = "#8ba7cb"
SECTIONS = ("Overview", "Product Analysis", "Predictive Analytics", "Product Comparison", "AI Product Strategist")
SECTION_LABELS = {"preserve": "Features to preserve", "improve": "Engineering improvements", "avoid": "Failure modes to avoid",
                  "quality_check": "Quality assurance checklist"}

st.html("""<style>
.block-container {max-width:1210px;padding:3.7rem 4% 4rem}
h1 {font-size:clamp(1.7rem,3vw,2.3rem)!important;letter-spacing:-.04em;padding-bottom:0!important}
h3 {letter-spacing:-.025em}
[data-testid="stCaptionContainer"],.muted {color:#a7b8ce;font-size:.86rem}
[data-testid="stMetric"],.tile,.panel {border:1px solid #293952;border-radius:16px;background:#121f32;padding:18px}
.brand,.line,.signal {display:flex;align-items:center;gap:10px}
.brand {font-size:1.38rem;letter-spacing:-.04em;font-weight:750}
.signal {gap:3px;background:#63e6c4;border-radius:10px;padding:7px 9px;height:36px}
.signal i {background:#082128;width:3px;border-radius:4px}
.kicker {color:#68dfc3;font-size:.72rem;text-transform:uppercase;font-weight:700;letter-spacing:.12em}
.tiles {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.tile b {display:block;font-size:clamp(1.35rem,2.6vw,1.95rem);letter-spacing:-.045em;font-variant-numeric:tabular-nums}
.panel {background:linear-gradient(115deg,#14283c,#111d31);padding:22px}
.line {justify-content:space-between}
.track {height:7px;border-radius:6px;background:#2b3c55;overflow:hidden;margin:8px 0 14px}
.track div {height:100%;border-radius:6px}
.item {border-top:1px solid #2a3a50;padding-top:14px;margin-top:12px}
.product {overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-weight:600}
.score {font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 12px;border-radius:9px;width:100%}
[data-testid="stSidebar"] label:has(input:checked) {background:#1a3941;color:#7cf3d6}
@media(max-width:760px){
.tiles {grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.tile,.panel {padding:14px}
.block-container {padding-inline:1rem}
}
</style>""")


def tiles(*items):
    cards = "".join(f'<div class="tile"><span class="muted">{label}</span><b style="color:{color}">{value}</b></div>'
                    for label, value, color in items)
    st.html(f'<div class="tiles">{cards}</div>')


def bar(label, value, fraction, color):
    return (f'<div class="line"><span class="product" title="{escape(label)}">{escape(label)}</span>'
            f'<span class="score" style="color:{color}">{value}</span></div>'
            f'<div class="track"><div style="width:{fraction:.3%};background:{color}"></div></div>')


def navigate(page, product):
    st.session_state.update(workspace=page, selected=product)
    st.session_state.pop("search-False", None)


def risk_panel(prediction):
    if prediction["status"] != "ready":
        st.info(prediction["reason"])
        return
    level = prediction["risk_level"]
    color = {"high": NEGATIVE, "medium": "#ffd18c", "low": POSITIVE}[level]
    score = prediction["probability"]
    policy = get("/overview")["risk_policy"]
    st.html(f"""<div class="panel"><div class="kicker">Historical forecast · {prediction['as_of'][:10]} UTC</div>
        <div style="font-size:2.2rem;font-weight:700;color:{color}">{score:.1%}</div>
        {bar("30-day risk", level.title(), score, color)}
        <div class="muted">{prediction['reviews_90d']} reviews in 90 days · High risk starts at {policy['risk_threshold']:.0%}</div></div>""")
    st.caption(f"Risk means the next 30 days average at least {policy['rating_drop']} stars below the previous 90 days, "
               f"or at least {policy['negative_share']:.0%} of new ratings are 1–2 stars.")


@st.cache_data(ttl=30, show_spinner=False)
def get(path: str, params: dict | None = None):
    result = httpx.get(f"{API}{path}", params=params, timeout=30)
    result.raise_for_status()
    return result.json()


def post(path: str, **kwargs):
    result = httpx.post(f"{API}{path}", timeout=195, **kwargs)
    result.raise_for_status()
    return result.json()


def chart(figure) -> None:
    figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         margin=dict(l=12, r=12, t=44, b=10), font_color="#edf4ff",
                         xaxis_gridcolor="#253953", yaxis_gridcolor="#253953")
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def title(value: str, description: str) -> None:
    st.title(value)
    st.caption(description)


def overview() -> None:
    info = get("/overview")
    date = info["data_as_of"][:10] if info["data_as_of"] else "unknown"
    title("Portfolio overview", f"Headphones · Historical reviews through {date} UTC")
    total = info["total_reviews"]
    count = info["forecast_products"]
    high = info["high_risk_products"]
    tiles(("Reviews", f"{total:,}", "#edf4ff"), ("Products", info["total_products"], "#edf4ff"),
          ("Avg. rating", f"{info['average_rating']:.2f} / 5" if total else "—", POSITIVE),
          ("High risk", f"{high} of {count}" if count else "—", NEGATIVE))
    rows = info["watchlist"]
    if rows:
        st.subheader("Risk watchlist")
        st.caption(f"{count} products have enough recent reviews. Ranked by 30-day risk.")
        threshold = info["risk_policy"]["risk_threshold"]
        only_high = st.toggle(f"High risk only (≥ {threshold:.0%})", disabled=not high)
        choices = {r["parent_asin"]: r for r in rows if not only_high or r["probability"] >= threshold}
        key = st.selectbox("Inspect a product", list(choices), format_func=lambda k:
                           f"{choices[k]['probability']:.1%} · {choices[k]['product_title'][:65]} · {k}")
        with st.container(horizontal=True):
            st.button("View forecast", type="primary", on_click=navigate, args=(SECTIONS[2], key))
            st.button("AI report", on_click=navigate, args=(SECTIONS[4], key))
            st.button("Reviews", on_click=navigate, args=(SECTIONS[1], key))
        left, right = st.columns([1.5, 1])
        with left:
            lines = ""
            for r in list(choices.values())[:5]:
                score = r["probability"]
                tone = NEGATIVE if score >= threshold else "#ffd18c" if score >= info["risk_policy"]["medium_risk_threshold"] else POSITIVE
                lines += (f'<div class="item"><div class="muted">{escape(r["parent_asin"])} · {r["reviews"]} reviews in 90 days</div>'
                          + bar(r["product_title"], f"{score:.1%}", score, tone) + '</div>')
            st.html(f'<div class="panel"><div class="kicker">Highest predicted risk</div>{lines}</div>')
    else:
        st.info("No forecasts available for this collection.")
        right = st.container()
    with right:
        positive, negative = info["positive_ratings"], info["negative_ratings"]
        bars = "".join(bar(label, f"{n:,} · {n / total:.1%}", n / total, color)
                       for label, n, color in [("4–5 stars", positive, POSITIVE), ("3 stars", total-positive-negative, NEUTRAL),
                                               ("1–2 stars", negative, NEGATIVE)]) if total else ""
        st.html(f'<div class="panel"><div class="kicker">All customer ratings</div><div class="item">{bars}</div>'
                f'<div class="muted">{info["verified_reviews"]:,} verified purchases</div></div>')


def product_picker(multiple: bool = False):
    query = st.text_input("Search products", placeholder="Brand, model or ASIN", max_chars=140, key=f"search-{multiple}")
    found = get("/products", {"q": query, "limit": 100})
    if not query:
        ranked = {r["parent_asin"]: r for r in get("/overview")["watchlist"]}
        ranked.update({r["parent_asin"]: r for r in found if r["parent_asin"] not in ranked})
        selected = st.session_state.get("selected")
        if not multiple and selected and selected not in ranked:
            ranked[selected] = get(f"/products/{selected}")
        found = list(ranked.values())
    if not found:
        st.info("No products match the search.")
        return None
    names = {row["parent_asin"]: f"{row['product_title'][:115]} · {row['parent_asin']}" for row in found}
    if multiple:
        return st.multiselect("Products to compare", options=names, default=list(names)[:2], format_func=names.get, max_selections=4)
    selected = st.session_state.get("selected")
    index = list(names).index(selected) if selected in names else 0
    key = st.selectbox("Product", options=list(names), index=index, format_func=names.get, key="single-product")
    st.session_state.selected = key
    return key


def timeline(product: dict) -> None:
    if product["months"]:
        figure = px.line(product["months"], x="month", y="average_rating", markers=True, hover_data=["reviews"],
                         range_y=[1, 5], title="Monthly ratings", color_discrete_sequence=[POSITIVE])
        chart(figure)


def sentiment_panel(data: dict) -> None:
    if data["status"] != "ready" or not data["aspects"]:
        st.info("Aspect feedback is unavailable for this product.")
        return
    records = pd.DataFrame(data["aspects"])
    records["aspect"] = records["aspect"].str.replace("_", " ").str.title()
    chart(px.bar(records, x="reviews", y="aspect", color="sentiment", orientation="h", title="Aspect sentiment",
                 color_discrete_map={"positive": POSITIVE, "neutral": NEUTRAL, "negative": NEGATIVE}))
    if data["topics"]:
        st.subheader("Complaint themes from sampled reviews")
        st.dataframe(pd.DataFrame(data["topics"])[["terms", "reviews"]], hide_index=True, width="stretch")


def analysis() -> None:
    title("Product analysis", "Inspect rating trends, recurring complaints and the reviews behind them.")
    tab, upload = st.tabs(["Product catalog", "Analyze CSV"])
    with tab:
        product = product_picker()
        if product:
            details = get(f"/products/{product}")
            left, right = st.columns([2, 1])
            with left:
                timeline(details)
            with right:
                chart(px.bar(details["distribution"], x="rating", y="reviews", title="Star ratings", color_discrete_sequence=[NEUTRAL]))
            sentiment_panel(get(f"/products/{product}/sentiment"))
            st.subheader("Customer reviews")
            reviews = get(f"/products/{product}/reviews", {"limit": 30})
            st.dataframe(pd.DataFrame(reviews)[["rating", "review_title", "review_text", "review_timestamp", "verified_purchase"]],
                         hide_index=True, width="stretch")
    with upload:
        csv = st.file_uploader("Review CSV", type=["csv"], help="Include rating, review_text and timestamp. Limit 5,000 rows and 2 MiB.")
        if csv and st.button("Analyze upload"):
            result = post("/analyze-product/csv", files={"file": (csv.name, csv.getvalue(), "text/csv")})
            st.metric("Average rating", f"{result['average_rating']:.2f} / 5")
            st.caption(f"{result['valid_reviews']} valid reviews · {result['invalid_or_duplicate']} rejected or duplicate rows")
            sentiment_panel({"status": "ready", "aspects": result["aspects"], "topics": []})


def forecast() -> None:
    title("Predictive analytics", "Forecast rating deterioration and inspect the factors behind each probability.")
    product = product_picker()
    if not product:
        return
    prediction = get(f"/products/{product}/prediction")
    if prediction["status"] == "ready":
        risk_panel(prediction)
        st.button("Open AI report", on_click=navigate, args=(SECTIONS[4], product))
        if st.button("Explain forecast"):
            with st.spinner("Computing SHAP values…"):
                explanation = get(f"/products/{product}/explanation")
            factors = explanation["factors"][:10]
            remainder = explanation["prediction"] - explanation["base_probability"] - sum(row["contribution"] for row in factors)
            chart(go.Figure(go.Waterfall(x=["Baseline", *[row["feature"].replace("_", " ") for row in factors], "Other factors", "Forecast"],
                y=[explanation["base_probability"], *[row["contribution"] for row in factors], remainder, 0],
                measure=["absolute", *["relative"] * (len(factors) + 1), "total"],
                increasing={"marker": {"color": NEGATIVE}}, decreasing={"marker": {"color": POSITIVE}}),
                layout={"title": "Product-specific SHAP waterfall", "yaxis": {"tickformat": ".0%"}}))
            st.caption("SHAP describes model associations. Review excerpts provide feedback context for related factors.")
            for factor in factors:
                if factor.get("supporting_reviews"):
                    with st.expander(factor["feature"].replace("_", " ")):
                        for review in factor["supporting_reviews"]:
                            st.write(review["excerpt"])
    else:
        st.info(prediction["reason"])
    timeline(get(f"/products/{product}"))
    st.subheader("Model performance")
    metrics = get("/model-metrics")
    if metrics["status"] == "ready":
        scores = st.columns(4)
        for column, label, key in zip(scores, ("Average precision", "ROC AUC", "Brier score", "Precision at top 10%"),
                                      ("test_average_precision", "test_roc_auc", "test_brier_score", "test_precision_at_top_10_percent"), strict=True):
            column.metric(label, f"{metrics[key]:.3f}")
        calibration = metrics["calibration_curve"]
        figure = px.line(x=calibration["mean_probability"], y=calibration["observed_fraction"], markers=True,
                         title="Held-out probability calibration", labels={"x": "Predicted", "y": "Observed"})
        figure.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dot", "color": NEUTRAL})
        chart(figure)
        if metrics.get("global_importance"):
            chart(px.bar(metrics["global_importance"], x="mean_abs_shap", y="feature", orientation="h",
                         title="Global risk drivers", color_discrete_sequence=[POSITIVE],
                         labels={"mean_abs_shap": "Mean absolute SHAP contribution"}).update_yaxes(autorange="reversed"))
        with st.expander("Held-out evaluation and ablations"):
            st.write({"Precision": metrics["test_precision"], "Recall": metrics["test_recall"], "F1": metrics["test_f1"],
                      "Confusion matrix": metrics["test_confusion_matrix"], "Probability threshold": metrics["threshold"]})
            ablations = [{"Features": name.replace("_", " "), "Model": result["selected_model"],
                          "Validation AP": max(result["validation_average_precision"].values()),
                          "Test AP": result["test_average_precision"]} for name, result in metrics["ablations"].items()]
            st.dataframe(ablations, hide_index=True, width="stretch")
    with st.expander("Cost-sensitive decision threshold"):
        missed = st.number_input("Cost of missing a high-risk product", min_value=0.01, value=100.0)
        false_alarm = st.number_input("Cost of an unnecessary investigation", min_value=0.01, value=20.0)
        st.metric("Break-even risk threshold", f"{false_alarm / (false_alarm + missed):.1%}")


def comparison() -> None:
    title("Product comparison", "Compare ratings, strengths, complaints and forecasts for up to four products.")
    products = product_picker(multiple=True)
    if not products:
        return
    rows = []
    for key in products:
        product = get(f"/products/{key}")
        rating = get(f"/products/{key}/prediction")
        aspects = get(f"/products/{key}/sentiment")["aspects"]
        strengths = [entry["aspect"].replace("_", " ") for entry in aspects if entry["sentiment"] == "positive"][:3]
        complaints = [entry["aspect"].replace("_", " ") for entry in aspects if entry["sentiment"] == "negative"][:3]
        rows.append({"Product": product["product_title"], "ASIN": key, "Reviews": product["review_count"],
                     "Rating": product["average_rating"], "Strengths": ", ".join(strengths), "Complaints": ", ".join(complaints),
                     "30-day risk": f"{rating['probability']:.1%}" if rating["status"] == "ready" else "Unavailable"})
    st.dataframe(rows, width="stretch", hide_index=True)
    chart(px.bar(rows, x="ASIN", y="Rating", hover_data=["Product", "Reviews"], range_y=[0, 5],
                 color_discrete_sequence=[POSITIVE], title="Average rating by product"))


def strategist() -> None:
    title("AI product strategist", "Build a product improvement report with traceable customer-review citations.")
    product = product_picker()
    if not product:
        return
    details = get(f"/products/{product}")
    st.subheader(details["product_title"])
    st.caption(f"{details['average_rating']:.2f} / 5 stars · {details['review_count']:,} reviews · {product}")
    risk_panel(get(f"/products/{product}/prediction"))
    focus = st.text_input("Areas to prioritize", placeholder="Battery life, comfort or another product concern", max_chars=250)
    report_key = (product, focus.strip())
    reports = st.session_state.setdefault("reports", {})
    if st.button("Generate report", type="primary"):
        with st.spinner("Retrieving reviews and drafting recommendations…"):
            reports[report_key] = post("/generate-blueprint", json={"product": product, "focus": focus})
    report = reports.get(report_key)
    if not report:
        return
    details = report["product"]
    prediction = report["prediction"]
    st.caption(f"Report method · {report['method']}")
    if report["limitation"]:
        st.info(report["limitation"])
    citation_labels = {row["review_id"]: f"R{index}" for index, row in enumerate(report["evidence"], 1)}
    markdown = [f"# {escape(details['product_title'])}", "", f"Average rating **{details['average_rating']:.2f} / 5** · {details['review_count']} reviews",
                f"30-day risk **{prediction['probability']:.1%}** as of {prediction['as_of'][:10]} UTC" if prediction["status"] == "ready" else "Forecast unavailable",
                f"Report method {report['method']}"]
    if report["limitation"]:
        markdown.extend(["", escape(report["limitation"])])
    for heading, key in (("Customer strengths", "strengths"), ("Customer complaints", "complaints")):
        tags = details.get(key, [])
        if tags:
            formatted = [f"{tag['aspect'].replace('_', ' ').title()} ({tag['reviews']})" for tag in tags]
            st.write(f"**{heading}** · " + ", ".join(formatted))
            markdown.extend(["", f"## {heading}", "", ", ".join(formatted)])
    for section, label in SECTION_LABELS.items():
        entries = [item for item in report["recommendations"] if item["category"] == section]
        if not entries:
            continue
        st.subheader(label)
        markdown.extend(["", f"## {label}", ""])
        for item in entries:
            refs = ", ".join(citation_labels[key] for key in item["review_ids"])
            with st.container(border=True):
                st.write(item["action"])
                st.caption(item["rationale"])
                st.badge(f"Reviews · {refs}", color="green")
            markdown.append(f"- {escape(item['action'])} {escape(item['rationale'])} [{refs}]")
    markdown.extend(["", "## Supporting customer reviews", ""])
    with st.expander("Supporting customer reviews"):
        for row in report["evidence"]:
            citation = f"{citation_labels[row['review_id']]} · {row['rating']} stars · {row['review_timestamp'][:10]}"
            st.write(citation)
            st.write(row["excerpt"])
            markdown.extend([f"**{citation}** · `{row['review_id']}`", f"> {escape(row['excerpt'])}", ""])
    downloads = st.columns(2)
    downloads[0].download_button("Download report", "\n".join(markdown), file_name=f"{product}-blueprint.md", mime="text/markdown")
    downloads[1].download_button("Download JSON", json.dumps(report, indent=2, ensure_ascii=False),
                                 file_name=f"{product}-blueprint.json", mime="application/json")


with st.sidebar:
    st.html('<div class="brand"><div class="signal">' + ''.join(
        f'<i style="height:{h}px"></i>' for h in [7, 15, 22, 12, 6]) + '</div>ProadAI</div>')
    st.caption("Headphone intelligence")
    st.divider()
    page = st.radio("Workspace", SECTIONS, key="workspace", label_visibility="collapsed")

try:
    health = get("/health")
    if health["status"] != "ready":
        st.info("The review collection is being prepared. Load the data notebook to begin.")
    else:
        menu = dict(zip(SECTIONS, (overview, analysis, forecast, comparison, strategist), strict=True))
        menu[page]()
except httpx.HTTPStatusError as error:
    st.error(error.response.json().get("detail", "The API could not complete this request."))
except httpx.RequestError:
    st.error("The local Product Risk API is unavailable. Start the API and refresh this page.")
