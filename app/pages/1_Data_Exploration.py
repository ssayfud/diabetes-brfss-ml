import altair as alt
import pandas as pd
import streamlit as st
from utils import (load_data, label, code_label, TARGET, NUM_FEATURES, ORD_FEATURES, CAT_FEATURES, CODES)

st.set_page_config(page_title="Data Exploration", page_icon="📊", layout="wide")
st.title("📊 Data Exploration")
df = load_data()

# ---- Sidebar filters (apply to the whole dashboard) ----
st.sidebar.header("Filters")
sex = st.sidebar.multiselect("Sex", [0, 1], default=[0, 1], format_func=lambda v: CODES["SEXVAR"][v])
age = st.sidebar.select_slider("Age group", options=list(range(1, 14)), value=(1, 13),
                               format_func=lambda v: CODES["_AGEG5YR"][v])
data = df[df["SEXVAR"].isin(sex) & df["_AGEG5YR"].between(*age)]
if data.empty:
    st.warning("No respondents match the filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Respondents", f"{len(data):,}")
c2.metric("With diabetes", f"{int(data[TARGET].sum()):,}")
c3.metric("Diabetes prevalence", f"{data[TARGET].mean():.1%}")
c4.metric("Mean BMI", f"{data['BMI'].mean():.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["Prevalence by feature", "Numerical distributions", "Correlations", "Summary statistics"])

with tab1:
    choices = ORD_FEATURES + CAT_FEATURES
    feat = st.selectbox("Feature", choices, index=choices.index("_AGEG5YR"),
                        format_func=lambda c: f"{label(c)} ({c})")
    prev = (data.groupby(feat)[TARGET].agg(["mean", "size"]).reset_index()
            .rename(columns={"mean": "prevalence", "size": "n"}))
    prev["category"] = prev[feat].apply(lambda v: code_label(feat, v))
    chart = alt.Chart(prev).mark_bar().encode(
        x=alt.X("category:N", sort=list(prev["category"]), title=label(feat)),
        y=alt.Y("prevalence:Q", axis=alt.Axis(format="%"), title="Diabetes prevalence"),
        tooltip=["category", alt.Tooltip("prevalence:Q", format=".1%"), alt.Tooltip("n:Q", format=",")])
    st.altair_chart(chart, width="stretch")
    st.caption("Share of respondents with diabetes in each category. Hover for counts.")

with tab2:
    feat = st.selectbox("Numerical feature", NUM_FEATURES, index=NUM_FEATURES.index("BMI"), format_func=label)
    plot = data[[feat, TARGET]].assign(Diabetes=data[TARGET].map({0: "No", 1: "Yes"}))
    hist = alt.Chart(plot).transform_density(feat, groupby=["Diabetes"], as_=[feat, "density"]).mark_area(
        opacity=0.5).encode(x=alt.X(f"{feat}:Q", title=label(feat)), y=alt.Y("density:Q", stack=None), color="Diabetes:N")
    box = alt.Chart(plot).mark_boxplot(extent="min-max").encode(
        x=alt.X("Diabetes:N"), y=alt.Y(f"{feat}:Q", title=label(feat)), color="Diabetes:N")
    c1, c2 = st.columns([2, 1])
    c1.altair_chart(hist, width="stretch")
    c2.altair_chart(box, width="stretch")
    st.dataframe(plot.groupby("Diabetes")[feat].describe().round(2), width="stretch")

with tab3:
    cols = NUM_FEATURES + ORD_FEATURES + [TARGET]
    corr = data[cols].corr().round(2).reset_index().melt("index", var_name="var2", value_name="r")
    heat = alt.Chart(corr).mark_rect().encode(
        x=alt.X("index:N", sort=cols, title=None), y=alt.Y("var2:N", sort=cols, title=None),
        color=alt.Color("r:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True)),
        tooltip=["index", "var2", "r"])
    text = heat.mark_text(fontSize=9).encode(text="r:Q", color=alt.value("black"))
    st.altair_chart((heat + text).properties(height=520), width="stretch")
    st.caption("Pearson correlation between numerical and ordinal features and the target.")

with tab4:
    st.dataframe(data[NUM_FEATURES + ORD_FEATURES].describe().T.round(2), width="stretch")
