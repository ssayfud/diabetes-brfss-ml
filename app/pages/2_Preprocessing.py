import altair as alt
import pandas as pd
import streamlit as st
from utils import get_split, make_preprocessor, label, NUM_FEATURES, ORD_FEATURES, CAT_FEATURES

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("🧹 Preprocessing")

st.subheader("1. Cleaning steps (from the notebook)")
steps = pd.DataFrame([
    ["Raw BRFSS 2025 file", "356,158", "283"],
    ["Keep valid diabetes answers (yes / no)", "342,539", "283"],
    ["Remove administrative and CDC-calculated variables (except BMI and age group)", "342,539", "166"],
    ["Remove variables with >40% missing values", "342,539", "48"],
    ["Remove rows with missing values", "242,491", "48"],
    ["Remove duplicate rows", "242,487", "48"],
    ["Remove 'don't know' / 'refused' codes (7, 9, 77, 99, …; age code 14)", "147,089", "48"],
    ["Remove extreme values (sleep < 3 or > 15 h, BMI > 60)", "146,447", "48"],
], columns=["Step", "Rows", "Columns"])
st.table(steps)
st.markdown("""
**Recoding and feature engineering:** yes/no answers → 1/0; ordinal scales re-ordered so higher values follow
the natural order (e.g. general health 1 = poor … 5 = excellent); `ALCDAY4` → share of days with alcohol (0–1);
`_BMI5` → BMI (÷ 100).
""")

st.subheader("2. Model-specific transformation")
X_train, X_test, y_train, y_test = get_split()
kind = st.radio("Preprocessing for", ["Logistic Regression / SVM", "Random Forest / Gradient Boosting"], horizontal=True)
scale = kind.startswith("Logistic")
st.markdown(
    "- **Numerical and ordinal:** standardised (mean 0, SD 1)\n- **Categorical:** one-hot encoded, first category dropped as the reference"
    if scale else
    "- **Numerical and ordinal:** unchanged (tree splits do not depend on scale)\n- **Categorical:** one-hot encoded, all categories kept (binary features keep one column)")

prep = make_preprocessor(scale).fit(X_train)   # fitted on the training set only
names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
c1, c2, c3 = st.columns(3)
c1.metric("Input features", X_train.shape[1])
c2.metric("Columns after preprocessing", len(names))
c3.metric("Training rows", f"{len(X_train):,}")

sample = pd.DataFrame(prep.transform(X_train.head(5)), columns=names)
st.dataframe(sample.round(3), width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**One-hot encoding of a categorical feature**")
    cat = st.selectbox("Categorical feature", CAT_FEATURES, index=CAT_FEATURES.index("EMPLOY1"), format_func=label)
    created = [n for n in names if n.startswith(cat + "_")]
    cats = sorted(X_train[cat].unique())
    st.write(f"Categories in data: {[int(c) for c in cats]}")
    st.write(f"Columns created: {created}")
    if scale and len(cats) > 2:
        st.info(f"Reference category: **{int(cats[0])}**. Odds ratios for {cat} compare each category with it.")
with c2:
    st.markdown("**Effect of scaling**")
    feat = st.selectbox("Numerical / ordinal feature", NUM_FEATURES + ORD_FEATURES, format_func=label)
    before = X_train[feat].sample(5000, random_state=0)
    after = (before - X_train[feat].mean()) / X_train[feat].std() if scale else before
    plot = pd.concat([pd.DataFrame({"value": before, "version": "Before"}),
                      pd.DataFrame({"value": after, "version": "After"})])
    chart = alt.Chart(plot).mark_bar(opacity=0.7).encode(
        x=alt.X("value:Q", bin=alt.Bin(maxbins=30)), y="count()", color="version:N",
        row=alt.Row("version:N", sort=["Before", "After"], title=None)).properties(height=130)
    st.altair_chart(chart, width="stretch")
    st.caption(f"After: mean {after.mean():.2f}, SD {after.std():.2f}")
