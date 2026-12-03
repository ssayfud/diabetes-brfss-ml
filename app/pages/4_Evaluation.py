import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from utils import final_model, get_split, BEST_THRESHOLD

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("📈 Evaluation")

tab1, tab2, tab3 = st.tabs(["Model comparison", "Final model on the test set", "Odds ratios"])

with tab1:
    st.markdown("Cross-validated results from the notebook (stratified 5-fold CV on a 20,000-row training sample).")
    tuned = pd.DataFrame({
        "Model": ["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"],
        "Best hyperparameters": ["C = 0.1", "C = 1, gamma = 0.01", "max_depth = 15, min_samples_leaf = 5, max_features = sqrt",
                                 "learning_rate = 0.05, max_leaf_nodes = 15, min_samples_leaf = 100"],
        "Train ROC-AUC": [0.835, 0.852, 0.956, 0.865],
        "CV ROC-AUC": [0.830, 0.833, 0.831, 0.834],
        "CV std": [0.005, 0.005, 0.007, 0.006]})
    plot = pd.DataFrame({"model": tuned["Model"], "auc": tuned["CV ROC-AUC"],
                         "lo": tuned["CV ROC-AUC"] - tuned["CV std"], "hi": tuned["CV ROC-AUC"] + tuned["CV std"],
                         "selected": tuned["Model"].eq("Logistic Regression").map({True: "Selected", False: "Other"})})
    y = alt.Y("model:N", sort=list(plot["model"]), title=None)
    x_scale = alt.Scale(domain=[0.815, 0.845])
    err = alt.Chart(plot).mark_rule(strokeWidth=2).encode(
        y=y, x=alt.X("lo:Q", scale=x_scale, title="CV ROC-AUC (mean ± 1 std)"), x2="hi:Q")
    dots = alt.Chart(plot).mark_point(filled=True, size=160).encode(
        y=y, x=alt.X("auc:Q", scale=x_scale),
        color=alt.Color("selected:N", scale=alt.Scale(domain=["Selected", "Other"], range=["#e45756", "#4c78a8"]),
                        legend=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("auc:Q", title="CV ROC-AUC", format=".3f"),
                 alt.Tooltip("lo:Q", title="Lower", format=".3f"), alt.Tooltip("hi:Q", title="Upper", format=".3f")])
    st.altair_chart((err + dots).properties(height=220), width="stretch")
    st.dataframe(tuned, hide_index=True, width="stretch")

    st.markdown("**All metrics** (5-fold CV before tuning; precision, recall, F1 and accuracy use the default 0.5 threshold)")
    metrics = pd.DataFrame({
        "Model": ["Dummy (most frequent)", "Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"],
        "Train ROC-AUC": [0.500, 0.835, 0.916, 0.969, 0.888],
        "ROC-AUC": [0.500, 0.830, 0.823, 0.830, 0.831],
        "PR-AUC": [0.165, 0.472, 0.452, 0.480, 0.478],
        "Accuracy": [0.835, 0.742, 0.747, 0.771, 0.738],
        "Precision": [0.000, 0.366, 0.369, 0.392, 0.361],
        "Recall": [0.000, 0.770, 0.751, 0.708, 0.769],
        "F1": [0.000, 0.496, 0.495, 0.505, 0.492]})
    st.dataframe(metrics, hide_index=True, width="stretch")
    chosen = st.multiselect("Metrics to compare", list(metrics.columns[2:]), default=["ROC-AUC", "Precision", "Recall", "F1"])
    if chosen:
        long = metrics.melt("Model", chosen, var_name="Metric", value_name="Score")
        grouped = alt.Chart(long).mark_bar().encode(
            x=alt.X("Metric:N", sort=chosen, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Model:N", sort=list(metrics["Model"])),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", sort=list(metrics["Model"]), scale=alt.Scale(scheme="tableau10"),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")])
        st.altair_chart(grouped.properties(height=320), width="stretch")
    st.caption("The dummy model shows why accuracy is misleading: 0.835 accuracy but zero recall. "
               "Balanced class weights make all real models favour recall over precision.")
    st.markdown("""
**Why Logistic Regression (red dot) was selected:** all tuned models are within 0.004 ROC-AUC of each other, which is
less than the fold-to-fold variation (the overlapping lines), so they perform equally well. Logistic Regression overfits the
least (train 0.835 vs CV 0.830), is directly interpretable through odds ratios, and retrains in seconds.
""")

X_train, X_test, y_train, y_test = get_split()
model = final_model()
proba = model.predict_proba(X_test)[:, 1]

with tab2:
    t = st.slider("Decision threshold", 0.10, 0.90, BEST_THRESHOLD, 0.05,
                  help="0.60 maximised F1 on out-of-fold training predictions in the notebook.")
    pred = (proba >= t).astype(int)
    c = st.columns(6)
    c[0].metric("ROC-AUC", f"{roc_auc_score(y_test, proba):.3f}")
    c[1].metric("PR-AUC", f"{average_precision_score(y_test, proba):.3f}")
    c[2].metric("Recall", f"{recall_score(y_test, pred):.3f}")
    c[3].metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
    c[4].metric("F1", f"{f1_score(y_test, pred):.3f}")
    c[5].metric("Accuracy", f"{accuracy_score(y_test, pred):.3f}")

    c1, c2 = st.columns(2)
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr})
    line = alt.Chart(roc).mark_line().encode(x="False positive rate:Q", y="True positive rate:Q")
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="grey").encode(x="x", y="y")
    c1.markdown("**ROC curve (test set)**")
    c1.altair_chart((line + diag).properties(height=330), width="stretch")

    cm = confusion_matrix(y_test, pred)
    cmd = pd.DataFrame([(a, p, cm[i, j]) for i, a in enumerate(["No diabetes", "Diabetes"])
                        for j, p in enumerate(["No diabetes", "Diabetes"])], columns=["Actual", "Predicted", "Count"])
    order = ["No diabetes", "Diabetes"]
    heat = alt.Chart(cmd).mark_rect().encode(x=alt.X("Predicted:N", sort=order, axis=alt.Axis(labelAngle=0)),
                                             y=alt.Y("Actual:N", sort=order), color=alt.Color("Count:Q", legend=None))
    txt = heat.mark_text(fontSize=18).encode(text=alt.Text("Count:Q", format=","), color=alt.value("black"))
    c2.markdown(f"**Confusion matrix (threshold = {t:.2f})**")
    c2.altair_chart((heat + txt).properties(height=330), width="stretch")
    st.caption(f"Test set: {len(y_test):,} respondents, {int(y_test.sum()):,} with diabetes. "
               "Lower thresholds catch more diabetic respondents (higher recall) at the cost of more false alarms.")

with tab3:
    lr = model.named_steps["model"]
    names = [n.split("__", 1)[1] for n in model.named_steps["preprocess"].get_feature_names_out()]
    odds = pd.DataFrame({"Feature": names, "Coefficient": lr.coef_[0], "Odds ratio": np.exp(lr.coef_[0])})
    top = st.slider("Number of features", 5, 30, 15)
    odds = odds.reindex(odds["Coefficient"].abs().sort_values(ascending=False).index).head(top)
    odds["one"] = 1.0
    odds["Direction"] = np.where(odds["Odds ratio"] > 1, "Higher odds", "Lower odds")
    y = alt.Y("Feature:N", sort=list(odds["Feature"]), title=None, axis=alt.Axis(labelOverlap=False))
    colour = alt.Color("Direction:N", scale=alt.Scale(domain=["Higher odds", "Lower odds"],
                                                       range=["#e45756", "#4c78a8"]), legend=None)
    stems = alt.Chart(odds).mark_rule(strokeWidth=3).encode(
        y=y, x=alt.X("one:Q", scale=alt.Scale(type="log"), title="Odds ratio (log scale)"), x2="Odds ratio:Q", color=colour)
    dots = alt.Chart(odds).mark_point(filled=True, size=90).encode(
        y=y, x="Odds ratio:Q", color=colour, tooltip=["Feature", alt.Tooltip("Odds ratio:Q", format=".2f")])
    chart = stems + dots
    st.altair_chart(chart.properties(height=30 * top), width="stretch")
    st.markdown("Red = higher odds of diabetes, blue = lower odds. Numerical and ordinal features: per one standard "
                "deviation increase. Categorical features: compared with the reference (first) category. "
                "Odds ratios describe associations, not causal effects.")
