import time

import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import altair as alt
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from utils import get_split, make_preprocessor, RANDOM_STATE

st.set_page_config(page_title="Model Training", page_icon="⚙️", layout="wide")
st.title("⚙️ Model Training")
st.markdown("Choose a model and its hyperparameters, then evaluate it with **stratified 5-fold cross-validation** "
            "on a sample of the training set. The test set is never used here.")

X_train, X_test, y_train, y_test = get_split()

c1, c2 = st.columns([1, 2])
with c1:
    name = st.selectbox("Model", ["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"])
    max_n = 10000 if name.startswith("SVM") else 20000
    n = st.slider("Training sample size", 2000, max_n, min(10000, max_n), step=1000,
                  help="SVM training time grows quickly with sample size, so it is capped at 10,000 rows.")
    balanced = st.checkbox("Balanced class weights", value=True)
    cw = "balanced" if balanced else None

with c2:
    st.markdown("**Hyperparameters** (defaults = best values from the notebook's grid search)")
    if name == "Logistic Regression":
        C = st.select_slider("C (inverse regularisation strength)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=0.1)
        model, scale = LogisticRegression(C=C, max_iter=2000, class_weight=cw), True
    elif name.startswith("SVM"):
        C = st.select_slider("C (misclassification penalty)", [0.1, 1.0, 10.0], value=1.0)
        gamma = st.select_slider("gamma (kernel width)", [0.001, 0.01, 0.1, "scale"], value=0.01)
        model, scale = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=cw), True
    elif name == "Random Forest":
        trees = st.slider("Number of trees", 50, 500, 300, step=50)
        depth = st.select_slider("max_depth", [4, 8, 15, 25, None], value=15)
        leaf = st.slider("min_samples_leaf", 1, 50, 5)
        feats = st.select_slider("max_features", ["sqrt", 0.3, 0.5], value="sqrt")
        model = RandomForestClassifier(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf,
                                       max_features=feats, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1)
        scale = False
    else:
        lr = st.select_slider("learning_rate", [0.01, 0.05, 0.1, 0.2], value=0.05)
        leaves = st.select_slider("max_leaf_nodes", [7, 15, 31, 63], value=15)
        leaf = st.select_slider("min_samples_leaf", [20, 50, 100, 200], value=100)
        model = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=leaf,
                                               max_iter=300, class_weight=cw, random_state=RANDOM_STATE)
        scale = False

if st.button("Train and cross-validate", type="primary"):
    X_s, _, y_s, _ = train_test_split(X_train, y_train, train_size=n, random_state=RANDOM_STATE, stratify=y_train)
    pipe = Pipeline([("preprocess", make_preprocessor(scale)), ("model", model)])
    scoring = {"ROC-AUC": "roc_auc", "PR-AUC": "average_precision", "Accuracy": "accuracy",
               "Precision": "precision", "Recall": "recall", "F1": "f1"}
    with st.spinner("Running 5-fold cross-validation..."):
        t = time.time()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        s = cross_validate(pipe, X_s, y_s, cv=cv, scoring=scoring, return_train_score=True)
        secs = time.time() - t
    res = pd.DataFrame({m: [s[f"train_{m}"].mean(), s[f"test_{m}"].mean(), s[f"test_{m}"].std()]
                        for m in scoring}, index=["Train (mean)", "CV (mean)", "CV (std)"]).T.round(3)
    st.success(f"Done in {secs:.1f} s on {n:,} rows.")
    c1, c2, c3 = st.columns(3)
    c1.metric("CV ROC-AUC", f"{res.loc['ROC-AUC', 'CV (mean)']:.3f} ± {res.loc['ROC-AUC', 'CV (std)']:.3f}")
    gap = res.loc["ROC-AUC", "Train (mean)"] - res.loc["ROC-AUC", "CV (mean)"]
    c2.metric("Train ROC-AUC", f"{res.loc['ROC-AUC', 'Train (mean)']:.3f}")
    c3.metric("Train–CV gap", f"{gap:.3f}")
    st.dataframe(res, width="stretch")
    if gap > 0.05:
        st.warning("Large train–CV gap: the model is overfitting. Try stronger regularisation, "
                   "shallower trees or larger leaves.")
    else:
        st.info("Small train–CV gap: the model generalises well.")
    st.caption("Precision, recall and F1 use the default 0.5 threshold. In the notebook the decision threshold is tuned separately.")


# ---------------- Final model on the full training set ----------------
st.divider()
st.subheader("Final model: Logistic Regression on the full training set")
st.markdown(f"""
The selected model (Logistic Regression, **C = 0.1**, balanced class weights) is trained on **all
{len(X_train):,} training rows**, as in the notebook. Its 5-fold out-of-fold predictions on the full training set
are used to choose the decision threshold, so the test set stays untouched.
""")
if st.button("Train final model on the full training set", type="primary"):
    final = Pipeline([("preprocess", make_preprocessor(scale=True)),
                      ("model", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))])
    with st.spinner("Running 5-fold cross-validation and fitting on all training rows..."):
        t = time.time()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof = cross_val_predict(final, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        final.fit(X_train, y_train)
        secs = time.time() - t
    thr = pd.DataFrame([{"Threshold": round(th, 2), "Precision": precision_score(y_train, oof >= th, zero_division=0),
                         "Recall": recall_score(y_train, oof >= th), "F1": f1_score(y_train, oof >= th)}
                        for th in np.arange(0.10, 0.91, 0.05)])
    best = thr.loc[thr["F1"].idxmax()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training rows", f"{len(X_train):,}")
    c2.metric("Time", f"{secs:.1f} s")
    c3.metric("Out-of-fold ROC-AUC", f"{roc_auc_score(y_train, oof):.3f}")
    c4.metric("Best threshold (max F1)", f"{best['Threshold']:.2f}")
    long = thr.melt("Threshold", var_name="Metric", value_name="Score")
    lines = alt.Chart(long).mark_line(point=True).encode(
        x="Threshold:Q", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])), color="Metric:N",
        tooltip=["Threshold", "Metric", alt.Tooltip("Score:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"x": [best["Threshold"]]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart((lines + rule).properties(height=300), width="stretch")
    st.caption(f"F1 peaks at threshold {best['Threshold']:.2f} (precision {best['Precision']:.3f}, "
               f"recall {best['Recall']:.3f}). The final model is evaluated on the test set on the Evaluation page.")
