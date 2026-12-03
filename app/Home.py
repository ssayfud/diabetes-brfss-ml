import streamlit as st
from utils import load_data, TARGET, FEATURES, NUM_FEATURES, ORD_FEATURES, CAT_FEATURES

st.set_page_config(page_title="Diabetes Prediction – BRFSS 2025", page_icon="🩺", layout="wide")

st.title("🩺 Predicting Self-Reported Diabetes Among U.S. Adults")
st.caption("Machine Learning and Data Analytics (6COSC017C) · Student ID 00018760 · Data: CDC BRFSS 2025")

st.markdown("""
This app presents an end-to-end machine learning project that predicts whether a U.S. adult has
**self-reported diabetes**, using demographic, socioeconomic, lifestyle and health-related survey answers
from the CDC **Behavioral Risk Factor Surveillance System (BRFSS) 2025**.

**Target:** `DIABETE4` = 1 if the respondent was told they have diabetes, 0 if not.
**Use case:** screening, i.e. flagging people who may benefit from a blood-sugar test.
""")

df = load_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Respondents (after cleaning)", f"{len(df):,}")
c2.metric("Features", len(FEATURES))
c3.metric("Share with diabetes", f"{df[TARGET].mean():.1%}")
c4.metric("Final model test ROC-AUC", "0.830")

st.subheader("Pages")
st.markdown("""
| Page | What it shows |
|---|---|
| **1 · Data Exploration** | Interactive dashboard: target balance, diabetes prevalence by any feature, distributions and correlations |
| **2 · Preprocessing** | Cleaning steps, feature groups, and how scaling and one-hot encoding change the data for each model type |
| **3 · Model Training** | Train Logistic Regression, SVM, Random Forest or Gradient Boosting with your own hyperparameters and see cross-validated results |
| **4 · Evaluation** | Model comparison, final test-set results, ROC curve, adjustable decision threshold and odds ratios |
| **5 · Prediction** | Enter a respondent's answers and get the predicted probability of diabetes |
""")

st.subheader("Feature groups")
c1, c2, c3 = st.columns(3)
c1.markdown(f"**Numerical ({len(NUM_FEATURES)})**\n\n" + ", ".join(f"`{c}`" for c in NUM_FEATURES))
c2.markdown(f"**Ordinal ({len(ORD_FEATURES)})**\n\n" + ", ".join(f"`{c}`" for c in ORD_FEATURES))
c3.markdown(f"**Categorical ({len(CAT_FEATURES)})**\n\n" + ", ".join(f"`{c}`" for c in CAT_FEATURES))

st.info("Source: https://www.cdc.gov/brfss/annual_data/annual_2025.html. BRFSS data are public-domain U.S. government data.")
