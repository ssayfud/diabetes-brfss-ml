import numpy as np
import pandas as pd
import streamlit as st
from utils import final_model, get_split, train_means, CODES, BEST_THRESHOLD, CAT_FEATURES, FEATURES

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")
st.title("🔮 Prediction")
st.markdown("Enter a respondent's answers to estimate the probability of **self-reported diabetes** with the final "
            "Logistic Regression model. Answers not asked here are set to the most typical value in the training data.")

X_train, X_test, y_train, y_test = get_split()
model = final_model()

# Typical respondent: median for numerical/ordinal features, most frequent value for categorical ones
typical = {c: (X_train[c].mode()[0] if c in CAT_FEATURES else X_train[c].median()) for c in FEATURES}
yes_no = lambda key, text: int(st.radio(text, ["No", "Yes"], horizontal=True, key=key) == "Yes")

with st.form("respondent"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Demographics**")
        age = st.selectbox("Age group", list(CODES["_AGEG5YR"]), index=8, format_func=CODES["_AGEG5YR"].get)
        sex = st.radio("Sex", [0, 1], format_func=CODES["SEXVAR"].get, horizontal=True)
        income = st.selectbox("Household income", list(CODES["INCOME3"]), index=6, format_func=CODES["INCOME3"].get)
        educa = st.selectbox("Education", list(CODES["EDUCA"]), index=4, format_func=CODES["EDUCA"].get)
    with c2:
        st.markdown("**Health status**")
        bmi = st.slider("BMI", 15.0, 60.0, 27.5, 0.5)
        genhlth = st.select_slider("General health", list(CODES["GENHLTH"]), value=3, format_func=CODES["GENHLTH"].get)
        bp = st.selectbox("High blood pressure", [0, 1, 4], format_func=CODES["BPHIGH6"].get)
        chol = yes_no("chol", "High cholesterol")
        cholmed = yes_no("cholmed", "Takes cholesterol medication")
    with c3:
        st.markdown("**Conditions and lifestyle**")
        kidney = yes_no("kidney", "Kidney disease")
        heart = yes_no("heart", "Heart attack")
        stroke = yes_no("stroke", "Stroke")
        walk = yes_no("walk", "Difficulty walking")
        exercise = int(st.radio("Physical activity in past month", ["Yes", "No"], horizontal=True) == "Yes")
        alcohol = st.slider("Days with alcohol in past 30 days", 0, 30, 2) / 30
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    row = typical | {"_AGEG5YR": age, "SEXVAR": sex, "INCOME3": income, "EDUCA": educa, "BMI": bmi,
                     "GENHLTH": genhlth, "BPHIGH6": bp, "TOLDHI3": chol, "CHOLMED3": cholmed,
                     "CHCKDNY2": kidney, "CVDINFR4": heart, "CVDSTRK3": stroke, "DIFFWALK": walk,
                     "EXERANY2": exercise, "ALCDAY4": alcohol}
    x = pd.DataFrame([row])[FEATURES]
    p = model.predict_proba(x)[0, 1]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Predicted probability", f"{p:.1%}")
        st.progress(float(p))
        if p >= BEST_THRESHOLD:
            st.error(f"Above the {BEST_THRESHOLD:.2f} threshold: **flag for diabetes screening**.")
        else:
            st.success(f"Below the {BEST_THRESHOLD:.2f} threshold: **not flagged**.")
        st.caption("Balanced class weights shift probabilities upwards, so they rank risk rather than "
                   "giving calibrated real-world chances.")
    with c2:
        # Contribution of each input = coefficient × (respondent's value − average value), on the model's scale
        prep, lr = model.named_steps["preprocess"], model.named_steps["model"]
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        contrib = lr.coef_[0] * (prep.transform(x)[0] - train_means())
        top = (pd.DataFrame({"Feature": names, "Effect on log-odds": contrib})
               .reindex(np.argsort(-np.abs(contrib))).head(8))
        st.markdown("**Main drivers of this prediction** (compared with an average respondent)")
        st.bar_chart(top.set_index("Feature"), horizontal=True, height=300)

st.warning("Educational demonstration based on survey data. It is not a medical diagnosis.")
