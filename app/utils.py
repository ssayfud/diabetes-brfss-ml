"""Shared data loading, feature definitions and model helpers for the Streamlit app."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "brfss_2025_clean.csv.gz"
RANDOM_STATE = 42
TARGET = "DIABETE4"
BEST_THRESHOLD = 0.60   # chosen in the notebook (max F1 on out-of-fold training predictions)

NUM_FEATURES = ["PHYSHLTH", "MENTHLTH", "SLEPTIM1", "ALCDAY4", "BMI"]
ORD_FEATURES = ["GENHLTH", "EDUCA", "CHECKUP1", "CHOLCHK3", "USENOW3", "INCOME3", "ECIGNOW3", "_AGEG5YR"]
CAT_FEATURES = [
    "SEXVAR", "PRIMINS2", "PERSDOC3", "MEDCOST1", "EXERANY2", "BPHIGH6", "TOLDHI3",
    "CHOLMED3", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "ASTHMA3", "CHCSCNC1", "CHCOCNC1",
    "CHCCOPD3", "ADDEPEV3", "CHCKDNY2", "HAVARTH4", "MARITAL", "RENTHOM1", "EMPLOY1",
    "DEAF", "BLIND", "DECIDE", "DIFFWALK", "DIFFDRES", "DIFFALON", "SMOKE100",
    "FLUSHOT7", "PNEUVAC4", "TETANUS1", "HIVTST7", "_FRTLT1A", "_VEGLT1A",
]
FEATURES = NUM_FEATURES + ORD_FEATURES + CAT_FEATURES

# Readable names for the most important variables
LABELS = {
    "DIABETE4": "Diabetes", "BMI": "BMI", "_AGEG5YR": "Age group", "GENHLTH": "General health",
    "INCOME3": "Income group", "EDUCA": "Education", "SEXVAR": "Sex", "BPHIGH6": "High blood pressure",
    "TOLDHI3": "High cholesterol", "CHOLMED3": "Cholesterol medication", "CHCKDNY2": "Kidney disease",
    "CVDINFR4": "Heart attack", "CVDCRHD4": "Coronary heart disease", "CVDSTRK3": "Stroke",
    "HAVARTH4": "Arthritis", "CHCCOPD3": "COPD", "EXERANY2": "Physical activity",
    "SMOKE100": "Smoked 100+ cigarettes", "ALCDAY4": "Share of days with alcohol",
    "PHYSHLTH": "Poor physical health days", "MENTHLTH": "Poor mental health days",
    "SLEPTIM1": "Sleep hours", "PERSDOC3": "Personal doctor", "MEDCOST1": "Could not afford doctor",
    "PNEUVAC4": "Pneumonia vaccine", "DIFFWALK": "Difficulty walking", "EMPLOY1": "Employment",
    "MARITAL": "Marital status", "CHECKUP1": "Time since checkup", "CHOLCHK3": "Time since cholesterol check",
}

YES_NO = {0: "No", 1: "Yes"}
CODES = {
    "_AGEG5YR": {1: "18–24", 2: "25–29", 3: "30–34", 4: "35–39", 5: "40–44", 6: "45–49", 7: "50–54",
                 8: "55–59", 9: "60–64", 10: "65–69", 11: "70–74", 12: "75–79", 13: "80+"},
    "GENHLTH": {1: "Poor", 2: "Fair", 3: "Good", 4: "Very good", 5: "Excellent"},
    "INCOME3": {1: "<$10k", 2: "$10–15k", 3: "$15–20k", 4: "$20–25k", 5: "$25–35k", 6: "$35–50k",
                7: "$50–75k", 8: "$75–100k", 9: "$100–150k", 10: "$150–200k", 11: "$200k+"},
    "EDUCA": {1: "Never attended / kindergarten", 2: "Grades 1–8", 3: "Grades 9–11",
              4: "High school / GED", 5: "Some college", 6: "College graduate"},
    "SEXVAR": {0: "Male", 1: "Female"},
    "BPHIGH6": {0: "No", 1: "Yes", 2: "Only during pregnancy", 4: "Borderline"},
}


def label(col):
    return LABELS.get(col, col)


def code_label(col, value):
    mapping = CODES.get(col, YES_NO if col in CAT_FEATURES and col not in ("PRIMINS2", "PERSDOC3",
                        "MARITAL", "RENTHOM1", "EMPLOY1", "TETANUS1") else {})
    return mapping.get(int(value), str(int(value))) if pd.notna(value) else value


@st.cache_data
def load_data():
    """Cleaned dataset exported from the notebook (after audit, feature engineering and outlier removal)."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def get_split():
    """Same 80/20 stratified split as in the notebook."""
    df = load_data()
    X, y = df[FEATURES], df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)


def make_preprocessor(scale):
    """scale=True for LR and SVM (scaling + drop first category), scale=False for tree models."""
    num_ord = StandardScaler() if scale else "passthrough"
    drop = "first" if scale else "if_binary"
    ohe = OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False)
    return ColumnTransformer([("num_ord", num_ord, NUM_FEATURES + ORD_FEATURES),
                              ("cat", ohe, CAT_FEATURES)], remainder="drop")


@st.cache_resource(show_spinner="Training the final Logistic Regression on the full training set...")
def final_model():
    """Final model from the notebook: Logistic Regression, C = 0.1, balanced class weights."""
    from sklearn.pipeline import Pipeline
    X_train, X_test, y_train, y_test = get_split()
    model = Pipeline([("preprocess", make_preprocessor(scale=True)),
                      ("model", LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))])
    model.fit(X_train, y_train)
    return model


@st.cache_data
def train_means():
    """Average of each preprocessed column in the training set (used to explain predictions)."""
    X_train = get_split()[0]
    return final_model().named_steps["preprocess"].transform(X_train).mean(axis=0)
