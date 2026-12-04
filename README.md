# Predicting Self-Reported Diabetes Among U.S. Adults (CDC BRFSS 2025)

End-to-end machine learning project for **6COSC017C Machine Learning and Data Analytics** (Student ID 00018760).
It predicts whether a U.S. adult reports having diabetes from demographic, socioeconomic, lifestyle and
health-related survey answers.

**Live app:** <!-- paste your Streamlit Community Cloud link here -->

## Results

| Model (tuned, 5-fold CV) | CV ROC-AUC |
|---|---|
| Logistic Regression (selected) | 0.830 ± 0.005 |
| SVM (RBF) | 0.833 ± 0.005 |
| Random Forest | 0.831 ± 0.007 |
| Gradient Boosting | 0.834 ± 0.006 |

Final model on the untouched test set (29,290 respondents): **ROC-AUC 0.830**, PR-AUC 0.468.
At threshold 0.60 it finds 66.9% of diabetic respondents (precision 41.1%).

## Repository structure

```
├── diabetes_brfss.ipynb       # notebook: data load, EDA, preparation, training, evaluation
├── app/
│   ├── Home.py                # Streamlit entry point
│   ├── utils.py               # shared data loading, features and model helpers
│   ├── pages/                 # Data Exploration, Preprocessing, Model Training, Evaluation, Prediction
│   └── data/                  # cleaned dataset exported by the notebook
├── requirements.txt           # pinned dependencies
├── Dockerfile                 # containerised app
└── LICENSE                    # MIT
```

## Data

- Source: CDC Behavioral Risk Factor Surveillance System 2025,
  https://www.cdc.gov/brfss/annual_data/annual_2025.html (SAS transport file `LLCP2025.XPT`).
- BRFSS data are U.S. government public-domain data.
- The raw file (~1 GB) is not stored in the repository. Download it, unzip it and place `LLCP2025.XPT`
  next to the notebook.

## Setup

Requires Python 3.13.

```bash
git clone <your-repo-url>
cd diabetes-brfss-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter lab diabetes_brfss.ipynb
```

Run all cells. The last section exports the cleaned dataset to `app/data/brfss_2025_clean.csv.gz`,
which the app uses.

## Run the app

```bash
streamlit run app/Home.py
```

The app trains the final Logistic Regression (C = 0.1) on the same 80/20 split as the notebook when it starts,
so its test results match the notebook.

### With Docker

```bash
docker build -t diabetes-brfss .
docker run -p 8501:8501 diabetes-brfss
```

Then open http://localhost:8501.

## App pages

1. **Data Exploration**: interactive dashboard with filters, diabetes prevalence by feature, distributions, correlations
2. **Preprocessing**: cleaning steps and how scaling and one-hot encoding change the data for each model type
3. **Model Training**: train any of the four models with chosen hyperparameters and view cross-validated metrics
4. **Evaluation**: model comparison, test-set results with an adjustable threshold, ROC curve, confusion matrix, odds ratios
5. **Prediction**: enter a respondent's answers and get the predicted probability of diabetes

## Disclaimer

Educational project based on self-reported survey data. It is not a medical diagnostic tool.
