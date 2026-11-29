import ast
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# repo root, so paths work whatever folder streamlit is started from
ROOT = Path(__file__).resolve().parents[1]
REPO_URL = 'https://github.com/khusan2006/nursing-home-rating-ml'

NUM_FEATURES = ['Number of Certified Beds', 'occupancy',
                'Reported Nurse Aide Staffing Hours per Resident per Day',
                'Reported LPN Staffing Hours per Resident per Day',
                'Reported RN Staffing Hours per Resident per Day',
                'Reported Physical Therapist Staffing Hours per Resident Per Day',
                'weekend_ratio', 'rn_share',
                'Total nursing staff turnover', 'Registered Nurse turnover',
                'Number of administrators who have left the nursing home',
                'Nursing Case-Mix Index', 'years_certified', 'in_chain', 'chain_size',
                'own_owners', 'own_org_share']

CAT_FEATURES = ['State', 'Ownership Type', 'Provider Type', 'Urban',
                'Provider Resides in Hospital', 'Continuing Care Retirement Community',
                'Provider Changed Ownership in Last 12 Months',
                'With a Resident and Family Council',
                'Automatic Sprinkler Systems in All Required Areas']

# short labels for charts and inputs (the CMS names are too long to read)
SHORT_NAMES = {
    'Number of Certified Beds': 'Beds',
    'occupancy': 'Occupancy',
    'Reported Nurse Aide Staffing Hours per Resident per Day': 'Aide hours / resident / day',
    'Reported LPN Staffing Hours per Resident per Day': 'LPN hours / resident / day',
    'Reported RN Staffing Hours per Resident per Day': 'RN hours / resident / day',
    'Reported Physical Therapist Staffing Hours per Resident Per Day': 'PT hours / resident / day',
    'weekend_ratio': 'Weekend staffing ratio',
    'rn_share': 'RN share of nurse hours',
    'Total nursing staff turnover': 'Nursing staff turnover %',
    'Registered Nurse turnover': 'RN turnover %',
    'Number of administrators who have left the nursing home': 'Administrators who left',
    'Nursing Case-Mix Index': 'Case-mix index',
    'years_certified': 'Years certified',
    'in_chain': 'In a chain',
    'chain_size': 'Homes in chain',
    'own_owners': 'Number of owners',
    'own_org_share': 'Share of company owners',
    'State': 'State',
    'Ownership Type': 'Ownership type',
    'Provider Type': 'Provider type',
    'Urban': 'Urban',
    'Provider Resides in Hospital': 'Inside a hospital',
    'Continuing Care Retirement Community': 'Retirement community',
    'Provider Changed Ownership in Last 12 Months': 'Ownership changed (12 mo)',
    'With a Resident and Family Council': 'Family council',
    'Automatic Sprinkler Systems in All Required Areas': 'Sprinklers',
}

# state -> FIPS code, for the US map (territories are not on the map)
STATE_FIPS = {
    'AL': 1, 'AK': 2, 'AZ': 4, 'AR': 5, 'CA': 6, 'CO': 8, 'CT': 9, 'DE': 10, 'DC': 11,
    'FL': 12, 'GA': 13, 'HI': 15, 'ID': 16, 'IL': 17, 'IN': 18, 'IA': 19, 'KS': 20,
    'KY': 21, 'LA': 22, 'ME': 23, 'MD': 24, 'MA': 25, 'MI': 26, 'MN': 27, 'MS': 28,
    'MO': 29, 'MT': 30, 'NE': 31, 'NV': 32, 'NH': 33, 'NJ': 34, 'NM': 35, 'NY': 36,
    'NC': 37, 'ND': 38, 'OH': 39, 'OK': 40, 'OR': 41, 'PA': 42, 'RI': 44, 'SC': 45,
    'SD': 46, 'TN': 47, 'TX': 48, 'UT': 49, 'VT': 50, 'VA': 51, 'WA': 53, 'WV': 54,
    'WI': 55, 'WY': 56,
}


def short(col):
    return SHORT_NAMES.get(col, col)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'data/processed/app_data.csv')


@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'models/final_model.joblib')


@st.cache_data
def load_results():
    return pd.read_csv(ROOT / 'models/test_results.csv', index_col='model')


def split_data(df):
    # same split as the notebook (C.5)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df['below_avg']
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def make_preprocessor():
    # same preprocessing as the notebook (C.6)
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                         ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', num_pipe, NUM_FEATURES),
                              ('cat', cat_pipe, CAT_FEATURES)])


@st.cache_resource
def load_all_models():
    # only the Random Forest is saved; the other 3 are refitted with the notebook's best params
    df = load_data()
    X_train, _, y_train, _ = split_data(df)
    best = {name: ast.literal_eval(params) for name, params in load_results()['best params'].items()}
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000),
        'KNN': KNeighborsClassifier(),
        'Naive Bayes': GaussianNB(),
    }
    fitted = {}
    for name, clf in models.items():
        pipe = Pipeline([('prep', make_preprocessor()), ('model', clf)])
        pipe.set_params(**best[name])
        fitted[name] = pipe.fit(X_train, y_train)
    fitted['Random Forest'] = load_model()
    return fitted


@st.cache_data
def test_probabilities():
    df = load_data()
    _, X_test, _, y_test = split_data(df)
    probs = {name: m.predict_proba(X_test)[:, 1] for name, m in load_all_models().items()}
    return probs, y_test.to_numpy()


@st.cache_data
def feature_importance():
    df = load_data()
    _, X_test, _, y_test = split_data(df)
    result = permutation_importance(load_model(), X_test, y_test, scoring='roc_auc',
                                    n_repeats=5, random_state=42)  # n_jobs=-1 copies the forest per worker: OOM on Streamlit Cloud
    return (pd.DataFrame({'feature': [short(c) for c in X_test.columns],
                          'AUC drop': result.importances_mean,
                          'std': result.importances_std})
            .sort_values('AUC drop', ascending=False))
