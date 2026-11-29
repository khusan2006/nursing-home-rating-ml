import pandas as pd
import streamlit as st

from common import CAT_FEATURES, NUM_FEATURES, load_data, split_data

st.set_page_config(page_title='Preprocessing', layout='wide')
st.title('Preprocessing choices')

df = load_data()

st.subheader('1. Target')
st.markdown('126 homes have no overall rating and are dropped. '
            '`below_avg` = 1 when the rating is 1 or 2 stars.')

st.subheader('2. Error values')
st.table(pd.DataFrame({
    'problem': ['Residents more than 1.1 times the beds',
                'Total nurse staffing over 10 hours per resident per day',
                "Sprinkler value 'Data Not Available'"],
    'homes': ['98', '29', '42'],
    'fix': ['occupancy set to missing', 'staffing columns set to missing', 'set to missing'],
}))

st.subheader('3. New features')
st.table(pd.DataFrame({
    'feature': ['occupancy', 'years_certified', 'in_chain', 'chain_size',
                'weekend_ratio', 'rn_share', 'own_org_share'],
    'how it is made': ['residents / beds', '2026 - year first certified', '1 if the home has a chain ID',
                       'homes in the chain (0 if none)', 'weekend hours / weekly hours',
                       'RN hours / all nurse hours', 'company owners / all owners'],
}))

st.subheader('4. Leakage removed')
st.markdown("""
These columns are dropped because CMS builds the overall rating from them:
health inspection, staffing and quality ratings, the weighted survey score,
citations and fines. Keeping them would let the model copy the CMS formula.
""")

st.subheader('5. Missing values left')
X = df[NUM_FEATURES + CAT_FEATURES]
missing = X.isna().mean().sort_values(ascending=False)
st.bar_chart(missing[missing > 0])
st.markdown('Numbers are filled with the **median** (columns are skewed), '
            'categories with the **most frequent** value.')

st.subheader('6. Split and pipeline')
X_train, X_test, _, _ = split_data(df)
c1, c2 = st.columns(2)
c1.metric('Training homes', f'{len(X_train):,}')
c2.metric('Test homes', f'{len(X_test):,}')
st.markdown("""
80/20 stratified split, so both parts keep 39% below average.

Pipeline, fitted on the training data only:
- numbers: median imputer → StandardScaler
- categories: most frequent imputer → OneHotEncoder
""")

with st.expander('Features used'):
    st.write('Numeric:', NUM_FEATURES)
    st.write('Categorical:', CAT_FEATURES)
