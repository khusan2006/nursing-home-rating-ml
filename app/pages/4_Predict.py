import numpy as np
import pandas as pd
import streamlit as st

from common import CAT_FEATURES, NUM_FEATURES, load_data, load_model, short, split_data

st.set_page_config(page_title='Predict', layout='wide')
st.title('Predict for one nursing home')

df = load_data()
model = load_model()
_, X_test, _, _ = split_data(df)
test = df.loc[X_test.index]

st.markdown("""
Start from a **real home in the test set** (homes the model never saw while training), then change
any value to see how the risk moves. Homes from the training set are not offered: the forest has
memorised them, so their predictions would look perfect and prove nothing.
""")

# the test home whose numbers are closest to the median of every column
@st.cache_data
def typical_home_index():
    num = test[NUM_FEATURES]
    distance = ((num - num.median()) / num.std()).abs().sum(axis=1)
    return distance[num.notna().all(axis=1)].idxmin()


START_OPTIONS = ['A typical home', 'A random below-average home', 'A random home that is not below average']
start = st.radio('Start from', START_OPTIONS, horizontal=True)

if st.session_state.get('start') != start or 'home_idx' not in st.session_state:
    st.session_state['start'] = start
    st.session_state['home_idx'] = None

pick_again = start != START_OPTIONS[0] and st.button('Pick another home')
if st.session_state['home_idx'] is None or pick_again:
    if start == START_OPTIONS[0]:
        st.session_state['home_idx'] = typical_home_index()
    else:
        wanted = 1 if start == START_OPTIONS[1] else 0
        pool = test.index[test['below_avg'] == wanted]
        st.session_state['home_idx'] = int(np.random.default_rng().choice(pool))

idx = st.session_state['home_idx']
row = df.loc[idx]

# missing values start at what the pipeline would fill in (median / most frequent)
home = {}
for col in NUM_FEATURES:
    home[col] = float(row[col]) if pd.notna(row[col]) else float(df[col].median())
for col in CAT_FEATURES:
    home[col] = row[col] if pd.notna(row[col]) else df[col].mode()[0]


def key(col):
    # widgets get a new key per home, so they reset when the home changes
    return f'{col}_{idx}'


def choose(col):
    options = sorted(df[col].dropna().unique())
    home[col] = st.selectbox(short(col), options, index=options.index(home[col]), key=key(col))


def number(col, low, high, step):
    value = float(min(max(home[col], low), high))
    fmt = '%.0f' if step >= 1 else '%.2f'
    home[col] = st.number_input(short(col), low, high, value, step, format=fmt, key=key(col))


left, right = st.columns(2)
with left:
    st.subheader('Home')
    choose('State')
    choose('Ownership Type')
    number('Number of Certified Beds', 1.0, 1000.0, 1.0)
    home['occupancy'] = st.slider('Occupancy (residents / beds)', 0.0, 1.1,
                                  float(round(home['occupancy'], 2)), key=key('occupancy'))
    number('chain_size', 0.0, 400.0, 1.0)
    home['in_chain'] = int(home['chain_size'] > 0)

with right:
    st.subheader('Staff')
    aide = st.slider('Nurse aide hours per resident per day', 0.0, 6.0,
                     float(round(min(home['Reported Nurse Aide Staffing Hours per Resident per Day'], 6.0), 2)),
                     key=key('aide'))
    lpn = st.slider('LPN hours per resident per day', 0.0, 3.0,
                    float(round(min(home['Reported LPN Staffing Hours per Resident per Day'], 3.0), 2)),
                    key=key('lpn'))
    rn = st.slider('RN hours per resident per day', 0.0, 3.0,
                   float(round(min(home['Reported RN Staffing Hours per Resident per Day'], 3.0), 2)),
                   key=key('rn'))
    home['Reported Nurse Aide Staffing Hours per Resident per Day'] = aide
    home['Reported LPN Staffing Hours per Resident per Day'] = lpn
    home['Reported RN Staffing Hours per Resident per Day'] = rn
    # notebook: rn_share = RN / (aide + LPN + RN)
    if aide + lpn + rn > 0:
        home['rn_share'] = rn / (aide + lpn + rn)
    home['Total nursing staff turnover'] = st.slider('Total nursing staff turnover (%)', 0.0, 100.0,
                                                     float(round(home['Total nursing staff turnover'], 1)),
                                                     key=key('turnover'))
    home['Registered Nurse turnover'] = st.slider('RN turnover (%)', 0.0, 100.0,
                                                  float(round(home['Registered Nurse turnover'], 1)),
                                                  key=key('rn_turnover'))

with st.expander('More details (all other features)'):
    c1, c2, c3 = st.columns(3)
    with c1:
        number('Reported Physical Therapist Staffing Hours per Resident Per Day', 0.0, 2.0, 0.01)
        number('weekend_ratio', 0.0, 2.0, 0.01)
        number('Number of administrators who have left the nursing home', 0.0, 20.0, 1.0)
    with c2:
        number('Nursing Case-Mix Index', 0.5, 3.0, 0.01)
        number('years_certified', 0.0, 70.0, 1.0)
        number('own_owners', 0.0, 50.0, 1.0)
        number('own_org_share', 0.0, 1.0, 0.05)
    with c3:
        for col in CAT_FEATURES[2:]:
            choose(col)

X_new = pd.DataFrame([home])[NUM_FEATURES + CAT_FEATURES]
risk = model.predict_proba(X_new)[0, 1]
base_rate = df['below_avg'].mean()

st.divider()
c1, c2, c3 = st.columns(3)
c1.metric('Risk of being below average', f'{risk:.0%}',
          delta=f'{risk - base_rate:+.0%} vs the {base_rate:.0%} average', delta_color='inverse')
c2.metric('Prediction (threshold 0.5)', 'Below average' if risk >= 0.5 else 'Not below average')
c3.metric('Real CMS rating of the starting home', f"{int(row['Overall Rating'])} stars",
          'below average' if row['below_avg'] == 1 else 'not below average', delta_color='off')
st.progress(float(risk))
st.caption('The real rating belongs to the home you started from. Once you change values, '
           'the prediction is for a made-up home.')

with st.expander('All values sent to the model'):
    shown = X_new.T.astype(str).rename(columns={0: 'value'})
    shown.index = [short(c) for c in shown.index]
    st.dataframe(shown)
