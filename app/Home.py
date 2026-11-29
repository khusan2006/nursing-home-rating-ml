import streamlit as st

from common import CAT_FEATURES, NUM_FEATURES, REPO_URL, load_data, load_results

st.set_page_config(page_title='Nursing home risk', layout='wide')

st.title('Predicting below-average US nursing homes')
st.caption('MLDA coursework · student 00017694 · CMS Care Compare, October 2026')

df = load_data()
results = load_results()

c1, c2, c3, c4 = st.columns(4)
c1.metric('Nursing homes', f'{len(df):,}')
c2.metric('Below average (1-2 stars)', f"{df['below_avg'].mean():.0%}")
c3.metric('Features used', len(NUM_FEATURES) + len(CAT_FEATURES),
          f'{len(NUM_FEATURES)} numeric, {len(CAT_FEATURES)} categorical', delta_color='off')
c4.metric('Final model test AUC', f"{results.loc['Random Forest', 'test AUC']:.2f}",
          'Random Forest', delta_color='off')

st.markdown("""
### The problem
The US government (CMS) gives every nursing home an overall rating from 1 to 5 stars.
This project predicts whether a home is **below average (1 or 2 stars)** from how it is run:
staffing, staff turnover, size, occupancy, ownership and chains.

This could help families, hospital discharge planners and regulators spot homes at risk
before the next inspection.

### The data
CMS Nursing Home Care Compare, October 2026 (public domain). Four files are joined on the
CMS Certification Number: provider info, health citations, penalties and ownership.

### Leakage
CMS builds the overall rating from inspection, staffing and quality ratings. Those columns,
and the scores and citations they come from, are removed before modelling.
""")

st.markdown('### Pages')
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.page_link('pages/1_Explore.py', label='Explore', icon='📊')
    st.caption('Charts of the data, a US map and correlations')
with c2:
    st.page_link('pages/2_Preprocessing.py', label='Preprocessing', icon='🧹')
    st.caption('Cleaning, new features and what was removed')
with c3:
    st.page_link('pages/3_Models.py', label='Models', icon='🤖')
    st.caption('4 models, ROC curves, threshold and feature importance')
with c4:
    st.page_link('pages/4_Predict.py', label='Predict', icon='🔮')
    st.caption("Change a real home's details and see its risk")

st.divider()
st.markdown(f'Code, notebook and data: [GitHub repository]({REPO_URL}) · '
            'Data source: [CMS Provider Data Catalog](https://data.cms.gov/provider-data/topics/nursing-homes)')
