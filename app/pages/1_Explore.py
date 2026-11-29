import altair as alt
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from common import NUM_FEATURES, STATE_FIPS, load_data, short

st.set_page_config(page_title='Explore', layout='wide')
st.title('Explore the data')

df = load_data()
overall_rate = df['below_avg'].mean()

states = st.sidebar.multiselect('State', sorted(df['State'].unique()))
owners = st.sidebar.multiselect('Ownership type', sorted(df['Ownership Type'].unique()))
if states:
    df = df[df['State'].isin(states)]
if owners:
    df = df[df['Ownership Type'].isin(owners)]

if len(df) == 0:
    st.warning('No homes match these filters.')
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric('Homes', f'{len(df):,}')
c2.metric('Below average', f"{df['below_avg'].mean():.0%}",
          delta=f"{df['below_avg'].mean() - overall_rate:+.0%} vs all homes" if states or owners else None,
          delta_color='inverse')
c3.metric('Median RN hours per resident per day',
          f"{df['Reported RN Staffing Hours per Resident per Day'].median():.2f}")

PCT = alt.Axis(format='%')


def rate_by(col):
    return df.groupby(col)['below_avg'].agg(rate='mean', homes='size').reset_index()


left, right = st.columns(2)
with left:
    st.subheader('Overall rating')
    stars = df['Overall Rating'].value_counts().sort_index().reset_index()
    stars.columns = ['stars', 'homes']
    stars['group'] = stars['stars'].map(lambda s: 'below average (1-2)' if s <= 2 else 'not below average (3-5)')
    st.altair_chart(alt.Chart(stars).mark_bar().encode(
        x=alt.X('stars:O', axis=alt.Axis(labelAngle=0)), y='homes:Q',
        color=alt.Color('group:N', legend=alt.Legend(orient='bottom', title=None, direction='vertical',
                                                     labelLimit=0)),
        tooltip=['stars', 'homes']).properties(height=320), width='stretch')
with right:
    st.subheader('Below average by ownership type')
    own = rate_by('Ownership Type')
    st.altair_chart(alt.Chart(own).mark_bar().encode(
        x=alt.X('rate:Q', axis=PCT, title='share below average'),
        y=alt.Y('Ownership Type:N', sort='-x', title=None, axis=alt.Axis(labelLimit=0, labelOverlap=False)),
        tooltip=['Ownership Type', alt.Tooltip('rate:Q', format='.0%'), 'homes']).properties(height=26 * len(own)),
        width='stretch')

st.subheader('Below average by state')
state_rate = rate_by('State')
state_rate['id'] = state_rate['State'].map(STATE_FIPS)
on_map = state_rate.dropna(subset=['id'])
states_shape = alt.topo_feature('https://cdn.jsdelivr.net/npm/vega-datasets@2.11.0/data/us-10m.json', 'states')
background = alt.Chart(states_shape).mark_geoshape(fill='#e6e6e6', stroke='white')
choropleth = alt.Chart(states_shape).mark_geoshape(stroke='white').encode(
    color=alt.Color('rate:Q', scale=alt.Scale(scheme='orangered'), legend=alt.Legend(format='%', title='below average')),
    tooltip=['State:N', alt.Tooltip('rate:Q', format='.0%', title='below average'), 'homes:Q'],
).transform_lookup(lookup='id', from_=alt.LookupData(on_map, 'id', ['State', 'rate', 'homes']))
st.altair_chart((background + choropleth).project('albersUsa').properties(height=420), width='stretch')
st.caption('Each state runs its own inspections, so part of this difference reflects how strict the '
           'inspectors are, not only how good the homes are. Territories (e.g. PR, GU) are not on the map.')

with st.expander('All states as a bar chart'):
    st.altair_chart(alt.Chart(state_rate).mark_bar().encode(
        x=alt.X('State:N', sort='-y'), y=alt.Y('rate:Q', axis=PCT, title='share below average'),
        tooltip=['State', alt.Tooltip('rate:Q', format='.0%'), 'homes']).properties(height=300),
        width='stretch')

st.subheader('Feature vs target')
col = st.selectbox('Column', NUM_FEATURES, index=4, format_func=short)
plot_df = df.assign(group=df['below_avg'].map({0: 'not below average', 1: 'below average'}))
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=plot_df, x='group', y=col, ax=ax, showfliers=False,
                order=['not below average', 'below average'])
    ax.set_xlabel('')
    ax.set_ylabel(short(col))
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=plot_df, x=col, hue='group', kde=True, ax=ax,
                 hue_order=['not below average', 'below average'])
    ax.set_xlabel(short(col))
    st.pyplot(fig)

st.subheader('Spearman correlation with the target')
corr = df[NUM_FEATURES + ['below_avg']].corr(method='spearman')
corr_target = corr['below_avg'].drop('below_avg').reset_index()
corr_target.columns = ['feature', 'correlation']
corr_target['feature'] = corr_target['feature'].map(short)
st.altair_chart(alt.Chart(corr_target).mark_bar().encode(
    x=alt.X('correlation:Q', title='Spearman correlation with below average'),
    y=alt.Y('feature:N', sort='x', title=None, axis=alt.Axis(labelLimit=0, labelOverlap=False)),
    color=alt.condition('datum.correlation > 0', alt.value('#d6604d'), alt.value('#4393c3')),
    tooltip=['feature', alt.Tooltip('correlation:Q', format='.2f')]).properties(height=26 * len(corr_target)),
    width='stretch')
st.caption('Red: higher values go with more below-average homes. Blue: higher values go with fewer.')

with st.expander('Full correlation matrix'):
    labelled = corr.rename(index=short, columns=short).rename(index={'below_avg': 'below average'},
                                                              columns={'below_avg': 'below average'})
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(labelled, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
