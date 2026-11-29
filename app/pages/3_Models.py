import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import (feature_importance, load_data, load_model, load_results, make_preprocessor,
                    split_data, test_probabilities)

st.set_page_config(page_title='Models', layout='wide')
st.title('Models and evaluation')

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

st.subheader('Comparison on the test set')
results = load_results()
# green reads in both light and dark mode
st.dataframe(results.drop(columns='best params').style.format('{:.3f}')
             .highlight_max(axis=0, props='font-weight: bold; color: #2e9e5b'),
             width='stretch')
with st.expander('Best hyperparameters per model (5-fold CV, scored by ROC-AUC)'):
    st.dataframe(results[['best params']], width='stretch')
st.markdown('Random Forest has the best **CV** AUC, so it is the final model. '
            'The test set is used only to confirm the choice, not to make it.')

st.subheader('ROC curves on the test set')
with st.spinner('Scoring the test set with all 4 models...'):
    probs, y_true = test_probabilities()
curves = []
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_true, p)
    curves.append(pd.DataFrame({'False positive rate (1 - TNR)': fpr, 'True positive rate (TPR)': tpr,
                                'model': f'{name} (AUC {roc_auc_score(y_true, p):.3f})'}))
curves = pd.concat(curves)
diagonal = pd.DataFrame({'x': [0, 1], 'y': [0, 1]})
roc_chart = (alt.Chart(curves).mark_line().encode(
                x='False positive rate (1 - TNR):Q', y='True positive rate (TPR):Q',
                color=alt.Color('model:N', legend=alt.Legend(orient='bottom', columns=2, labelLimit=0)))
             + alt.Chart(diagonal).mark_line(strokeDash=[4, 4], color='gray').encode(x='x', y='y'))
st.altair_chart(roc_chart.properties(height=420), width='stretch')
st.caption('The closer a curve gets to the top-left corner, the better the model ranks risky homes '
           'above safe ones. The dashed line is guessing (AUC 0.5).')

st.subheader('Final model: Random Forest')
rf_prob = probs['Random Forest']
threshold = st.slider('Decision threshold: flag a home when its risk is at least', 0.05, 0.95, 0.50, 0.05)
y_pred = (rf_prob >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

c1, c2, c3, c4 = st.columns(4)
c1.metric('TPR (bad homes caught)', f'{tp / (tp + fn):.0%}')
c2.metric('TNR (good homes cleared)', f'{tn / (tn + fp):.0%}')
c3.metric('Precision (flags that are right)', f'{tp / (tp + fp):.0%}' if tp + fp else '-')
c4.metric('Homes flagged', f'{tp + fp:,} of {len(y_true):,}')

left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='viridis', ax=ax,
                xticklabels=['not below', 'below'], yticklabels=['not below', 'below'])
    ax.set_xlabel('predicted')
    ax.set_ylabel('actual')
    st.pyplot(fig)
with right:
    grid = np.arange(0.05, 0.96, 0.05)
    trade = pd.DataFrame({'threshold': grid,
                          'TPR': [(rf_prob[y_true == 1] >= t).mean() for t in grid],
                          'TNR': [(rf_prob[y_true == 0] < t).mean() for t in grid]})
    trade = trade.melt('threshold', var_name='metric', value_name='rate')
    lines = alt.Chart(trade).mark_line(point=True).encode(
        x='threshold:Q', y=alt.Y('rate:Q', axis=alt.Axis(format='%')), color='metric:N')
    rule = alt.Chart(pd.DataFrame({'threshold': [threshold]})).mark_rule(color='gray').encode(x='threshold:Q')
    st.altair_chart((lines + rule).properties(height=330), width='stretch')
st.markdown("""
A lower threshold catches more below-average homes but flags more good ones.
A **family** choosing a home might accept many false alarms to avoid a bad home (low threshold).
A **regulator** with few inspectors wants most flags to be right (higher threshold).
""")

train_auc = roc_auc_score(y_train, load_model().predict_proba(X_train)[:, 1])
cv_auc, test_auc = results.loc['Random Forest', ['CV AUC', 'test AUC']]
st.info(f'Training AUC is {train_auc:.2f} against {test_auc:.2f} on the test set: deep trees memorise the '
        f'training homes. The CV AUC ({cv_auc:.3f}) and test AUC ({test_auc:.3f}) agree, so about '
        f'{test_auc:.2f} is a reliable estimate of how the model does on new homes.')

st.subheader('What drives the prediction')
with st.spinner('Shuffling each feature on the test set...'):
    importance = feature_importance()
bars = alt.Chart(importance).mark_bar().encode(
    x=alt.X('AUC drop:Q', title='Drop in test AUC when the feature is shuffled'),
    y=alt.Y('feature:N', sort='-x', title=None, axis=alt.Axis(labelLimit=0, labelOverlap=False)),
    tooltip=['feature', alt.Tooltip('AUC drop:Q', format='.4f'), alt.Tooltip('std:Q', format='.4f')])
st.altair_chart(bars.properties(height=26 * len(importance)), width='stretch')
st.caption('Permutation importance: shuffle one column on the test set and measure how much worse the '
           'model ranks homes. A bigger drop means the model relies on that feature more. '
           'It shows what the model uses, not what causes a low rating.')

st.subheader('Train a model yourself')
name = st.selectbox('Algorithm', ['Logistic Regression', 'KNN', 'Naive Bayes', 'Random Forest'])

if name == 'Logistic Regression':
    C = st.select_slider('C (regularisation)', [0.01, 0.1, 1, 10], value=0.1)
    clf = LogisticRegression(C=C, max_iter=2000)
elif name == 'KNN':
    k = st.slider('k (neighbours)', 5, 201, 151, step=2)
    weights = st.radio('weights', ['uniform', 'distance'], index=1)
    clf = KNeighborsClassifier(n_neighbors=k, weights=weights)
elif name == 'Naive Bayes':
    vs = st.select_slider('var_smoothing', [1e-9, 1e-6, 1e-3, 1e-1], value=1e-1)
    clf = GaussianNB(var_smoothing=vs)
else:
    n = st.slider('trees', 50, 300, 100, step=50)
    depth = st.select_slider('max_depth', [5, 10, 20, None], value=20)
    leaf = st.slider('min_samples_leaf', 1, 20, 1)
    clf = RandomForestClassifier(n_estimators=n, max_depth=depth, min_samples_leaf=leaf,
                                 random_state=42, n_jobs=-1)

if st.button('Train and test'):
    with st.spinner('Training...'):
        pipe = Pipeline([('prep', make_preprocessor()), ('model', clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        report = classification_report(y_test, pred, output_dict=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('test AUC', round(roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1]), 3))
    c2.metric('TPR (recall)', round(report['1']['recall'], 3))
    c3.metric('TNR', round(report['0']['recall'], 3))
    c4.metric('precision', round(report['1']['precision'], 3))
