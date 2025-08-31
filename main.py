# main.py
# Full AI Bias Audit Pipeline using AIF360

from aif360.datasets import AdultDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing, OptimPreproc
from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing
from aif360.algorithms.preprocessing.optim_preproc_helpers.data_preproc_functions import load_preproc_data_adult
from aif360.algorithms.preprocessing.optim_preproc_helpers.distortion_functions import get_distortion_adult
from aif360.algorithms.preprocessing.optim_preproc_helpers.opt_tools import OptTools

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings("ignore")  # suppress warnings

# ======================================
# 1. Load Dataset
# ======================================
dataset = AdultDataset()
privileged_groups = [{'sex': 1}]
unprivileged_groups = [{'sex': 0}]

print("Dataset shape:", dataset.features.shape)
print("Labels distribution:", dataset.labels.shape)
print("Protected attribute names:", dataset.protected_attribute_names)
print("Privileged classes:", dataset.privileged_protected_attributes)
print("Unprivileged classes:", dataset.unprivileged_protected_attributes)

# ======================================
# 2. Baseline Model (No Mitigation)
# ======================================
dataset_train, dataset_test = dataset.split([0.7], shuffle=True)

X_train = dataset_train.features
y_train = dataset_train.labels.ravel()
X_test = dataset_test.features
y_test = dataset_test.labels.ravel()

clf_baseline = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf_baseline.fit(X_train, y_train)
y_pred_baseline = clf_baseline.predict(X_test)

dataset_pred_baseline = dataset_test.copy()
dataset_pred_baseline.labels = y_pred_baseline.reshape(-1,1)

print("\n=== Baseline ===")
print("Accuracy:", accuracy_score(y_test, y_pred_baseline))

classified_metric_baseline = ClassificationMetric(dataset_test,
                                                   dataset_pred_baseline,
                                                   unprivileged_groups=unprivileged_groups,
                                                   privileged_groups=privileged_groups)
print("Disparate Impact:", classified_metric_baseline.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_baseline.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_baseline.average_odds_difference())
print("Statistical Parity Difference:", classified_metric_baseline.statistical_parity_difference())

# ======================================
# 3. Pre-processing: Reweighing
# ======================================
RW = Reweighing(unprivileged_groups=unprivileged_groups,
                privileged_groups=privileged_groups)
RW.fit(dataset_train)
dataset_transf_train_rw = RW.transform(dataset_train)

clf_rw = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf_rw.fit(dataset_transf_train_rw.features,
           dataset_transf_train_rw.labels.ravel(),
           logisticregression__sample_weight=dataset_transf_train_rw.instance_weights)

y_pred_rw = clf_rw.predict(X_test)
dataset_pred_rw = dataset_test.copy()
dataset_pred_rw.labels = y_pred_rw.reshape(-1,1)

print("\n=== After Reweighing ===")
print("Accuracy:", accuracy_score(y_test, y_pred_rw))

classified_metric_rw = ClassificationMetric(dataset_test,
                                            dataset_pred_rw,
                                            unprivileged_groups=unprivileged_groups,
                                            privileged_groups=privileged_groups)
print("Disparate Impact (Predictions):", classified_metric_rw.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_rw.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_rw.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_rw.statistical_parity_difference())

# ======================================
# 4. Pre-processing: Optimized Preprocessing
# ======================================
dataset_op = load_preproc_data_adult()
dataset_orig_train_op, dataset_orig_test_op = dataset_op.split([0.7], shuffle=True)

OP_options = {"distortion_fun": get_distortion_adult,
              "epsilon": 0.05,
              "clist": [0.99, 1.99, 2.99],
              "dlist": [.1, .05, 0]}

OP = OptimPreproc(OptTools, OP_options,
                  unprivileged_groups=unprivileged_groups,
                  privileged_groups=privileged_groups)

OP = OP.fit(dataset_orig_train_op)
dataset_transf_train_op = OP.transform(dataset_orig_train_op, transform_Y=True)
dataset_transf_test_op = OP.transform(dataset_orig_test_op, transform_Y=True)

clf_op = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf_op.fit(dataset_transf_train_op.features,
           dataset_transf_train_op.labels.ravel())

y_pred_op = clf_op.predict(dataset_transf_test_op.features)
dataset_pred_op = dataset_transf_test_op.copy()
dataset_pred_op.labels = y_pred_op.reshape(-1,1)

print("\n=== After Optimized Preprocessing ===")
print("Accuracy:", accuracy_score(dataset_transf_test_op.labels, y_pred_op))

classified_metric_op = ClassificationMetric(dataset_transf_test_op,
                                            dataset_pred_op,
                                            unprivileged_groups=unprivileged_groups,
                                            privileged_groups=privileged_groups)
print("Disparate Impact (Predictions):", classified_metric_op.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_op.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_op.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_op.statistical_parity_difference())

# ======================================
# 5. Post-processing: Calibrated Equalized Odds
# ======================================
# FIX: Use training predictions to fit CEO
y_pred_train = clf_baseline.predict(X_train)
dataset_pred_train = dataset_train.copy()
dataset_pred_train.labels = y_pred_train.reshape(-1,1)

cpp = CalibratedEqOddsPostprocessing(privileged_groups=privileged_groups,
                                     unprivileged_groups=unprivileged_groups,
                                     cost_constraint='fnr')
cpp = cpp.fit(dataset_train, dataset_pred_train)
dataset_transf_post = cpp.predict(dataset_test)

print("\n=== After Calibrated Equalized Odds ===")
print("Accuracy:", accuracy_score(dataset_test.labels, dataset_transf_post.labels))

classified_metric_post = ClassificationMetric(dataset_test,
                                              dataset_transf_post,
                                              unprivileged_groups=unprivileged_groups,
                                              privileged_groups=privileged_groups)
print("Disparate Impact (Predictions):", classified_metric_post.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_post.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_post.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_post.statistical_parity_difference())

# ======================================
# 6. Model Explainability: LIME & SHAP
# ======================================

import lime
import shap
from lime.lime_tabular import LimeTabularExplainer
import numpy as np

# Use a small sample of test data for explanations to save time
X_explain = X_test[:100]  # first 100 samples
y_explain = y_test[:100]

# -------------------------
# LIME Explanation for Baseline Model
# -------------------------
explainer_lime = LimeTabularExplainer(training_data=X_train,
                                      feature_names=dataset.feature_names,
                                      class_names=['<=50K', '>50K'],
                                      mode='classification')

i = 0  # explain first instance
exp = explainer_lime.explain_instance(X_explain[i], clf_baseline.predict_proba, num_features=10)
print("\n--- LIME Explanation for Baseline Model (first test sample) ---")
print(exp.as_list())

# ======================================
# 6. SHAP Explanation for Baseline Model
# ======================================
import shap

# Subsample training data for background (to reduce memory usage)
X_train_sample = shap.sample(X_train, 100)  # 100 samples only

# Use LinearExplainer for LogisticRegression
explainer = shap.LinearExplainer(clf_baseline.named_steps['logisticregression'], X_train_sample)
shap_values = explainer.shap_values(X_test[:10])  # explain first 10 test samples

# Print SHAP values for the first test sample
print("\n--- SHAP Explanation for Baseline Model (first test sample) ---")
for feature, value in zip(dataset.feature_names, shap_values[0]):
    print(f"{feature}: {value:.4f}")

# ======================================
# Combined LIME & SHAP Visualization with Protected Attributes Highlighted
# ======================================
import matplotlib.pyplot as plt
import numpy as np

protected_attrs = ['race', 'sex']

# ---- LIME ----
lime_list = exp.as_list()
lime_list_sorted = sorted(lime_list, key=lambda x: abs(x[1]), reverse=True)[:10]
lime_features = [f[0] for f in lime_list_sorted]
lime_values = [f[1] for f in lime_list_sorted]
lime_colors = ['orange' if any(attr in feat for attr in protected_attrs) else 'skyblue' 
               for feat in lime_features]

# ---- SHAP ----
top10_idx = np.argsort(np.abs(shap_values[0]))[::-1][:10]
shap_values_top10 = shap_values[0][top10_idx]
shap_features_top10 = np.array(dataset.feature_names)[top10_idx]
shap_colors = ['orange' if feat in protected_attrs else 'lightcoral' for feat in shap_features_top10]

fig, axes = plt.subplots(1, 2, figsize=(14,6))

# LIME Bar Chart
axes[0].barh(lime_features, lime_values, color=lime_colors)
axes[0].set_xlabel("Contribution to Prediction")
axes[0].set_title("Top 10 LIME Features")
axes[0].invert_yaxis()

# SHAP Bar Chart
axes[1].barh(shap_features_top10, shap_values_top10, color=shap_colors)
axes[1].set_xlabel("Contribution to Prediction")
axes[1].set_title("Top 10 SHAP Features")
axes[1].invert_yaxis()

plt.tight_layout()
plt.show()

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Prepare data for heatmap
summary_df = pd.DataFrame({
    'Feature': lime_features,
    'LIME Contribution': lime_values,
    'SHAP Contribution': shap_values_top10
})

# Mark protected attributes
protected_attrs = ['race', 'sex']
summary_df['Protected'] = summary_df['Feature'].apply(lambda x: 'Yes' if any(attr in x for attr in protected_attrs) else 'No')

# Melt dataframe for seaborn
summary_melted = summary_df.melt(id_vars=['Feature','Protected'], 
                                 value_vars=['LIME Contribution','SHAP Contribution'],
                                 var_name='Method', value_name='Contribution')

# Plot heatmap
plt.figure(figsize=(10,6))
heatmap_data = summary_melted.pivot("Feature","Method","Contribution")
sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="coolwarm", cbar_kws={'label':'Contribution'})

# Highlight protected attributes by bolding their labels
ax = plt.gca()
for tick_label in ax.get_yticklabels():
    if tick_label.get_text() in summary_df[summary_df['Protected']=='Yes']['Feature'].values:
        tick_label.set_weight('bold')
        tick_label.set_color('darkred')

plt.title("Top 10 Feature Contributions (LIME & SHAP)\nProtected Attributes in Bold Red")
plt.xlabel("")
plt.ylabel("Feature")
plt.show()


