# audit_python.py
# Try and Error AI Bias Audit Pipeline using AIF360
# See main.py for the full & complete pipeline code

# Load the Adult Income dataset using AIF360
from aif360.datasets import AdultDataset

# Load dataset
dataset = AdultDataset()

# Check dataset shape
print("Dataset shape:", dataset.features.shape)
print("Labels distribution:", dataset.labels.shape)

# Look at the privileged and unprivileged groups
print("Protected attribute names:", dataset.protected_attribute_names)
print("Privileged classes:", dataset.privileged_protected_attributes)
print("Unprivileged classes:", dataset.unprivileged_protected_attributes)

from aif360.metrics import BinaryLabelDatasetMetric

# Define privileged (male, white) and unprivileged groups (female, non-white)
privileged_groups = [{'sex': 1}]
unprivileged_groups = [{'sex': 0}]

# Compute dataset fairness metrics
metric = BinaryLabelDatasetMetric(dataset, 
                                  unprivileged_groups=unprivileged_groups,
                                  privileged_groups=privileged_groups)

print("Disparate Impact:", metric.disparate_impact())
print("Mean Difference:", metric.mean_difference())
print("Statistical Parity Difference:", metric.statistical_parity_difference())
print("Base Rates (privileged/unprivileged):", metric.base_rate(privileged=True), metric.base_rate(privileged=False))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from aif360.metrics import ClassificationMetric
from aif360.datasets import AdultDataset

# Split into train/test
dataset_train, dataset_test = dataset.split([0.7], shuffle=True)

# Extract X, y for sklearn
X_train = dataset_train.features
y_train = dataset_train.labels.ravel()
X_test = dataset_test.features
y_test = dataset_test.labels.ravel()

# Train Logistic Regression model
clf = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Wrap predictions into AIF360 dataset
dataset_pred = dataset_test.copy()
dataset_pred.labels = y_pred.reshape(-1,1)

# Evaluate accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Fairness metrics for predictions
classified_metric = ClassificationMetric(dataset_test,
                                         dataset_pred,
                                         unprivileged_groups=unprivileged_groups,
                                         privileged_groups=privileged_groups)

print("Disparate Impact (Predictions):", classified_metric.disparate_impact())
print("Equal Opportunity Difference:", classified_metric.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric.statistical_parity_difference())

from aif360.datasets import AdultDataset
from sklearn.model_selection import train_test_split

# Load dataset
dataset = AdultDataset()

# Split dataset into train and test
dataset_orig_train, dataset_orig_test = dataset.split([0.7], shuffle=True)


from aif360.algorithms.preprocessing import Reweighing

# Define privileged and unprivileged groups
privileged_groups = [{'sex': 1}]
unprivileged_groups = [{'sex': 0}]

# Initialize reweighing
RW = Reweighing(unprivileged_groups=unprivileged_groups,
                privileged_groups=privileged_groups)

# Fit on training set
RW.fit(dataset_orig_train)

# Transform dataset
dataset_transf_train = RW.transform(dataset_orig_train)

# Train Logistic Regression on reweighed dataset
X_train_rw = dataset_transf_train.features
y_train_rw = dataset_transf_train.labels.ravel()
weights = dataset_transf_train.instance_weights

X_test_rw = dataset_orig_test.features
y_test_rw = dataset_orig_test.labels.ravel()

clf_rw = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf_rw.fit(X_train_rw, y_train_rw, logisticregression__sample_weight=weights)

# Predictions
y_pred_rw = clf_rw.predict(X_test_rw)

# Wrap into AIF360 dataset
dataset_pred_rw = dataset_orig_test.copy()
dataset_pred_rw.labels = y_pred_rw.reshape(-1,1)

# Evaluate metrics after reweighing
print("\n=== After Reweighing ===")
print("Accuracy:", accuracy_score(y_test_rw, y_pred_rw))

classified_metric_rw = ClassificationMetric(dataset_orig_test,
                                            dataset_pred_rw,
                                            unprivileged_groups=unprivileged_groups,
                                            privileged_groups=privileged_groups)

print("Disparate Impact (Predictions):", classified_metric_rw.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_rw.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_rw.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_rw.statistical_parity_difference())


from aif360.algorithms.preprocessing import OptimPreproc
from aif360.algorithms.preprocessing.optim_preproc_helpers.data_preproc_functions import load_preproc_data_adult
from aif360.algorithms.preprocessing.optim_preproc_helpers.distortion_functions import get_distortion_adult
from aif360.algorithms.preprocessing.optim_preproc_helpers.opt_tools import OptTools

# Load dataset (optimized-preproc-friendly version)
dataset = load_preproc_data_adult()
dataset_orig_train, dataset_orig_test = dataset.split([0.7], shuffle=True)

# Setup Optimized Preprocessing
optim_options = {
    "distortion_fun": get_distortion_adult,
    "epsilon": 0.05,
    "clist": [0.99, 1.99, 2.99],
    "dlist": [.1, .05, 0]
}

OP = OptimPreproc(OptTools, optim_options,
                  unprivileged_groups=unprivileged_groups,
                  privileged_groups=privileged_groups)

OP = OP.fit(dataset_orig_train)

# Transform dataset
dataset_transf_train_op = OP.transform(dataset_orig_train, transform_Y=True)
dataset_transf_test_op = OP.transform(dataset_orig_test, transform_Y=True)

print("\n=== After Optimized Preprocessing ===")

# Train model on transformed training set
clf_op = make_pipeline(StandardScaler(), LogisticRegression(solver='liblinear'))
clf_op.fit(dataset_transf_train_op.features, dataset_transf_train_op.labels.ravel())

# Predictions
y_pred_op = clf_op.predict(dataset_transf_test_op.features)

# Wrap into AIF360 dataset
dataset_pred_op = dataset_transf_test_op.copy()
dataset_pred_op.labels = y_pred_op.reshape(-1,1)

# Evaluate
print("Accuracy:", accuracy_score(dataset_transf_test_op.labels, y_pred_op))

classified_metric_op = ClassificationMetric(dataset_transf_test_op,
                                            dataset_pred_op,
                                            unprivileged_groups=unprivileged_groups,
                                            privileged_groups=privileged_groups)

print("Disparate Impact (Predictions):", classified_metric_op.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_op.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_op.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_op.statistical_parity_difference())

from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing

# Use the original trained Logistic Regression on baseline
# dataset_orig_test and dataset_pred (predictions from baseline model)

cpp = CalibratedEqOddsPostprocessing(privileged_groups=privileged_groups,
                                     unprivileged_groups=unprivileged_groups,
                                     cost_constraint='fnr')

# Fit on train set
cpp = cpp.fit(dataset_orig_train, dataset_pred)  # trained on training + predictions

# Adjust test predictions
dataset_transf_post = cpp.predict(dataset_orig_test)

# Evaluate
print("\n=== After Calibrated Equalized Odds Postprocessing ===")
print("Accuracy:", accuracy_score(dataset_orig_test.labels, dataset_transf_post.labels))

classified_metric_post = ClassificationMetric(dataset_orig_test,
                                              dataset_transf_post,
                                              unprivileged_groups=unprivileged_groups,
                                              privileged_groups=privileged_groups)

print("Disparate Impact (Predictions):", classified_metric_post.disparate_impact())
print("Equal Opportunity Difference:", classified_metric_post.equal_opportunity_difference())
print("Average Odds Difference:", classified_metric_post.average_odds_difference())
print("Statistical Parity Difference (Predictions):", classified_metric_post.statistical_parity_difference())
