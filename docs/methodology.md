# HeartShield methodology

## Dataset and target

The uploaded CSV is inspected before training. The user selects the target column and the positive label set. For multiclass datasets, the selected labels form the positive class and all remaining observed labels form the negative class; this is explicit in the training configuration. Features are not guessed or silently removed.

## Leakage-aware preprocessing

Each classifier is a scikit-learn pipeline containing a `ColumnTransformer`. Numeric features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding with unknown categories ignored at inference. Pipelines are fitted within training partitions and stacking folds.

## Stacking

The held-out test split is created first with stratification and a fixed random seed. A `StratifiedKFold` splitter is used inside `StackingClassifier`; the base learners produce out-of-fold probabilities for the Logistic Regression meta-learner. The fitted stack then produces held-out test probabilities. The test partition is not used for fitting preprocessing, models, or calibration.

Optional randomized hyperparameter search is run only on the training partition. Preprocessing remains inside each candidate pipeline so each search fold fits its own imputers, encoders, and scaler.

## Evaluation and calibration

Binary classification metrics are computed from the held-out test predictions. The threshold is currently 0.5 and is a research-interface default, not a clinical threshold. Base classifier and stacked ensemble cross-validation report mean and standard deviation for ROC-AUC and recall. If hyperparameter search is enabled, the stack CV summary is withheld because the selected base configurations were chosen on the full training partition; the separate search CV scores are retained. Calibration uses sigmoid calibration with stratified training folds when supported by sample counts; held-out test predictions are used to compute its Brier score and calibration curve.

## Explainability

Global permutation importance measures the change in held-out ROC-AUC after feature permutation. Local SHAP uses `KernelExplainer` on the fitted stack with actual rows from the model's training partition as background. SHAP can be slow or unsupported for certain mixed categorical inputs; in those cases, the API returns an unavailable status. These explanations describe model behavior and do not imply causality.
