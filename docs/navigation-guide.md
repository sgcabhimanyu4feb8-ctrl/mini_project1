# HeartShield: Step-by-Step Navigation Guide

This guide explains what each HeartShield sidebar page does and how to use it. Follow the pages in this order for a complete run: **Overview → Dataset Studio → Model Laboratory → Make Prediction → Batch Prediction → Explainable AI → Ensemble Architecture → Experiment History → About Project**. You can use either prediction page, or both.

HeartShield is an academic research demonstration. Its outputs are model results, not medical diagnoses or advice.

## Before you start

1. Open the HeartShield website in your browser.
2. Look at the lower-left corner of the sidebar. **API connected** means the website can reach the Python service. Dataset upload, training, and predictions need that service running.
3. If the API is disconnected, select the small settings button beside the status. Enter the address where your FastAPI backend is running, save it, and check the status again. In the current local setup this has been `http://127.0.0.1:8002`; use the address for your own running backend if it differs.
4. The uploaded dataset is held in the backend's memory. If you restart the backend, return to Dataset Studio and upload or load the dataset again before starting another training run. Check the model status before predicting; a previously trained model may be restored from saved artifacts.

## 1. Overview

**Purpose:** See the current state of the workspace and move to the next task.

1. Select **Overview** in the sidebar.
2. Check **API connected** before using data or model features.
3. Read **Your workspace**:
   - **Active dataset** shows whether data is loaded and summarizes its size and missing cells.
   - **Model status** indicates whether a model has been trained.
   - **Latest evaluation** appears after training and uses the recorded test results.
4. After training, use the model comparison chart to view one of the available metrics. These are real results from the held-out test set, not example values.
5. Check **Recent model outputs** for predictions made during the current API session, when available.
6. To begin with a dataset, select **Bring in a dataset**. To read the research limitations, select **Read the context**.

If you see “No data has been loaded yet” or “No results yet,” that is an empty state. It means you should load a dataset or finish a training run before expecting those figures.

## 2. Dataset Studio

**Purpose:** Load a training dataset, inspect its quality, and explicitly tell the model which column is the outcome it should learn.

1. Select **Dataset Studio**.
2. Load your CSV in either way:
   - Select **Choose CSV** and pick the file, or drag the CSV onto the upload area.
   - For a guided first run, select **EXPLORE UCI HEART DISEASE (CLEVELAND) SAMPLE**. This loads the included public reference sample; it is not your Kaggle download.
3. Wait for **Dataset inspection** to appear. Check the row and column counts, numeric and categorical column counts, missing-cell total, and duplicate-row count.
4. Review the quality information:
   - **Column quality** reports each column's detected type, missing values, and IQR outlier count.
   - **Class distribution** shows how many records have each label after a target is identified.
   - **Correlation** and the first-rows table help you check that the CSV was read as expected.
   - Outliers are reported for review; the app does not automatically remove those rows.
5. Under **Target column**, choose the column containing the outcome label (for example, `target`). Do not choose a patient input such as `age` or `chol` as the target.
6. Under **Which label(s) count as positive?**, select every value that means the positive class for your dataset. All unselected target values will be treated as negative. Check the counts beside the values before deciding.
7. Select **Save target mapping**. The app records this mapping and uses it for the experiment. Do not rely on an automatic guess if the labels are ambiguous.
8. When the target mapping is shown as configured, continue to **Model Laboratory**.

**UCI sample notes:** The sample's `target` uses `0` for the negative label and `1` through `4` for positive labels. Its `sex` field is numerically encoded (`0` female, `1` male), so it may appear as a number rather than a word. For any other dataset, use that dataset's own documentation and value coding; do not assume its codes have the same meaning.

**Kaggle note:** HeartShield accepts the CSV you download and upload; it does not automatically connect to your Kaggle account. A training CSV needs a target/outcome column. If the target column or positive labels are unclear, check the dataset's description before configuring it.

## 3. Make Prediction

**Purpose:** Submit one record to the currently trained model.

1. First load and configure a dataset in Dataset Studio, then complete a training run in Model Laboratory. The prediction form is built from the fitted model's feature schema.
2. Select **Make Prediction**. If the form does not appear, the service may not have a trained model loaded. Check the API status and train a model first.
3. Fill in every required field. The field names come from the dataset used for training; different datasets can produce different forms.
4. For common UCI column codes, the form shows the meaning in brackets—for example, `cp (Chest pain type)` and `trestbps (Resting blood pressure)`. These descriptions do not change the field names sent to the model.
5. Enter values in the same units and codes used by the training data. For example, if `sex` was encoded as `0` and `1`, enter the appropriate code rather than typing “female” or “male.”
6. Select the form's prediction button and wait for the API response.
7. Read the result as a model output: predicted binary class and probability information are estimates produced by this fitted model. Any per-model outputs or explanation shown are also about this model and its inputs.
8. If the form reports an error, check that all required fields have values, the input format matches the field, the API is connected, and a model has been trained since the backend was last restarted.

Do not interpret a probability such as 80% as an 80% guarantee about a person's health. It is not clinical certainty.

## 4. Batch Prediction

**Purpose:** Apply the currently trained model to many records from an inference CSV.

1. Train a model first. Batch Prediction uses the model currently fitted in the backend.
2. Prepare a separate CSV with one record per row and the **same feature column names** used by the fitted model. Include all required model input columns.
3. Do **not** include a target column for inference. The model is generating that output. Use the same units, category labels, and numeric encodings that were used during training.
4. To avoid schema errors, remove unrelated columns such as notes or record IDs and make sure headers have not been renamed. Check that numeric fields contain numbers and that the file is saved as CSV.
5. Select **Batch Prediction** in the sidebar.
6. Select **Choose CSV** or drag the inference file into the upload area.
7. Wait for **Checking columns and generating predictions** to finish. If validation fails, read the error and correct the missing or mismatched columns before uploading again.
8. Review the summary: total rows processed, number predicted positive, and mean ensemble probability. These describe this uploaded batch and the current model.
9. Inspect the results table. The page displays the first 30 rows as a preview; the remaining rows are included in the downloadable results.
10. Select **Download results** to save a CSV containing the output rows and prediction results.

For an honest evaluation, do not use the same records for batch inference and then describe their predictions as an independent test result. Use Model Laboratory's held-out test metrics for model evaluation.

## 5. Model Laboratory

**Purpose:** Train the classifiers and stacking ensemble, then compare their measured performance.

1. Make sure Dataset Studio shows the intended dataset and a saved target mapping.
2. Select **Model Laboratory**.
3. Choose a **Test split** of 20%, 25%, or 30%. This portion is held out for evaluation; the training process should not tune against it.
4. Optionally select **Tune hyperparameters**. Tuning may make training take longer.
5. Select **Train models** once. The page shows progress while the backend trains. Keep the app open and wait for completion.
6. Read the result panel's train/test record counts and fold count to understand what data was used. The test metrics are calculated from held-out predictions.
7. Compare models using the chart and table. The page includes accuracy, precision, sensitivity/recall, specificity, F1, ROC-AUC, PR-AUC, and Brier score.
8. Use **Compare metric** to change the chart's measure. Most listed metrics are better when larger; **Brier score is better when smaller**. Consider sensitivity, specificity, precision, and calibration together rather than choosing by accuracy alone.
9. Use **Confusion matrix for** to inspect a model's true/false positive and negative counts. Expand **Cross-validation results** to see the reported fold results.
10. Review the ROC, precision-recall, and calibration curves below the table. These also use held-out test predictions.

If training fails, read the error in the page. Common causes include an incorrect target mapping, too few examples in one class for stratified folds, unsuitable feature values, or an API that stopped running.

## 6. Ensemble Architecture

**Purpose:** Understand how the final stacked model combines base classifiers.

1. Select **Ensemble Architecture**.
2. Read the diagram from top to bottom: dataset → preprocessing → stratified folds → base learners → out-of-fold predictions → meta-learner → calibration/final output.
3. The base learners are different classifier families. During stacking, each training row gets predictions from fold models that did not train on that row.
4. Those out-of-fold predictions become inputs to a logistic-regression meta-learner. At prediction time, the fitted base learners' outputs are passed to that meta-learner.
5. Use Model Laboratory to see how each classifier and the ensemble performed on the held-out set. The architecture page explains the method; it is not a second training control.

## 7. Explainable AI

**Purpose:** Inspect which features the fitted model relied on overall and understand the limits of that explanation.

1. Complete a successful training run first.
2. Select **Explainable AI**. The page requests global feature importance from the backend.
3. Read the method label and note. The current global chart uses permutation importance: it measures how the held-out ROC-AUC changes when a feature is shuffled.
4. A larger positive importance means shuffling that feature reduced the measured score more in this evaluation. A value near zero means little measured change; a negative value can occur. None of these values proves that a feature causes disease.
5. Individual explanations, where available, are returned alongside a prediction on the **Make Prediction** page. SHAP support can depend on the fitted model and dataset schema, so an individual explanation may not always be available.

If the page says no explanation is available, confirm that a model was trained and that the backend still has it loaded.

## 8. Experiment History

**Purpose:** Review completed training runs and their recorded settings.

1. Select **Experiment History**.
2. Each card corresponds to a real training experiment. Check its status and timestamp, dataset ID, train/test counts, and number of folds.
3. Expand **Configuration and metrics** to inspect the metrics, positive-label mapping, and input feature names recorded for that run.
4. Compare those details when you change datasets, target mappings, split sizes, or tuning settings. Use Model Laboratory for the full current comparison charts.
5. If the page is empty, no completed runs are currently recorded by this backend instance. Return to Model Laboratory and finish a training run.

## 9. About Project

**Purpose:** Review the academic question, software design context, and limitations.

1. Select **About Project**.
2. Read the research question: whether combining classifiers can improve performance, stability, or probability quality compared with individual models.
3. Read **What this is not** and the notice below it. HeartShield is not clinically validated and does not determine a person's health status.
4. The implementation note explains that the frontend is Next.js and the training/inference service is FastAPI. It also notes that the uploaded dataset is kept in backend memory and must be uploaded again after a backend restart.

## Recommended full workflow

1. Check the API connection in the sidebar.
2. Open Dataset Studio, upload your Kaggle CSV (or the UCI reference sample), inspect it, select the target and positive labels, then save the mapping.
3. Open Model Laboratory, choose a test split, optionally enable tuning, and train the models.
4. Review the actual test results and curves in Model Laboratory; Overview provides a compact status view.
5. Use Make Prediction for one record, Batch Prediction for a separate inference CSV, or both.
6. Review Explainable AI and Ensemble Architecture to understand model behavior and the stacking method.
7. Use Experiment History to revisit the settings and metrics from completed runs.
8. Read About Project for the research scope and limitations before presenting results.

## Quick troubleshooting

- **API disconnected / “Failed to fetch”:** Start or restart the FastAPI backend, verify its address in the sidebar settings, save it, and wait for the status to show connected.
- **No prediction form or no trained model:** Check whether a previously trained model was restored. If not, upload/configure data and train again. A backend restart clears the in-memory dataset, so upload it again before a new training run.
- **CSV rejected:** Check that it is a valid CSV, the target is configured for training, and the inference file has every required feature header for batch prediction.
- **Prediction seems stuck or errors:** Wait for the request to finish; then check the error, API status, and whether a model is loaded. In Make Prediction, fill every required field.
- **Sex appears as a number:** This follows the training dataset's encoding. For the UCI sample, the codes are 0 and 1; other datasets may use different definitions.
- **Metrics look different after retraining:** A new training run, split, dataset, or label mapping changes the experiment. Compare the configuration and dataset ID in Experiment History.
