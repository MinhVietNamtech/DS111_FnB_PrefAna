###
# Demo plan: restaurant preference prediction (Gradio)

## 1. Goal

Enter one or more restaurants, preprocess them with the saved pipeline, predict `preference_level` (low / moderate / high) with one of 4 models, then pick any row and see a waterfall plot of how each feature group affected the prediction.

```
Input (pasted row | file | form)
  -> raw DataFrame (22 crawled columns)
  -> set aside out-of-scope types
  -> FnBPreprocessor.transform(mode="demo")["reduced"]
  -> model.predict_proba
  -> results table -> select a row -> waterfall by feature group
```

## 2. Reused parts

Nothing is retrained and nothing outside `demo/` is edited.

| Part | Source |
|---|---|
| Preprocessor | `FnB/artifacts/preprocessor.joblib`, class `FnBPreprocessor` in `notebooks/n2_data_cleaning_and_imputation/preprocess_pipeline.py` |
| Models | `notebooks/data/modeling/{logistic_regression,random_forest,svm}/model.joblib`, `xgboost/model.json` |
| SHAP explainers | `notebooks/data/modeling/<model>/explainer.joblib` |
| Feature groups, waterfall | `feature_group_table`, `group_explanation`, `plot_waterfall` in `notebooks/n4_modeling/modeling_utils.py` |

Test macro-F1, shown next to the model selector:

| Model | Macro-F1 | Features used | Time per waterfall |
|---|---|---|---|
| Random Forest (default) | 0.567 | 121 | about 1 s |
| XGBoost | 0.559 | 121 | about 0.3 s |
| SVM | 0.522 | 121 | 10-13 s |
| Logistic Regression | 0.495 | 114 (no `City_*`, `Price_range`) | about 0.2 s |

## 3. Files

```
demo/
  PLAN.md
  app.py              Gradio layout and event handlers
  pipeline.py         parsing, validation, preprocessing, prediction, explanation (no Gradio code)
  test_pipeline.py    checks from section 8
  requirements.txt    gradio==6.20.0
  examples/sample.csv a few rows from test_raw.csv, label removed
```

## 4. Input

All three tabs produce the same raw DataFrame.

| Tab | Behaviour |
|---|---|
| Form | One field per raw input. Type is a multi-select of known types; city is a dropdown of the 6 training provinces. One opening-hours field for all 7 days, with an option to set each day. |
| Paste a row | One CSV line in the raw column order, quoted as in the file. A header line is optional. An "Example" button fills in a valid row. |
| Upload a file | `.csv` or `.xlsx` with a header and any number of rows. |

Raw columns, in order:

`RestaurantID, Restaurant Name, Latitude, Longitude, Address, Type, Cuisines, Monday ... Sunday, Style, Has_Online_delivery, Has_Table_booking, Has_Wifi, Price, Product_quality(10), Serving_quality(10), Interior_design(10)`

- The three rating columns are not model features. They are accepted in files and pasted rows, and left out of the form.
- If `preference_level` is present, it is removed before preprocessing and shown only as "Actual" in the results.

Validation:

| Case | Response |
|---|---|
| Missing name or address column, wrong number of values, unreadable file | Error, nothing runs |
| Address without "street, district, province" | Error in the form; warning per row in files |
| Province outside the 6 in training | Warning: the prediction is less reliable |
| Coordinates not numeric, or only one of the two given | Warning: the district centre is used |
| Hours not in `HH:MM - HH:MM` format | Error in the form; warning per row in files |
| Other empty fields | Allowed; the pipeline fills them in |

## 5. Preprocessing

1. Give every input row a `row_id`.
2. Set aside rows whose type is in `EXCLUDED_TYPES` (karaoke, bar/pub, hotel, ...). The pipeline drops these without reporting which rows went, so doing it first keeps the results aligned with the input. They stay in the results table as "Out of scope".
3. Call `transform(df, mode="demo")`. Use `reduced` for the models and `info` to show the values after imputation.
4. Check that the output has as many rows as were sent in; stop with an error otherwise.
5. Show which fields were empty and filled in, because imputed values also appear in the waterfall.

Always use `mode="demo"`: `test` and `eval` remove duplicate restaurants, and `test` also removes those already seen in training.

## 6. Prediction and explanation

- Load the preprocessor at startup, and each model and explainer on first use, then keep them in memory.
- Select columns with `explainer.feature_names`, since Logistic Regression uses fewer features.
- Results table: row, name, status, predicted level, probability of each level, and actual level if given. Downloadable as CSV.
- Changing the model predicts again without preprocessing again.
- Selecting a table row opens the analysis: probabilities, imputed values and the waterfall.
- The class to explain defaults to the predicted one and can be changed to low, moderate or high.
- The waterfall is computed only when requested and cached by row and model, so switching class is instant. SVM shows a progress indicator.
- `plot_waterfall` reloads the explainer on every call and returns only the figure. `pipeline.py` will therefore keep the explainer in memory and call `group_explanation` and `shap.plots.waterfall` directly.
- Displayed probabilities come from `predict_proba`. For Random Forest, the SHAP total differs from it by up to about 0.002 in the rows tested.

Note shown under the plot: bars show how the model used each feature group relative to its average prediction. They do not show cause and effect.

## 7. Layout

```
+--------------------------------------------------------------+
| Title                          Model [Random Forest v]  F1   |
+--------------------------------------------------------------+
| [ Form ] [ Paste a row ] [ Upload a file ]                   |
|   ...inputs...                                  [ Predict ]  |
+--------------------------------------------------------------+
| Warnings                                                     |
| Results table (select a row)                    [ Download ] |
+---------------------------+----------------------------------+
| Selected restaurant       | Explain class [predicted v]      |
| Probabilities             | Waterfall by feature group       |
| Values after imputation   |                                  |
+---------------------------+----------------------------------+
```

## 8. Checks

| Check | Pass condition |
|---|---|
| Models | All 4 reproduce `test_predictions.csv` from `test_reduced.csv` |
| Row alignment | A file mixing valid and out-of-scope rows keeps every result on the right row |
| Same result by any route | One restaurant gives identical features by form, paste and file |
| Waterfall | Group values plus the base value match `predict_proba` (tolerance 0.01) |
| Bad input | Each case in section 4 gives its message, not a crash |
| App | Each tab is run by hand with each model |

Already confirmed while planning: all 4 models reproduce their saved predictions; preprocessing `test_raw.csv` reproduces `test_reduced.csv`; after setting aside 52 out-of-scope rows, the other 3,234 keep their order; 60 sampled rows gave the same features alone as in the batch.

## 9. Setup

```
pip install -r demo/requirements.txt -c requirements.txt
python demo/app.py
```

Gradio is not installed yet. Use 6.20.0: the latest version (6.34.0) upgrades `huggingface_hub` to 2.x, while the installed `transformers` needs a version below 2.0. The app runs locally, with no public link.

## 10. Build order

1. `pipeline.py` and `test_pipeline.py`
2. `app.py`: upload tab, results table and waterfall
3. Form and paste tabs
4. Validation messages, example data and checks by hand

## 11. To decide

1. Interface language: Vietnamese (proposed, matching the data and plot titles) or English. Feature group names have both; the existing waterfall uses the English ones.
2. Maximum rows per file: 5,000 proposed. Preprocessing about 3,200 rows took 3.5 s.
