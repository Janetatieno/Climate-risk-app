# Climate-risk-app
# Climate Risk and Health Prediction

A small web app that estimates the chance that a death record is **climate sensitive**, meaning it is linked to conditions such as heat or heavy rain. It is built on a machine learning model trained on health records combined with climate data.

**Live app:** [https://climate-health-risk.streamlit.app/]

> This is a planning guide, not a verdict on any individual case.

## What it does

A user enters details about a record (age, zone, gender, location, date, and recent climate figures such as temperature, rainfall and vegetation index). The app prepares those details the same way as the training data and shows the model's estimated chance that the record is climate sensitive.

## How the model was built

- **Task:** binary classification (climate sensitive: yes or no)
- **Model:** CatBoost classifier, chosen after comparing it with LightGBM and a 50/50 blend of the two
- **Validation:** 5-fold stratified cross-validation
- **Results (cross-validation):** F1 0.8117, ROC-AUC 0.8159, combined score 0.8134 (60% F1 and 40% ROC-AUC)
- **Features:** date features (month, season, day of year), age groups, location parts, temperature and rainfall comparisons, vegetation change, and a few interactions between age and climate

## Files in this repository

| File | Purpose |
|---|---|
| `app.py` | The Streamlit web app |
| `features.py` | The feature engineering function used to prepare each record |
| `climate_model_v2.cbm` | The trained CatBoost model |
| `prep_info.json` | Column order, category columns, fill values and location list the model expects |
| `requirements.txt` | Python libraries needed to run the app |

## Run it on your own computer

1. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

2. Start the app:

   ```
   python -m streamlit run app.py
   ```

## Data

The training data comes from health records and is **not included** in this repository, to protect privacy.

## Limitations

- The model only knows the places, people and conditions it was trained on, so predictions for very different settings should not be trusted.
- The app needs climate figures as inputs, because the model was trained with them.
- Results are estimates and should support planning, not replace professional judgement.

## Author

Janet Atieno 
