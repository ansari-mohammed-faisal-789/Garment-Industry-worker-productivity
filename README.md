# Garment-Industry-worker-productivity
app link deployed on streamlit
https://garment-industry-worker-prductivity.streamlit.app/

Machine learning project that predicts garment worker productivity and classifies teams as Low, Medium or High performing, with a Streamlit dashboard.
************************************************************************************************************************************************************************# Garment Worker Productivity Prediction

An end-to-end machine learning project that predicts garment worker productivity and classifies teams as Low, Medium or High performing. The results are shown in an interactive Streamlit dashboard.

## Problem

Factory managers need to spot low-performing teams early. This project uses historical production records to:

- Predict the current productivity of a team (regression)
- Predict productivity for the next record (regression)
- Classify current and next-record productivity into Low, Medium or High (classification)

## Dataset

- Source: UCI Machine Learning Repository, Garment Worker Productivity dataset
- Size: 1,197 records covering about 3 months across 2 departments (sewing and finishing)
- File: `data/garments_worker_productivity.csv`

## Approach

- **Cleaning:** Fixed the `sweing` typo in department names. WIP was missing only for the finishing department, so it was filled with 0 and a `wip_missing` flag was added.
- **Time-based split:** 80% of records by date for training, 20% for testing. A random split was avoided to prevent future information from leaking into training.
- **No data leakage:** All history-based features use only past records (`shift(1)` and rolling means).
- **Features:** Workload per worker, overtime per worker, previous productivity, rolling 3-record mean, and team historical mean.
- **Models:** Ridge, Random Forest and Histogram Gradient Boosting, with `RandomizedSearchCV` using `TimeSeriesSplit`.
- **Baselines:** Previous-record and "tomorrow equals today" baselines to check whether the models learn anything useful.
- **Interpretability:** Permutation importance on the test set (shows association, not causation).

## Results

| Task | Best model | Result | Baseline |
|---|---|---|---|
| Current productivity | Random Forest | MAE 0.088, R² 0.34 | MAE 0.097, R² ≈ 0 |
| Next-record productivity | Random Forest | MAE 0.100, R² 0.17 | "Tomorrow = today" MAE 0.0935 |
| Current class | Best classifier | Accuracy 0.72, macro-F1 0.70 | n/a |
| Future class | Best classifier | Accuracy 0.62, macro-F1 0.61 | "Tomorrow = today" accuracy 0.67 |

**Note:** For next-record prediction, the model improves RMSE and R² but does not beat the naive baseline on MAE. With a small dataset (about 3 months), the signal is weak. Human factors such as motivation and absenteeism are not in the data.

## Class thresholds

Low, Medium and High labels are defined using `LOW_T` and `HIGH_T`:

- `LOW_T = 0.6`
- `HIGH_T = 0.8`

Low: below 0.6 · Medium: 0.6 to 0.8 · High: 0.8 and above. The cut-offs were set manually.

## Project structure

```
Garment-Industry-worker-productivity/
├── app.py                          # Streamlit dashboard
├── data/
│   └── garments_worker_productivity.csv
├── models/
│   └── garment_models.joblib       # Trained models
├── notebook/
│   └── garment_productivity_complete2.ipynb
├── outputs/                        # Predictions and results used by the dashboard
├── requirements.txt
└── README.md
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/ansari-mohammed-faisal-789/Garment-Industry-worker-productivity.git
   cd Garment-Industry-worker-productivity
   ```
2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```
3. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the dashboard:
   ```bash
   streamlit run app.py
   ```

To retrain the models, open `notebook/garment_productivity_complete2.ipynb` and run all cells.

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, Plotly, Matplotlib, Seaborn, joblib

## Limitations

- Small dataset (1,197 rows, about 3 months).
- Productivity depends on human factors that are not in the dataset.
- Permutation importance shows association, not causation.
- Class thresholds were chosen manually, so class labels depend on that choice.

## Possible improvements

- Use more data over a longer period.
- Add absenteeism and style-complexity features.
- Build per-team models.
- Add SHAP explanations and drift monitoring.

## Author

Ansari Mohammed Faisal· [GitHub](https://github.com/ansari-mohammed-faisal-789)
## License

[MIT / other]
