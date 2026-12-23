"""
Garment Employee Productivity Prediction & Classification - Streamlit dashboard

Run:
    cd "C:/Users/Asus/Downloads/garment-productivity-project"
    streamlit run app.py

Needs (created by the notebook):
    models/garment_models.joblib
    outputs/model_data.csv, outputs/*_test_predictions.csv, outputs/*_results.csv
    outputs/charts/*.html   (optional, for the chart gallery)
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(os.environ.get("GARMENT_BASE", "C:/Users/Asus/Downloads/garment-productivity-project"))
if not BASE_DIR.exists():
    BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "garment_models.joblib"
OUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUT_DIR / "charts"

DAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday"]
CLASS_COLORS = {"Low": "#d9534f", "Medium": "#f0ad4e", "High": "#5cb85c"}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(name, parse_dates=None):
    return pd.read_csv(OUT_DIR / name, parse_dates=parse_dates)


# ----------------------------------------------------------------------------
# Prediction helpers (pure functions)
# ----------------------------------------------------------------------------
def classify(value, low_t, high_t):
    if value < low_t:
        return "Low"
    if value < high_t:
        return "Medium"
    return "High"


def build_row(v):
    """v: dict of raw inputs -> one-row DataFrame with every engineered column."""
    row = dict(v)
    row["wip_missing"] = int(row["department"] == "finishing")
    if row["wip_missing"]:
        row["wip"] = 0.0
    workers = max(float(row["no_of_workers"]), 1.0)
    row["workload_per_worker"] = row["smv"] / workers
    row["overtime_per_worker"] = row["over_time"] / workers
    row["has_incentive"] = int(row["incentive"] > 0)
    return pd.DataFrame([row])


def predict_all(bundle, v, actual_known=True):
    cfg = bundle["config"]
    cols_cur = cfg["CURRENT_NUM"] + cfg["CAT_COLS"]
    cols_fut = cfg["FUTURE_NUM"] + cfg["CAT_COLS"]

    X = build_row(v)
    cur = float(np.clip(bundle["current_regressor"].predict(X[cols_cur])[0], 0, 1.2))
    cur_cls = bundle["current_classifier"].predict(X[cols_cur])[0]
    cur_proba = dict(zip(bundle["current_classifier"].classes_,
                         bundle["current_classifier"].predict_proba(X[cols_cur])[0]))

    # Future model needs today's actual productivity. If unknown, use our current prediction.
    Xf = X.copy()
    if not actual_known:
        Xf["actual_productivity"] = cur
    fut = float(np.clip(bundle["future_regressor"].predict(Xf[cols_fut])[0], 0, 1.2))
    fut_cls = bundle["future_classifier"].predict(Xf[cols_fut])[0]
    fut_proba = dict(zip(bundle["future_classifier"].classes_,
                         bundle["future_classifier"].predict_proba(Xf[cols_fut])[0]))
    return {"cur": cur, "cur_cls": cur_cls, "cur_proba": cur_proba,
            "fut": fut, "fut_cls": fut_cls, "fut_proba": fut_proba}


def proba_chart(proba, title):
    order = ["Low", "Medium", "High"]
    d = pd.DataFrame({"class": order, "probability": [proba.get(c, 0.0) for c in order]})
    fig = px.bar(d, x="class", y="probability", color="class", color_discrete_map=CLASS_COLORS,
                 range_y=[0, 1], title=title)
    fig.update_layout(showlegend=False, height=300, margin=dict(t=50, b=10))
    return fig


def confusion_fig(y_true, y_pred, title, order):
    cm = pd.crosstab(pd.Categorical(y_true, order), pd.Categorical(y_pred, order), dropna=False)
    fig = px.imshow(cm.values, x=order, y=order, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"), title=title)
    fig.update_layout(height=380)
    return fig


def col_help(df):
    texts = {
        "model": "The method being tested. Each row is one way of estimating productivity.",
        "mae": "Mean Absolute Error: on average, how far the estimate was from the real productivity. For example 0.09 means about 9 percentage points off. Lower is better.",
        "rmse": "Root Mean Squared Error: similar to MAE, but big misses count more. Lower is better.",
        "mse": "Mean Squared Error: the average of the squared misses, so big misses count a lot. Lower is better.",
        "r2": "R-squared: how much of the ups and downs in productivity the method explains. 1 means perfect, 0 means no better than always guessing the average, and below 0 means worse than that.",
        "r\u00b2": "R-squared: how much of the ups and downs in productivity the method explains. 1 means perfect, 0 means no better than always guessing the average, and below 0 means worse than that.",
    }
    return {c: st.column_config.Column(help=texts[str(c).lower().strip()])
            for c in df.columns if str(c).lower().strip() in texts}


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
def tab_overview(data, cfg):
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Teams", data["team"].nunique())
    c3.metric("Avg productivity", f"{data['actual_productivity'].mean():.1%}")
    c4.metric("Date range", f"{data['date'].min():%d %b} - {data['date'].max():%d %b %Y}")

    dept = st.multiselect("Department", sorted(data["department"].unique()),
                          default=sorted(data["department"].unique()))
    d = data[data["department"].isin(dept)]

    left, right = st.columns(2)
    trend = d.groupby(["date", "department"], as_index=False)["actual_productivity"].mean()
    left.plotly_chart(px.line(trend, x="date", y="actual_productivity", color="department",
                              title="Average productivity over time"), width="stretch")
    left.caption("**What this is:** worker productivity day by day. Productivity shows how much work was "
                 "completed compared with the plan: 100% means the plan was fully met, above 100% means more "
                 "than planned. **How to read it:** each line is one department. A line going up means "
                 "workers are doing better, a line going down means output is dropping. "
                 "Hover over a point to see the exact value.")
    counts = d["productivity_class"].value_counts().reindex(cfg["CLASS_ORDER"]).reset_index()
    counts.columns = ["class", "count"]
    right.plotly_chart(px.pie(counts, names="class", values="count", hole=0.45, color="class",
                              color_discrete_map=CLASS_COLORS, title="Worker productivity class distribution"),
                       width="stretch")
    right.caption("**What this is:** a chart of worker productivity grouped into three levels: Low (red), "
                  "Medium (orange) and High (green). **How to read it:** every recorded working day of a team "
                  "is placed in one of these levels. A bigger slice means more days fell in that level. "
                  "A large green slice is good; a large red slice means many days had low productivity.")

    team = st.selectbox("Team trend", sorted(d["team"].unique()))
    t = d[d["team"] == team].sort_values("date")
    st.plotly_chart(px.line(t, x="date", y="actual_productivity", color="department", markers=True,
                            title=f"Team {team}: productivity vs target"), width="stretch")
    st.caption("**What this is:** the day-by-day productivity of the one team you selected above. "
               "**How to read it:** each dot is one working day and the line joins the days in order. "
               "The higher the dot, the better that day went (100% = the plan was fully met). "
               "Use it to spot good days, bad days and whether the team is improving over time.")

    st.plotly_chart(px.scatter(d, x="incentive", y="actual_productivity", color="department",
                               size="no_of_workers", hover_data=["team", "date"],
                               title="Incentive vs productivity (size = workers)"),
                    width="stretch")
    st.caption("**What this is:** a comparison of the incentive (bonus) given to a team and the productivity "
               "it achieved. **How to read it:** each dot is one team on one day. Dots further to the right "
               "got a bigger incentive; dots higher up had better productivity. A bigger dot means more "
               "workers in that team. If the dots tend to rise towards the right, higher incentives "
               "usually go together with higher productivity.")


def tab_predict(bundle, data):
    cfg = bundle["config"]
    st.subheader("Predict current and future productivity")
    st.caption("Choose an existing record, edit the values (what-if), then press Predict. "
               "The future prediction is for the 'next working record', not for the next calendar day.")

    c1, c2, c3 = st.columns(3)
    team = c1.selectbox("Team *", sorted(data["team"].unique()), key="p_team",
                        help="The production team (line) being analysed. Needed because each team has its own working pattern and past performance.")
    depts = sorted(data[data["team"] == team]["department"].unique())
    dept = c2.selectbox("Department *", depts, key="p_dept",
                        help="The section of the factory the team works in (for example sewing or finishing). Needed because the sections work very differently.")
    sub = data[(data["team"] == team) & (data["department"] == dept)].sort_values("date")
    dates = sub["date"].dt.date.tolist()
    sel_date = c3.selectbox("Record date", dates, index=len(dates) - 1, key="p_date",
                            help="The working day whose values are loaded below. Needed to start from a real day's data, which you can then edit.")
    rec = sub[sub["date"].dt.date == sel_date].iloc[0]

    st.markdown("**Production inputs** (edit the values to try a what-if)")
    a, b, c = st.columns(3)
    target = a.number_input("Targeted productivity (0 to 1, where 1 = 100%) *", 0.0, 1.0, float(rec["targeted_productivity"]), 0.01,
                            help="The goal set for the team for the day. Needed because the prediction is compared against this goal.")
    smv = a.number_input("SMV (minutes per garment) *", 0.0, 100.0, float(rec["smv"]), 0.1,
                         help="Standard Minute Value: the standard time needed to make one garment. A higher value means a harder, slower style. Needed because it tells the system how complex the work is.")
    workers = a.number_input("No. of workers (people) *", 1.0, 100.0, float(rec["no_of_workers"]), 0.5,
                             help="Number of workers in the team that day. Needed because team size strongly affects how much can be produced.")
    over_time = b.number_input("Over time (minutes) *", 0, 30000, int(rec["over_time"]), 60,
                           help="Total extra working minutes for the team beyond normal hours. Needed because overtime can raise output but can also cause tiredness.")
    incentive = b.number_input("Incentive (BDT) *", 0, 4000, int(rec["incentive"]), 5,
                           help="Bonus money offered to the team for reaching the target. Needed because incentives can motivate workers and change productivity.")
    wip = b.number_input("WIP (pieces)" + ("" if dept == "finishing" else " *"), 0.0, 25000.0, float(rec["wip"]), 10.0,
                         disabled=(dept == "finishing"),
                         help="Work in progress: the number of unfinished garment pieces waiting in the line. Needed because a very large pile or an empty line affects the flow of work. The finishing department has no WIP, so it stays at 0.")
    idle_time = c.number_input("Idle time (minutes) *", 0.0, 400.0, float(rec["idle_time"]), 1.0,
                           help="Minutes when production was stopped, for example by a machine breakdown or waiting for material. Needed because stoppages directly reduce output.")
    idle_men = c.number_input("Idle men (workers) *", 0, 60, int(rec["idle_men"]), 1,
                          help="Number of workers who had no work during the stoppage. Needed because it shows how many people were affected by the interruption.")
    style_change = c.number_input("Style changes (count) *", 0, 5, int(rec["no_of_style_change"]), 1,
                              help="How many times the team switched to a different garment style. Needed because each change costs setup time and slows the team down.")
    day_default = DAYS.index(rec["day"]) if rec["day"] in DAYS else 0
    day = a.selectbox("Day *", DAYS, index=day_default, key="p_day",
                      help="Day of the week. Needed because productivity can differ between days, for example at the start or the end of the week.")

    with st.expander("Team history features (from past records, you can edit them)"):
        h1, h2, h3 = st.columns(3)
        prev_prod = h1.number_input("Previous productivity (0 to 1, where 1 = 100%) *", 0.0, 1.2, float(rec["prev_productivity"]), 0.01,
                                help="The team's productivity in its previous record. Needed because the next result is often close to the last one.")
        roll3 = h1.number_input("Rolling 3 mean (0 to 1, where 1 = 100%) *", 0.0, 1.2, float(rec["rolling_3_mean"]), 0.01,
                            help="Average productivity over the team's last three records. Needed because it smooths out one-off good or bad days and shows the recent trend.")
        hist_mean = h2.number_input("Team historical mean (0 to 1, where 1 = 100%) *", 0.0, 1.2, float(rec["team_hist_mean"]), 0.01,
                                help="The team's long-term average productivity. Needed because it shows the level the team normally performs at.")
        prev_gap = h2.number_input("Previous gap vs target (-1 to 1) *", -1.0, 1.0, float(rec["prev_gap"]), 0.01,
                               help="The difference between the team's previous productivity and its previous target. Positive means the target was beaten, negative means it was missed. Needed because it shows whether the team recently met its goals.")
        prev_inc = h3.number_input("Previous incentive (BDT) *", 0.0, 4000.0, float(rec["prev_incentive"]), 5.0,
                               help="The bonus given in the previous record. Needed because a past bonus can still influence motivation today.")

    d1, d2 = st.columns(2)
    known = d1.checkbox("Today's actual productivity is known", value=True,
                    help="Tick this if you know how productive the team was today. Needed because the future prediction works best with today's real result; if it is unknown, the system uses its own current prediction instead.")
    actual_today = d2.number_input("Today's actual productivity (0 to 1, where 1 = 100%)" + (" *" if known else ""), 0.0, 1.2,
                                   float(rec["actual_productivity"]), 0.01, disabled=not known,
                                   help="The real productivity the team achieved today. Needed as the starting point for predicting the next record.")

    required = {"Targeted productivity": target, "SMV": smv, "No. of workers": workers,
                "Over time": over_time, "Incentive": incentive, "Idle time": idle_time,
                "Idle men": idle_men, "Style changes": style_change,
                "Previous productivity": prev_prod, "Rolling 3 mean": roll3,
                "Team historical mean": hist_mean, "Previous gap vs target": prev_gap,
                "Previous incentive": prev_inc}
    if dept != "finishing":
        required["WIP"] = wip
    if known:
        required["Today's actual productivity"] = actual_today
    missing = [name for name, val in required.items() if val is None]
    if missing:
        st.warning("Entry required: " + ", ".join(missing))

    if st.button("Predict", type="primary") and not missing:
        v = {"team": int(team), "department": dept, "day": day,
             "targeted_productivity": target, "smv": smv, "wip": wip, "over_time": over_time,
             "incentive": incentive, "idle_time": idle_time, "idle_men": idle_men,
             "no_of_style_change": style_change, "no_of_workers": workers,
             "prev_productivity": prev_prod, "rolling_3_mean": roll3, "team_hist_mean": hist_mean,
             "prev_gap": prev_gap, "prev_incentive": prev_inc,
             "actual_productivity": actual_today}
        res = predict_all(bundle, v, actual_known=known)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current productivity", f"{res['cur']:.1%}", f"{(res['cur'] - target) * 100:+.1f}% vs target")
        m2.metric("Current class", res["cur_cls"])
        m3.metric("Future productivity", f"{res['fut']:.1%}", f"{(res['fut'] - res['cur']) * 100:+.1f}% vs current")
        m4.metric("Future class", res["fut_cls"])

        p1, p2 = st.columns(2)
        p1.plotly_chart(proba_chart(res["cur_proba"], "Current class probabilities"), width="stretch")
        p2.plotly_chart(proba_chart(res["fut_proba"], "Future class probabilities"), width="stretch")
        p1.caption("**What this is:** how likely it is that the team's productivity for this record is Low, "
                   "Medium or High. **How to read it:** each bar is a chance, from 0 (no chance) to 1 "
                   "(completely certain). The tallest bar is the level the system expects.")
        p2.caption("**What this is:** the same chart, but for the team's next working record. "
                   "**How to read it:** each bar is a chance, from 0 (no chance) to 1 (completely certain). "
                   "The tallest bar is the level the system expects next.")

        st.info(f"Actual productivity of this record: {rec['actual_productivity']:.1%}"
                + (f" | actual next record: {rec['future_productivity']:.1%}"
                   if pd.notna(rec.get("future_productivity")) else ""))
        if not known:
            st.warning("Today's actual productivity was unknown, so the current prediction was used in the future model.")
        st.caption("The model's typical error is roughly 9% to 10% (MAE). Treat this as a rough planning guide, not an exact number.")


def tab_performance(cfg):
    st.subheader("Model performance (test period)",
                 help="This tab shows how well the system's predictions held up when tested on later days that it was not trained on. Think of it as the system's exam results. It helps you decide how far to trust the predictions on the Predict tab.")
    st.caption(f"Time-based split. Train < {cfg['split_date']} <= Test. Not a random split.")
    cur = load_csv("current_regression_results.csv")
    fut = load_csv("future_regression_results.csv")
    l, r = st.columns(2)
    l.markdown("**Current productivity**",
               help="Scores for the models that estimate how productive a team is on a given day. Each row is one method, and the columns are scores of how far its estimates were from the real values on days it had not seen before. For error scores such as MAE or RMSE, lower is better. Rows labelled baseline are simple reference guesses; a real model should beat them.")
    l.dataframe(cur.round(4), hide_index=True, width="stretch", column_config=col_help(cur))
    r.markdown("**Future productivity**",
               help="Scores for the models that estimate how productive a team will be in its next working record. Each row is one method, and the columns are scores of how far its estimates were from the real values on days it had not seen before. For error scores such as MAE or RMSE, lower is better. Rows labelled baseline are simple reference guesses; a real model should beat them.")
    r.dataframe(fut.round(4), hide_index=True, width="stretch", column_config=col_help(fut))
    st.caption("Compare with the baseline rows: if the model is not better than the baseline, it has not learned anything.")

    cur_t = load_csv("current_test_predictions.csv", ["date"])
    fut_t = load_csv("future_test_predictions.csv", ["date"])
    order = cfg["CLASS_ORDER"]

    c1, c2 = st.columns(2)
    c1.markdown("**Current class: report card**",
                help="A table comparing what the system predicted with what really happened for the productivity level (Low, Medium or High) of a given day. Each row is the real level and each column is the predicted level. The numbers on the diagonal from top-left to bottom-right are correct predictions, so a darker diagonal means a better system. Numbers away from the diagonal are mistakes, and their position shows which levels get mixed up.")
    c2.markdown("**Future class: report card**",
                help="The same comparison for the next working record: what the system predicted against what really happened. Each row is the real level and each column is the predicted level. Numbers on the diagonal are correct predictions, and numbers away from it are mistakes.")
    c1.plotly_chart(confusion_fig(cur_t["productivity_class"], cur_t["pred_current_class"],
                                  "Confusion matrix: current class", order), width="stretch")
    c2.plotly_chart(confusion_fig(fut_t["future_class"], fut_t["pred_future_class"],
                                  "Confusion matrix: future class", order), width="stretch")
    c1.caption("**What this is:** a report card for the system's predictions of current productivity "
               "(Low, Medium or High) on past days it had not seen before. **How to read it:** each row is "
               "what really happened and each column is what the system predicted. The numbers on the "
               "diagonal (top-left to bottom-right) are correct predictions, so a darker diagonal is better. "
               "Numbers away from the diagonal are mistakes.")
    c2.caption("**What this is:** the same report card for the system's predictions of the next working "
               "record's productivity. **How to read it:** each row is what really happened and each column "
               "is what the system predicted. Numbers on the diagonal are correct predictions; numbers "
               "away from it are mistakes.")

    acc_c = (cur_t["productivity_class"] == cur_t["pred_current_class"]).mean()
    acc_f = (fut_t["future_class"] == fut_t["pred_future_class"]).mean()
    base_f = (fut_t["future_class"] == fut_t["productivity_class"]).mean()
    k1, k2, k3 = st.columns(3)
    k1.metric("Current class accuracy", f"{acc_c:.1%}",
              help="Out of all the test days, the share where the system correctly said whether the day's productivity was Low, Medium or High. Higher is better; 100% would mean every guess was right.")
    k2.metric("Future class accuracy", f"{acc_f:.1%}",
              help="The same score, but for the next working record: the share of times the system correctly said whether the next record would be Low, Medium or High. Higher is better.")
    k3.metric("Naive baseline (tomorrow = today)", f"{base_f:.1%}",
              help="A very simple guess: assume the next record will be at the same level as today. It is shown only for comparison. The system's future accuracy should be higher than this number, otherwise it adds no real value.")

    team = st.selectbox("Team", ["All"] + sorted(fut_t["team"].unique().tolist()), key="perf_team",
                        help="Choose All to see every team together, or one team to see only its results in the chart below. Teams perform differently, so this helps you check the system for a single team.")
    f = fut_t if team == "All" else fut_t[fut_t["team"] == team]
    daily = f.groupby("date", as_index=False)[["future_productivity", "pred_future"]].mean()
    st.markdown("**Actual vs predicted productivity**",
                help="Compares the productivity that really happened with the productivity the system predicted, averaged for each day. There are two lines: one for the real values and one for the predictions. The closer the lines are, the more accurate the system is. A big gap between them on a day means the system was far off that day.")
    st.plotly_chart(px.line(daily, x="date", y=["future_productivity", "pred_future"], markers=True,
                            title="Future productivity: actual vs predicted (daily average)"),
                    width="stretch")
    st.caption("**What this is:** a comparison of the productivity that really happened with the productivity "
               "the system predicted, averaged for each day (for all teams, or the team you selected). "
               "**How to read it:** there are two lines, one for the actual values and one for the predicted "
               "values. The closer the two lines are to each other, the more accurate the system is.")


def tab_gallery():
    st.subheader("Notebook charts")
    files = sorted(CHART_DIR.glob("*.html")) if CHART_DIR.exists() else []
    if not files:
        st.info("No charts found in outputs/charts. Run the Plotly section of the notebook.")
        return
    name = st.selectbox("Chart", [f.stem for f in files])
    html = (CHART_DIR / f"{name}.html").read_text(encoding="utf-8")
    st.components.v1.html(html, height=600, scrolling=True)
    st.caption("**What this is:** extra charts about worker productivity, prepared during the analysis. "
               "**How to read it:** pick a chart from the list above. Each chart has its own title that "
               "says what it shows. You can hover over it to see exact values.")


def main():
    st.set_page_config(page_title="Garment Productivity", layout="wide")
    st.markdown(
        """
        <style>
        div[data-testid="stPlotlyChart"], iframe {
            border: 2px solid #00d4ff;
            border-radius: 8px;
            box-shadow: 0 0 6px #00d4ff, 0 0 14px rgba(0, 212, 255, 0.55);
        }
        div[data-testid="stNumberInput"] [data-baseweb="input"],
        div[data-testid="stNumberInput"] [data-baseweb="base-input"],
        div[data-testid="stNumberInputContainer"],
        [class*="st-key-p_"] [data-baseweb="select"] > div {
            border-radius: 8px !important;
            box-shadow: 0 0 0 1.5px #00d4ff, 0 0 8px #00d4ff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Garment Employee Productivity Prediction and Classification")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}\nFirst run Section 14 of the notebook.")
        st.stop()

    bundle = load_bundle()
    cfg = bundle["config"]
    data = load_csv("model_data.csv", ["date", "future_date"])

    t1, t2, t3, t4 = st.tabs(["EDA", "Predict", "Model performance", "Notebook charts"])
    with t1:
        tab_overview(data, cfg)
    with t2:
        tab_predict(bundle, data)
    with t3:
        tab_performance(cfg)
    with t4:
        tab_gallery()


if __name__ == "__main__":
    main()