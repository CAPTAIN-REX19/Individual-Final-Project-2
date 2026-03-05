import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, accuracy_score, roc_auc_score, confusion_matrix,
)


# PAGE CONFIG

st.set_page_config(
    page_title="Weather ML · Прогноз опадів",
    layout="centered",
)


# LOGIC


DAILY_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_max", "apparent_temperature_min",
    "precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours",
    "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration",
    "relative_humidity_2m_max", "relative_humidity_2m_min",
]

FEATURE_COLS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_max", "apparent_temperature_min",
    "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration",
    "relative_humidity_2m_max", "relative_humidity_2m_min",
    "precipitation_hours",
]


def _fetch_chunk(url, lat, lon, start, end):
    params = {
        "latitude": lat, "longitude": lon,
        "daily": DAILY_VARS,
        "start_date": start, "end_date": end,
        "timezone": "auto",
    }
    resp = requests.get(url, params=params, timeout=30)
    if not resp.ok:
        raise RuntimeError(f"Open-Meteo {resp.status_code}: {resp.text[:200]}")
    daily = resp.json().get("daily", {})
    n = len(daily.get("time", []))
    return [{k: daily[k][i] for k in daily} for i in range(n)]


def fetch_weather(lat, lon, start_date, end_date):
    ARCHIVE  = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST = "https://api.open-meteo.com/v1/forecast"
    today  = datetime.today().date()
    cutoff = today - timedelta(days=6)
    s = datetime.strptime(start_date, "%Y-%m-%d").date()
    e = datetime.strptime(end_date,   "%Y-%m-%d").date()

    rows = []
    if s <= cutoff:
        rows += _fetch_chunk(ARCHIVE, lat, lon,
                             s.isoformat(), min(e, cutoff).isoformat())
    if e > cutoff:
        rows += _fetch_chunk(FORECAST, lat, lon,
                             max(s, cutoff + timedelta(days=1)).isoformat(),
                             e.isoformat())
    if not rows:
        raise RuntimeError("Порожня відповідь від API.")

    df = pd.DataFrame(rows)
    df.rename(columns={"time": "date"}, inplace=True, errors="ignore")
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.fillna(0, inplace=True)
    return df


def prepare_dataset(df):
    df = df.copy()
    df["label"] = (df["precipitation_sum"] > 0).astype(int)
    for col in ["temperature_2m_mean", "precipitation_sum",
                "relative_humidity_2m_max", "wind_speed_10m_max"]:
        df[f"{col}_lag1"] = df[col].shift(1)
    df.dropna(inplace=True)
    feat = [c for c in FEATURE_COLS if c in df.columns]
    feat += [c for c in df.columns if c.endswith("_lag1")]
    return df[feat], df["label"], df, feat


def train_models(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_sc, y_tr)
    lr_pred = lr.predict(X_te_sc)
    lr_prob = lr.predict_proba(X_te_sc)[:, 1]

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_pred = rf.predict(X_te)
    rf_prob = rf.predict_proba(X_te)[:, 1]

    def metrics(y_true, y_pred, y_prob):
        acc = accuracy_score(y_true, y_pred)
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            auc = float("nan")
        report = classification_report(
            y_true, y_pred,
            target_names=["Немає опадів", "Є опади"],
            output_dict=True,
        )
        return {"acc": acc, "auc": auc, "report": report}

    return {
        "Logistic Regression": {
            "model": lr, "scaler": scaler,
            **metrics(y_te, lr_pred, lr_prob),
        },
        "Random Forest": {
            "model": rf, "scaler": None,
            **metrics(y_te, rf_pred, rf_prob),
            "importances": pd.Series(rf.feature_importances_, index=X.columns),
        },
    }


def predict_day(results, df, features, target_date):
    row = df[df["date"] == pd.to_datetime(target_date)]
    if row.empty:
        row = df.tail(1)
    used_date = pd.Timestamp(row["date"].values[0]).date()
    X_row = row[features].values
    preds = {}
    for name, info in results.items():
        sc = info["scaler"]
        xi = sc.transform(X_row) if sc else X_row
        pred = info["model"].predict(xi)[0]
        prob = info["model"].predict_proba(xi)[0]
        preds[name] = {"pred": int(pred), "prob_rain": float(prob[1])}
    return preds, used_date



# SESSION STATE

for key in ["df", "results", "features", "df_prepared"]:
    if key not in st.session_state:
        st.session_state[key] = None


# HEADER

st.markdown("""
<div style="padding:32px 0 24px;text-align:center;">
  <div>Machine Learning · Classification</div>
  <div style="font-size:36px;font-weight:600;color:#f0f4ff;line-height:1.1;">
    Прогноз опадів
  </div>
  <div style="color:#6b8db5;font-size:14px;margin-top:8px;">
    Open-Meteo API · Logistic Regression + Random Forest
  </div>
</div>
""", unsafe_allow_html=True)


# КРОК 1 — ДАНІ

st.markdown('<div class="step-label">Крок 1</div>', unsafe_allow_html=True)
st.markdown('<div class="section-title">Отримання даних</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    lat = st.number_input("Широта (latitude)", value=50.4501, format="%.4f", step=0.01)
    start_date = st.date_input("Дата початку",
                               value=datetime.today() - timedelta(days=365))
with c2:
    lon = st.number_input("Довгота (longitude)", value=30.5234, format="%.4f", step=0.01)
    end_date = st.date_input("Дата кінця", value=datetime.today())

if st.button("Отримати дані з Open-Meteo"):
    days_count = (end_date - start_date).days
    if days_count < 30:
        st.error("Мінімальний рекомендований період — 60 днів.")
    else:
        with st.spinner("Завантаження даних..."):
            try:
                df = fetch_weather(lat, lon,
                                   start_date.strftime("%Y-%m-%d"),
                                   end_date.strftime("%Y-%m-%d"))
                st.session_state.df       = df
                st.session_state.results  = None
                df.to_csv("weather_daily.csv", index=False)
                st.success(f"Завантажено {len(df)} рядків  ·  збережено => weather_daily.csv")
            except Exception as ex:
                st.error(f"Помилка API: {ex}")

if st.session_state.df is not None:
    df = st.session_state.df
    rain_days = int((df["precipitation_sum"] > 0).sum())
    total     = len(df)
    st.markdown(f"""
    <div>
      <div>
        <div>Всього днів</div>
        <div>{total}</div>
      </div>
      <div>
        <div>Дні з опадами</div>
        <div>{rain_days}</div>
      </div>
      <div>
        <div>Без опадів</div>
        <div>{total - rain_days}</div>
      </div>
      <div>
        <div>% опадів</div>
        <div>{rain_days / total * 100:.0f}%</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    with st.expander("Переглянути датасет (перші 10 рядків)"):
        st.dataframe(df.head(10), use_container_width=True)

st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# КРОК 2 — НАВЧАННЯ

st.markdown('<div>Крок 2</div>', unsafe_allow_html=True)
st.markdown('<div>Навчання моделей</div>', unsafe_allow_html=True)

if st.session_state.df is None:
    st.info("Спочатку завантажте дані (Крок 1).")
else:
    if st.button("Навчити модель"):
        with st.spinner("Навчання Logistic Regression та Random Forest..."):
            try:
                X, y, df_prep, feats = prepare_dataset(st.session_state.df)
                results = train_models(X, y)
                st.session_state.results     = results
                st.session_state.features    = feats
                st.session_state.df_prepared = df_prep
                st.success("Обидві моделі навчено успішно!")
            except Exception as ex:
                st.error(f"Помилка навчання: {ex}")

    if st.session_state.results:
        results = st.session_state.results
        for model_name, info in results.items():
            rep   = info["report"]
            f1_1  = rep["Є опади"]["f1-score"]
            f1_0  = rep["Немає опадів"]["f1-score"]
            prec1 = rep["Є опади"]["precision"]
            rec1  = rep["Є опади"]["recall"]

            st.markdown(f"**{model_name}**")
            st.markdown(f"""
            <div>
              <div>
                <div>Accuracy</div>
                <div>{info['acc']:.3f}</div>
              </div>
              <div>
                <div>ROC-AUC</div>
                <div>{info['auc']:.3f}</div>
              </div>
              <div>
                <div>F1 (опади)</div>
                <div>{f1_1:.3f}</div>
              </div>
              <div>
                <div>F1 (без)</div>
                <div>{f1_0:.3f}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander(f"Детальний звіт — {model_name}"):
                rows_rep = []
                for cls in ["Немає опадів", "Є опади"]:
                    r = rep[cls]
                    rows_rep.append({
                        "Клас": cls,
                        "Precision": f"{r['precision']:.3f}",
                        "Recall": f"{r['recall']:.3f}",
                        "F1-score": f"{r['f1-score']:.3f}",
                        "Support": int(r["support"]),
                    })
                st.dataframe(pd.DataFrame(rows_rep),
                             use_container_width=True, hide_index=True)


# КРОК 3 — ПРОГНОЗ

st.markdown('<div>Крок 3</div>', unsafe_allow_html=True)
st.markdown('<div>Прогноз опадів</div>', unsafe_allow_html=True)

if st.session_state.results is None:
    st.info("Спочатку навчіть модель (Крок 2).")
else:
    pred_date = st.date_input("Дата прогнозу", value=datetime.today(), key="pred_input")

    if st.button("Зробити прогноз"):
        try:
            preds, used_date = predict_day(
                st.session_state.results,
                st.session_state.df_prepared,
                st.session_state.features,
                pred_date.strftime("%Y-%m-%d"),
            )
            st.markdown(
                f"<div style='color:#6b8db5;font-size:16px;margin-bottom:16px;'>Прогноз для: {used_date}</div>",
                unsafe_allow_html=True,
            )

            cols = st.columns(len(preds))
            for col, (model_name, p) in zip(cols, preds.items()):
                with col:
                    is_rain   = p["pred"] == 1
                    verdict   = "Очікуються опади" if is_rain else "Опадів не очікується"
                    color     = "#60a5fa" if is_rain else "#4ade80"
                    prob_pct  = p["prob_rain"] * 100

                    st.markdown(f"""
                    <div>
                      <div style="font-size:16px;color:#6b8db5;text-transform:uppercase;
                                  margin-bottom:14px;">{model_name}</div>
                      <div style="font-size:20px;font-weight:600;color:{color};
                                  margin-bottom:14px;">{verdict}</div>
                      <div style="
                                  font-size:16px;color:#a0b4cc;margin-bottom:4px;">
                        Ймовірність опадів
                      </div>
                      <div style="font-size:32px;font-weight:600;
                                  color:{color};">
                        {prob_pct:.1f}%
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
        except Exception as ex:
            st.error(f"Помилка прогнозу: {ex}")