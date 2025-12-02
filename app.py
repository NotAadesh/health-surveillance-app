import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

# ============================================================
# APP CONFIG
# ============================================================
st.set_page_config(
    page_title="Health Crisis Management Suite",
    page_icon="🩺",
    layout="wide"
)

# ============================================================
# STYLES
# ============================================================
st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .sub-title {
        font-size: 16px;
        color: #666;
        margin-bottom: 20px;
    }
    .section-label {
        font-weight: 600;
        margin-top: 10px;
        margin-bottom: 4px;
    }
    .small-note {
        font-size: 12px;
        color: #888;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 16px;
        padding: 8px 18px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA UTILS (SIMULATED + REAL-TIME API)
# ============================================================

def simulate_cases(days: int = 90, base: int = 80) -> pd.DataFrame:
    """
    Generate synthetic daily case counts with random noise and occasional outbreaks.
    """
    rng = np.random.default_rng(seed=42)
    dates = [datetime.today() - timedelta(days=i) for i in range(days)][::-1]

    cases = []
    current = base
    for _ in range(days):
        # daily random fluctuation
        shock = rng.normal(0, 0.12)
        current = max(5, current * (1 + shock))

        # occasional outbreak spike
        if rng.random() < 0.06:
            current *= rng.uniform(1.8, 3.0)

        cases.append(int(current))

    df = pd.DataFrame({
        "date": dates,
        "new_cases": cases
    })
    return df


def load_live_covid_data(country: str = "India", days: int = 120) -> pd.DataFrame:
    """
    Load real-time historical COVID data from disease.sh API (if internet available).
    Falls back to simulated data if request fails.
    """
    url = f"https://disease.sh/v3/covid-19/historical/{country}?lastdays={days}"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        # If country not found, key will differ
        timeline = data.get("timeline", data)
        cases_series = timeline["cases"]

        # cases_series is cumulative; convert to daily
        dates = list(cases_series.keys())
        cum_cases = [cases_series[d] for d in dates]
        daily = [cum_cases[0]] + [max(0, cum_cases[i] - cum_cases[i - 1]) for i in range(1, len(cum_cases))]

        df = pd.DataFrame({
            "date": pd.to_datetime(dates),
            "new_cases": daily
        }).sort_values("date")
        return df

    except Exception:
        st.warning("⚠️ Could not load live API data. Using simulated data instead.")
        return simulate_cases(days=days)


@st.cache_data(show_spinner=False)
def get_data(source: str, country: str, days: int) -> pd.DataFrame:
    if source == "Simulated Data":
        return simulate_cases(days=days)
    else:
        return load_live_covid_data(country=country, days=days)


# ============================================================
# LAYOUT – HEADER + SIDEBAR
# ============================================================
st.markdown('<div class="main-title">🩺 Public Health Surveillance & Resource Command Center</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">'
    'Disease outbreak monitoring • Resource planning • Health outcome forecasting'
    '</div>',
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("⚙️ Global Settings")
    data_source = st.radio(
        "Data source",
        ["Simulated Data", "Live COVID-19 API"],
        index=0
    )

    history_days = st.slider(
        "History window (days)",
        min_value=30,
        max_value=180,
        value=90
    )

    country_name = "India"
    if data_source == "Live COVID-19 API":
        country_name = st.text_input("Country (for API)", value="India")

    st.markdown("---")
    st.caption("All three modules reuse the same underlying data & assumptions.")

# Load data
df = get_data(data_source, country_name, history_days)
df = df.sort_values("date")
df["7d_avg"] = df["new_cases"].rolling(7).mean()

# High-level KPIs
latest_cases = int(df["new_cases"].iloc[-1])
latest_7d = float(df["7d_avg"].iloc[-1]) if not np.isnan(df["7d_avg"].iloc[-1]) else latest_cases
prev_7d = float(df["7d_avg"].iloc[-8]) if len(df) > 14 and not np.isnan(df["7d_avg"].iloc[-8]) else latest_7d
growth_factor = latest_7d / prev_7d if prev_7d > 0 else 1.0

c1, c2, c3 = st.columns(3)
c1.metric("Latest Daily Cases", f"{latest_cases:,}")
c2.metric("7-Day Avg", f"{latest_7d:,.0f}",
          f"{((latest_7d - prev_7d) / prev_7d * 100):+.1f}%" if prev_7d > 0 else "0%")
c3.metric("Growth Factor (approx Rt)", f"{growth_factor:.2f}")

# ============================================================
# TABS – 3 MODELS
# ============================================================
tabs = st.tabs([
    "🦠 Disease Outbreak Detector",
    "🏥 Resource Allocation Optimizer",
    "📈 Health Outcome Predictor"
])

# ============================================================
# MODEL 1 — DISEASE OUTBREAK DETECTOR
# ============================================================
with tabs[0]:
    st.header("🦠 Disease Outbreak Detector")

    st.markdown(
        "This module monitors **daily cases** and flags **potential outbreaks** "
        "based on statistical anomalies in recent trends."
    )

    st.markdown('<div class="section-label">Case Time Series</div>', unsafe_allow_html=True)
    st.line_chart(df.set_index("date")[["new_cases", "7d_avg"]])

    lookback = st.slider("Detection window (days)", 7, 30, 14)
    factor = st.slider("Sensitivity (threshold = mean + N × std)", 1.0, 3.0, 2.0, 0.5)

    recent = df.tail(lookback)
    mu = recent["new_cases"].mean()
    sigma = recent["new_cases"].std(ddof=0)
    threshold = mu + factor * sigma

    df["outbreak_flag"] = df["new_cases"] > threshold
    outbreaks = df[df["outbreak_flag"]]

    st.markdown('<div class="section-label">Detection Summary</div>', unsafe_allow_html=True)
    colA, colB, colC = st.columns(3)
    colA.metric("Detection Window Mean", f"{mu:,.1f}")
    colB.metric("Window Std Dev", f"{sigma:,.1f}")
    colC.metric("Threshold (mean + N·σ)", f"{threshold:,.1f}")

    if outbreaks.empty:
        st.success("✅ No significant outbreak patterns detected under current settings.")
    else:
        st.error(f"⚠️ {len(outbreaks)} day(s) exceed the threshold — potential outbreak episodes.")
        st.dataframe(
            outbreaks[["date", "new_cases"]].rename(columns={
                "date": "Date",
                "new_cases": "Cases"
            }),
            use_container_width=True
        )

    st.caption(
        "Note: This is a simple anomaly detector. In a real deployment, you’d plug in "
        "richer epidemiological models and multi-source surveillance data."
    )

# ============================================================
# MODEL 2 — RESOURCE ALLOCATION OPTIMIZER
# ============================================================
with tabs[1]:
    st.header("🏥 Resource Allocation Optimizer")

    st.markdown(
        "This module estimates **future case load** and suggests **required healthcare resources** "
        "such as beds, ventilators, and vaccines."
    )

    # Basic forecast of total cases in next N days using simple growth heuristic
    horizon = st.slider("Forecast horizon (days)", 7, 45, 14)

    recent_cases = df["new_cases"].tail(14).to_numpy()
    base_mean = recent_cases.mean()
    gf_clipped = min(max(growth_factor, 0.7), 1.5)  # avoid insane growth
    future_cases = []

    last_val = base_mean
    for t in range(1, horizon + 1):
        # decay growth factor slightly towards 1.0 over time
        gf_t = 1 + (gf_clipped - 1) * np.exp(-t / 10)
        last_val = max(0, last_val * gf_t)
        future_cases.append(last_val)

    total_future_cases = int(sum(future_cases))

    # Assumptions for resource needs
    bed_rate = st.slider("Hospitalization rate (% of cases needing beds)", 2, 40, 10) / 100.0
    icu_rate = st.slider("Critical care / ventilator rate (% of cases)", 1, 10, 3) / 100.0
    vax_rate = st.slider("Vaccination / booster target (% of population)", 5, 100, 40) / 100.0

    st.markdown('<div class="section-label">Current Capacity</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    cur_beds = col1.number_input("Available hospital beds", 10, 1_000_000, 5_000)
    cur_vents = col2.number_input("Available ventilators / ICU", 5, 100_000, 800)
    pop_size = col3.number_input("Population covered by this system", 10_000, 500_000_000, 5_000_000)

    required_beds = int(total_future_cases * bed_rate)
    required_vents = int(total_future_cases * icu_rate)
    required_vax = int(pop_size * vax_rate)

    st.markdown('<div class="section-label">Forecasted Demand</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Projected cases (horizon)", f"{total_future_cases:,}")
    c2.metric("Beds required", f"{required_beds:,}", f"Δ {required_beds - cur_beds:+,}")
    c3.metric("Ventilators required", f"{required_vents:,}", f"Δ {required_vents - cur_vents:+,}")

    st.markdown('<div class="section-label">Vaccine / Booster Planning</div>', unsafe_allow_html=True)
    vax_gap = required_vax
    st.metric("People to vaccinate / boost", f"{required_vax:,}")

    # Simple text recommendations
    st.markdown("### 📝 Allocation Recommendations")
    recs = []

    if required_beds > cur_beds:
        recs.append(
            f"- **Beds shortfall:** ~{required_beds - cur_beds:,} beds. "
            "Consider surge capacity (field hospitals, repurposed wards, or inter-facility transfers)."
        )
    else:
        recs.append("- ✅ Bed capacity appears sufficient under current assumptions.")

    if required_vents > cur_vents:
        recs.append(
            f"- **Ventilator/ICU shortfall:** ~{required_vents - cur_vents:,} units. "
            "Plan for equipment rental, sharing agreements, or staggered elective procedures."
        )
    else:
        recs.append("- ✅ Ventilator/ICU capacity appears sufficient.")

    recs.append(
        f"- **Vaccination target:** Aim to vaccinate or boost ~{required_vax:,} people in the covered population."
    )

    st.markdown("\n".join(recs))

    st.caption(
        "These are back-of-the-envelope estimates built from recent case trends. "
        "In a production system, you’d link this to granular regional data, age stratification, "
        "and more robust optimization algorithms."
    )

# ============================================================
# MODEL 3 — HEALTH OUTCOME PREDICTOR
# ============================================================
with tabs[2]:
    st.header("📈 Health Outcome Predictor")

    st.markdown(
        "This module projects **future case trajectories** using a simple growth model, "
        "and categorizes **intervention urgency**."
    )

    proj_horizon = st.slider("Projection horizon (days)", 14, 90, 30, key="proj_horizon")

    # Reuse growth-based projection but with visualization
    hist = df[["date", "new_cases"]].copy()
    last_date = hist["date"].iloc[-1]
    last_val = hist["new_cases"].iloc[-1]

    dates_future = []
    vals_future = []

    gf_clipped = min(max(growth_factor, 0.6), 1.5)

    for t in range(1, proj_horizon + 1):
        gf_t = 1 + (gf_clipped - 1) * np.exp(-t / 15)
        last_val = max(0, last_val * gf_t)
        dates_future.append(last_date + timedelta(days=t))
        vals_future.append(last_val)

    df_future = pd.DataFrame({
        "date": dates_future,
        "new_cases": vals_future
    })

    combined = pd.concat([
        hist.assign(series="Historical"),
        df_future.assign(series="Projected")
    ])

    st.markdown('<div class="section-label">Projected Case Curve</div>', unsafe_allow_html=True)
    pivot = combined.pivot(index="date", columns="series", values="new_cases")
    st.line_chart(pivot)

    # Simple risk classification based on growth factor
    if growth_factor >= 1.2:
        risk_level = "🔴 High"
        msg = (
            "Cases are **growing rapidly**. High risk of health system strain. "
            "Strong non-pharmaceutical interventions and surge planning recommended."
        )
    elif growth_factor >= 1.05:
        risk_level = "🟠 Medium"
        msg = (
            "Cases show a **modest upward trend**. Monitor closely and prepare contingency "
            "plans for targeted interventions."
        )
    elif growth_factor >= 0.9:
        risk_level = "🟢 Stable"
        msg = (
            "Case levels appear **stable or slowly declining**. Maintain current measures and "
            "keep surveillance active."
        )
    else:
        risk_level = "🔵 Declining"
        msg = (
            "Cases are **declining**. Consider gradual easing of measures, while keeping "
            "surge capacity on standby."
        )

    st.markdown("### 🧭 Risk & Intervention Signal")
    st.metric("Risk Level (based on recent trend)", risk_level)
    st.write(msg)

    st.caption(
        "This is a simplified projection, not a full epidemiological SIR/SEIR model. "
        "You can later replace this logic with a proper compartmental or agent-based model."
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "Prototype Health Crisis Management Tool — integrates outbreak detection, "
    "resource planning, and outcome forecasting in a single Streamlit interface."
)
