from pathlib import Path
import pickle
from datetime import datetime
import os
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models/best_model_xgboost.pkl"
TRAIN_PATH = PROJECT_ROOT / "data/processed/train.csv"
METRICS_DIR = PROJECT_ROOT / "results/metrics"
FIGURES_DIR = PROJECT_ROOT / "results/figures"
APP_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")


@st.cache_resource
def load_model_bundle():
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def load_training_defaults():
    train_df = pd.read_csv(TRAIN_PATH)
    return {
        "windspeed": float(train_df["windspeed"].median()),
        "lag_1": float(train_df["lag_1"].median()),
        "lag_2": float(train_df["lag_2"].median()),
        "lag_24": float(train_df["lag_24"].median()),
        "lag_168": float(train_df["lag_168"].median()),
    }


def get_weather_api_key():
    """Read the OpenWeather key without placing it in source control."""
    try:
        return st.secrets.get("OPENWEATHER_API_KEY") or os.getenv("OPENWEATHER_API_KEY")
    except FileNotFoundError:
        return os.getenv("OPENWEATHER_API_KEY")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_current_weather(city, api_key):
    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"q": city, "appid": api_key, "units": "metric", "lang": "vi"},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    weather_id = int(payload["weather"][0]["id"])
    if weather_id in (800, 801):
        weather_class = 1
    elif 200 <= weather_id < 700:
        weather_class = 3
    else:
        weather_class = 2
    return {
        "temperature": float(payload["main"]["temp"]),
        "humidity": int(payload["main"]["humidity"]),
        "weather": weather_class,
        "description": payload["weather"][0]["description"].capitalize(),
        "city": payload["name"],
    }


def build_input_row(
    selected_date,
    hour,
    temperature_c,
    humidity_percent,
    weather,
    workingday,
    holiday,
    feature_columns,
):
    timestamp = pd.Timestamp(selected_date) + pd.Timedelta(hours=hour)
    hour = timestamp.hour
    month = timestamp.month
    year = timestamp.year
    day_of_week = timestamp.dayofweek
    season = {
        1: 1, 2: 1, 3: 1,
        4: 2, 5: 2, 6: 2,
        7: 3, 8: 3, 9: 3,
        10: 4, 11: 4, 12: 4,
    }[month]
    normalized_temperature = temperature_c / 41.0
    normalized_humidity = humidity_percent / 100.0
    defaults = load_training_defaults()

    values = {
        "yr": int(year >= 2012),
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": day_of_week,
        "workingday": workingday,
        "season": season,
        "temp": normalized_temperature,
        "atemp": normalized_temperature,
        "hum": normalized_humidity,
        "windspeed": defaults["windspeed"],
        "hour": hour,
        "day": timestamp.day,
        "month": month,
        "year": year,
        "day_of_week": day_of_week,
        "day_of_year": timestamp.dayofyear,
        "is_weekend": int(day_of_week >= 5),
        "is_workingday": workingday,
        "rush_hour": int(hour in [7, 8, 9, 16, 17, 18, 19]),
        "weathersit": weather,
        **{name: defaults[name] for name in ["lag_1", "lag_2", "lag_24", "lag_168"]},
    }
    return pd.DataFrame([[values[column] for column in feature_columns]], columns=feature_columns)


def build_next_24h_predictions(
    start_time,
    temperature_c,
    humidity_percent,
    weather,
    workingday,
    holiday,
    model,
    feature_columns,
):
    timestamps = [pd.Timestamp(start_time) + pd.Timedelta(hours=offset) for offset in range(24)]
    hourly_rows = pd.concat(
        [
            build_input_row(
                timestamp.date(),
                timestamp.hour,
                temperature_c,
                humidity_percent,
                weather,
                workingday,
                holiday,
                feature_columns,
            )
            for timestamp in timestamps
        ],
        ignore_index=True,
    )
    predictions = model.predict(hourly_rows)
    return pd.DataFrame({
        "Thời gian": timestamps,
        "Giờ": [timestamp.strftime("%H:%M") for timestamp in timestamps],
        "Số lượng dự báo": [max(0.0, float(value)) for value in predictions],
    })


def render_model_comparison_tab():
    st.markdown("#### Hiệu năng & đánh giá mô hình")
    metric_candidates = [
        ("Tổng hợp Test", METRICS_DIR / "model_comparison_test.csv"),
        ("Tổng hợp Validation", METRICS_DIR / "model_comparison_validation.csv"),
        ("XGBoost Metrics", METRICS_DIR / "xgboost_metrics.csv"),
    ]
    shown_table = False
    for label, path in metric_candidates:
        if path.exists():
            st.caption(label)
            st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
            shown_table = True
    if not shown_table:
        st.info("Chưa tìm thấy file metrics trong thư mục `results/metrics/`.")

    figure_candidates = [
        ("So sánh sai số các mô hình", FIGURES_DIR / "model_comparison_test_errors.png"),
        ("XGBoost: Thực tế vs Dự báo", FIGURES_DIR / "xgboost_actual_vs_predicted.png"),
        ("XGBoost: Mức độ quan trọng của đặc trưng", FIGURES_DIR / "xgboost_feature_importance.png"),
    ]
    available_figs = [(title, path) for title, path in figure_candidates if path.exists()]
    if available_figs:
        cols = st.columns(min(len(available_figs), 2), gap="medium")
        for idx, (title, path) in enumerate(available_figs):
            with cols[idx % len(cols)]:
                st.caption(title)
                st.image(str(path), use_container_width=True)


st.set_page_config(page_title="Bike Demand Prediction", page_icon="🚲", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #0E2342 0%, #070E1A 55%, #050A14 100%);
        color: #E6F1FF;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(15, 29, 50, 0.92), rgba(8, 19, 36, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 18px;
        box-shadow: 0 10px 28px rgba(2, 132, 199, 0.14);
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        color: #F0F9FF;
        margin: 0 0 4px 0;
    }
    .hero-sub {
        color: #7DD3FC;
        font-size: 0.95rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 29, 50, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 6px 18px rgba(2, 132, 199, 0.12);
    }
    div[data-testid="stMetricLabel"] {
        color: #7DD3FC !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0284C7 0%, #06B6D4 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.58rem 1.2rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        filter: brightness(1.12);
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.45);
    }
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
        font-weight: 600;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
    }
    </style>
    <div class="hero-card">
        <div class="hero-title">🚲 Bike Demand Prediction</div>
        <div class="hero-sub">Dự báo nhu cầu thuê xe 24 giờ tới bằng mô hình XGBoost đã lưu &amp; dữ liệu thời tiết OpenWeatherMap</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists() or not TRAIN_PATH.exists():
    st.error("Model or training data is missing. Run PHASE 11 first.")
    st.stop()

bundle = load_model_bundle()
model = bundle["model"]
feature_columns = bundle["feature_columns"]

input_column, result_column = st.columns([0.82, 1.18], gap="large")

with input_column:
    st.subheader("Thông tin đầu vào")
    current_time = datetime.now(APP_TIMEZONE).replace(second=0, microsecond=0)
    selected_date = st.date_input(
        "Ngày bắt đầu dự báo",
        value=current_time.date(),
        help="Mặc định là ngày hiện tại, nhưng bạn có thể chọn ngày khác.",
    )
    st.caption(f"Giờ bắt đầu được lấy tự động theo giờ hiện tại: {current_time:%H:%M}.")

    city = st.text_input("Địa điểm lấy thời tiết", value="Hanoi")
    api_key = get_weather_api_key()
    if not api_key:
        st.warning("Chưa cấu hình OPENWEATHER_API_KEY. Local: .streamlit/secrets.toml · Cloud: Manage app → Settings → Secrets.")

    weather_data = st.session_state.get("weather_data", {})
    city_query = city.strip()
    should_refresh_weather = bool(api_key) and (
        not weather_data or weather_data.get("query") != city_query
    )
    if should_refresh_weather and city_query:
        try:
            weather_data = fetch_current_weather(city_query, api_key)
            weather_data["query"] = city_query
            st.session_state["weather_data"] = weather_data
        except requests.RequestException:
            st.info(f"Không thể tự động lấy thời tiết cho {city}. Bạn có thể nhập thủ công.")

    if st.button("Lấy thời tiết hiện tại", use_container_width=True):
        if not api_key:
            st.error("Hãy thêm OPENWEATHER_API_KEY vào .streamlit/secrets.toml hoặc Secrets trên Cloud.")
        else:
            try:
                weather_data = fetch_current_weather(city_query, api_key)
                weather_data["query"] = city_query
                st.session_state["weather_data"] = weather_data
            except requests.RequestException:
                st.error(f"Không thể lấy dữ liệu thời tiết cho {city}. Kiểm tra tên thành phố và API key.")

    weather_data = st.session_state.get("weather_data", weather_data)
    if weather_data:
        st.success(f"Thời tiết tại {weather_data['city']}: {weather_data['description']}")

    temperature_c = st.number_input(
        "Nhiệt độ (°C)",
        min_value=-20.0,
        max_value=45.0,
        value=float(weather_data.get("temperature", 20.0)),
        step=0.5,
    )
    humidity_percent = st.slider(
        "Độ ẩm (%)",
        min_value=0,
        max_value=100,
        value=int(weather_data.get("humidity", 60)),
    )
    weather_labels = {
        1: "Trời quang / ít mây",
        2: "Sương mù / nhiều mây",
        3: "Mưa hoặc tuyết nhẹ",
        4: "Mưa hoặc tuyết lớn",
    }
    weather = st.selectbox(
        "Điều kiện thời tiết",
        options=[1, 2, 3, 4],
        index=max(0, int(weather_data.get("weather", 1)) - 1),
        format_func=lambda value: weather_labels[value],
    )

    col_day1, col_day2 = st.columns(2)
    with col_day1:
        workingday = int(st.checkbox("Ngày làm việc", value=True))
    with col_day2:
        holiday = int(st.checkbox("Ngày lễ", value=False))

    predict_clicked = st.button("⚡ Dự đoán nhu cầu", type="primary", use_container_width=True)

with result_column:
    st.subheader("Kết quả dự đoán")
    if predict_clicked:
        forecast_start = datetime.combine(selected_date, current_time.time(), tzinfo=APP_TIMEZONE)
        hourly_data = build_next_24h_predictions(
            forecast_start,
            temperature_c,
            humidity_percent,
            weather,
            workingday,
            holiday,
            model,
            feature_columns,
        )
        st.session_state["last_forecast"] = (forecast_start, hourly_data, temperature_c, weather)

    if "last_forecast" in st.session_state:
        forecast_start, hourly_data, temp_used, weather_used = st.session_state["last_forecast"]
        start_val = float(hourly_data.iloc[0]["Số lượng dự báo"])
        total_24h = float(hourly_data["Số lượng dự báo"].sum())
        peak_row = hourly_data.loc[hourly_data["Số lượng dự báo"].idxmax()]
        peak_label = f"{peak_row['Giờ']} ({peak_row['Số lượng dự báo']:,.0f})"

        k1, k2, k3, k4 = st.columns(4, gap="small")
        k1.metric("Thời điểm bắt đầu", f"{start_val:,.0f} lượt")
        k2.metric("Giờ cao điểm", peak_label)
        k3.metric("Tổng 24 giờ tới", f"{total_24h:,.0f} lượt")
        k4.metric("Nhiệt độ", f"{temp_used:.1f}°C")

        tab1, tab2, tab3 = st.tabs(["📈 Biểu đồ 24h", "📋 Bảng chi tiết", "🤖 So sánh mô hình"])

        with tab1:
            chart = go.Figure()
            chart.add_trace(
                go.Scatter(
                    x=hourly_data["Thời gian"],
                    y=hourly_data["Số lượng dự báo"],
                    mode="lines+markers",
                    name="Nhu cầu dự báo",
                    line=dict(color="#38BDF8", width=3),
                    marker=dict(size=7, color="#38BDF8"),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.14)",
                )
            )
            chart.add_trace(
                go.Scatter(
                    x=[hourly_data.iloc[0]["Thời gian"]],
                    y=[start_val],
                    mode="markers",
                    name="Thời điểm hiện tại",
                    marker=dict(color="#22D3EE", size=14, line=dict(color="#F8FAFC", width=2)),
                )
            )
            chart.update_layout(
                title=f"Nhu cầu dự báo trong 24 giờ tới - bắt đầu {forecast_start:%d/%m %H:%M}",
                xaxis_title="Thời gian (giờ)",
                yaxis_title="Số lượng lượt thuê",
                hovermode="x unified",
                height=460,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 29, 50, 0.45)",
                font=dict(color="#E6F1FF"),
                xaxis=dict(gridcolor="rgba(148, 163, 184, 0.16)"),
                yaxis=dict(gridcolor="rgba(148, 163, 184, 0.16)"),
                margin=dict(l=10, r=10, t=55, b=10),
            )
            st.plotly_chart(chart, use_container_width=True)
            st.caption(f"Điều kiện áp dụng: {weather_labels[weather_used]} · Điểm sáng hơn là thời điểm bắt đầu.")

        with tab2:
            display_data = hourly_data[["Giờ", "Số lượng dự báo"]].copy()
            display_data["Số lượng dự báo"] = display_data["Số lượng dự báo"].round(0).astype(int)
            display_data.columns = ["Thời gian", "Nhu cầu (lượt)"]
            st.dataframe(display_data, use_container_width=True, hide_index=True, height=420)
            st.download_button(
                "Tải bảng dự báo (.csv)",
                data=display_data.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"bike_forecast_{forecast_start:%Y%m%d_%H%M}.csv",
                mime="text/csv",
            )

        with tab3:
            render_model_comparison_tab()
    else:
        st.info("Kiểm tra thông tin thời tiết ở bên trái rồi bấm **Dự đoán nhu cầu** để xem 24 giờ tiếp theo.")