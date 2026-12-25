import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model_engine import (
    generate_synthetic_jump_diffusion,
    load_real_market_data,
    run_hybrid_experiment,
)

st.set_page_config(page_title="ГМИП: Прогнозирование волатильности", page_icon="📈", layout="wide")

st.title("📈 Гибридная модель интеллектуального пространства для прогнозирования волатильности")
st.markdown(
    "Интерактивный прототип для экспериментального исследования гибридной архитектуры "
    "**(Символьный СДУ Хестона + Векторный НСДУ/LSTM + Семантический классификатор режимов $\\alpha(t)$)**."
)

st.sidebar.header("⚙️ Параметры эксперимента")
data_mode = st.sidebar.radio(
    "Источник данных:",
    ["Синтетика (Jump-Diffusion)", "Реальные котировки (Yahoo Finance)", "Загрузить свой CSV"]
)

if data_mode == "Синтетика (Jump-Diffusion)":
    T_len = st.sidebar.slider("Длина временного ряда (T)", 800, 3000, 1500, step=100)
    lam_jump = st.sidebar.slider("Интенсивность скачков (λ)", 0.01, 0.15, 0.05, step=0.01)
    jump_std = st.sidebar.slider("Амплитуда скачков (σ_jump)", 0.05, 0.50, 0.25, step=0.05)
elif data_mode == "Реальные котировки (Yahoo Finance)":
    ticker = st.sidebar.selectbox("Финансовый инструмент", ["BTC-USD", "ETH-USD", "SPY", "GC=F", "EURUSD=X"])
    period = st.sidebar.selectbox("Период истории", ["2y", "3y", "5y"], index=1)
else:
    uploaded_file = st.sidebar.file_uploader("CSV-файл со столбцом Close", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.subheader("Параметры семантического переключателя")
beta_param = st.sidebar.slider("Крутизна сигмоиды (β)", 1.0, 12.0, 6.0, step=0.5)
gamma_param = st.sidebar.slider("Пороговый параметр (γ)", 0.20, 0.80, 0.52, step=0.02)

st.sidebar.markdown("---")
st.sidebar.subheader("Параметры обучения НСДУ")
epochs_param = st.sidebar.slider("Эпохи обучения (AdamW)", 60, 300, 150, step=30)
n_mc_param = st.sidebar.slider("Траектории Монте-Карло", 30, 120, 60, step=10)


@st.cache_data(show_spinner=False)
def cached_experiment(mode, kwargs_dict):
    if mode == "Синтетика (Jump-Diffusion)":
        dates, returns, vol_true = generate_synthetic_jump_diffusion(
            T=kwargs_dict["T"], lambda_jump=kwargs_dict["lam"], jump_std=kwargs_dict["j_std"]
        )
    elif mode == "Реальные котировки (Yahoo Finance)":
        dates, returns, vol_true = load_real_market_data(
            ticker=kwargs_dict["ticker"], period=kwargs_dict["period"]
        )
    else:
        dates, returns, vol_true = kwargs_dict["dates"], kwargs_dict["returns"], kwargs_dict["vol_true"]

    metrics_df, preds = run_hybrid_experiment(
        returns,
        vol_true,
        beta=kwargs_dict["beta"],
        gamma=kwargs_dict["gamma"],
        epochs=kwargs_dict["epochs"],
        n_mc=kwargs_dict["n_mc"],
    )
    return dates, metrics_df, preds


params = {"beta": beta_param, "gamma": gamma_param, "epochs": epochs_param, "n_mc": n_mc_param}
ready = True

if data_mode == "Синтетика (Jump-Diffusion)":
    params.update({"T": T_len, "lam": lam_jump, "j_std": jump_std})
elif data_mode == "Реальные котировки (Yahoo Finance)":
    params.update({"ticker": ticker, "period": period})
else:
    if uploaded_file is not None:
        df_up = pd.read_csv(uploaded_file)
        if "Close" not in df_up.columns:
            st.error("В загруженном CSV должен присутствовать столбец 'Close'.")
            ready = False
        else:
            close_vals = df_up["Close"].dropna().values
            rets = np.diff(np.log(close_vals))
            v_true = pd.Series(rets).rolling(20).std().bfill().values
            dts = pd.date_range(end=pd.Timestamp.today(), periods=len(v_true), freq="B")
            params.update({"dates": dts, "returns": rets, "vol_true": v_true})
    else:
        st.info("Загрузите CSV-файл в боковой панели или выберите другой источник данных.")
        ready = False

if ready:
    with st.spinner("Обучение моделей (GARCH, HAR-RV, Heston, LSTM, НСДУ) и расчёт семантических весов α(t)..."):
        try:
            dates, metrics_df, preds = cached_experiment(data_mode, params)
        except Exception as e:
            st.error(f"Ошибка при выполнении расчёта: {e}")
            st.stop()

    val_end = preds["val_end"]
    test_dates = dates[val_end:]

    col1, col2, col3, col4 = st.columns(4)
    hybrid_row = metrics_df[metrics_df["Модель"] == "Гибридная модель ИП (ГМИП)"].iloc[0]
    garch_row = metrics_df[metrics_df["Модель"] == "GARCH (1,1)"].iloc[0]

    rmse_diff = round((hybrid_row["RMSE"] - garch_row["RMSE"]) / garch_row["RMSE"] * 100, 1)
    col1.metric("RMSE (Гибридная модель)", f"{hybrid_row['RMSE']:.4f}", f"{rmse_diff}% vs GARCH", delta_color="inverse")
    col2.metric("Coverage (95% интервал)", hybrid_row["Coverage (95%)"], "Целевой уровень: ~95%")
    col3.metric("Нарушения VaR (1%)", f"{hybrid_row['Нарушения VaR (1%)']} шт.", f"GARCH: {garch_row['Нарушения VaR (1%)']} шт.", delta_color="inverse")
    col4.metric("Средний вес α(t) на тесте", f"{np.mean(preds['alpha'][val_end:]):.3f}", "Доверие символьному СДУ")

    st.subheader("📊 Сравнительная таблица метрик качества (тестовая выборка 15%)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    c_dl1, c_dl2 = st.columns(2)
    c_dl1.download_button(
        "⬇️ Скачать таблицу метрик (CSV)",
        data=metrics_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="volatility_metrics.csv",
        mime="text/csv"
    )
    c_dl2.download_button(
        "⬇️ Скачать таблицу для LaTeX (.tex)",
        data=metrics_df.to_latex(index=False).encode("utf-8"),
        file_name="volatility_table.tex",
        mime="text/plain"
    )

    st.subheader("📉 Динамика прогноза волатильности и адаптивного коэффициента α(t)")
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=(
            "Истинная волатильность, прогнозы моделей и 95% доверительный интервал ГМИП",
            "Семантический переключатель режимов: коэффициент доверия α(t) ∈"
        )
    )

    fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_true"][val_end:], name="Истинная волатильность", line=dict(color="#1f77b4", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_garch"][val_end:], name="GARCH (1,1)", line=dict(color="#7f7f7f", width=1.5, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_nsde"][val_end:], name="НСДУ (базовая)", line=dict(color="#ff7f0e", width=1.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_hybrid"][val_end:], name="Гибридная модель ИП", line=dict(color="#d62728", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=np.concatenate([test_dates, test_dates[::-1]]),
        y=np.concatenate([preds["hybrid_high"][val_end:], preds["hybrid_low"][val_end:][::-1]]),
        fill="toself", fillcolor="rgba(214, 39, 40, 0.16)", line=dict(color="rgba(255,255,255,0)"),
        name="95% доверительный интервал (ГМИП)"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=test_dates, y=preds["alpha"][val_end:], name="Коэффициент α(t)", line=dict(color="#2ca02c", width=2)), row=2, col=1)
    fig.add_hline(y=0.5, line_dash="dot", line_color="black", opacity=0.5, row=2, col=1)
    fig.update_yaxes(title_text="Волатильность", row=1, col=1)
    fig.update_yaxes(title_text="α(t)", range=[-0.05, 1.05], row=2, col=1)
    fig.update_layout(height=680, hovermode="x unified", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🧭 Распределение классифицированных рыночных режимов на тестовой выборке")
    regime_counts = pd.Series(preds["regimes"][val_end:]).value_counts().reset_index()
    regime_counts.columns = ["Рыночный режим", "Количество наблюдений"]
    regime_counts["Доля (%)"] = (regime_counts["Количество наблюдений"] / len(test_dates) * 100).round(1)
    st.dataframe(regime_counts, use_container_width=True, hide_index=True)
