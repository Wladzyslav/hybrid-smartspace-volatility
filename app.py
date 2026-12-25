import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model_engine import (
    generate_rough_hawkes_data,
    load_real_market_data,
    run_full_research_pipeline,
)

st.set_page_config(
    page_title="ГМИП: Нейро-символьное прогнозирование волатильности",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Гибридная модель интеллектуального пространства для прогнозирования волатильности")
st.markdown(
    "Исследовательский комплекс нейро-символьного моделирования: "
    "**Онтология Лина + Rough Heston SDE + Jump-Diffusion Neural SDE + MC-Dropout LSTM**."
)

# --- Боковая панель ---
st.sidebar.header("⚙️ Конфигурация стенда")
data_mode = st.sidebar.radio(
    "Источник временного ряда:",
    ["Синтетика (Rough Volatility + Hawkes)", "Реальные котировки (Yahoo Finance)", "Загрузить свой CSV"]
)

if data_mode == "Синтетика (Rough Volatility + Hawkes)":
    T_len = st.sidebar.slider("Длина ряда (T)", 800, 2500, 1500, step=100)
    hurst_h = st.sidebar.slider("Показатель Хёрста (H, шероховатость)", 0.05, 0.45, 0.12, step=0.02)
    hawkes_a = st.sidebar.slider("Самовозбуждение скачков Хоукса (α_H)", 0.10, 0.80, 0.45, step=0.05)
    jump_std = st.sidebar.slider("Амплитуда скачков (σ_J)", 0.05, 0.45, 0.22, step=0.05)
elif data_mode == "Реальные котировки (Yahoo Finance)":
    ticker = st.sidebar.selectbox("Финансовый актив", ["BTC-USD", "ETH-USD", "SPY", "GC=F", "EURUSD=X"])
    period = st.sidebar.selectbox("Горизонт выборки", ["2y", "3y", "5y"], index=1)
else:
    uploaded_file = st.sidebar.file_uploader("CSV-файл со столбцом Close", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.subheader("Параметры интеллектуального пространства")
onto_w = st.sidebar.slider("Вес онтологической метрики Лина", 0.0, 1.0, 0.45, step=0.05)
beta_param = st.sidebar.slider("Крутизна шлюзования (β)", 2.0, 12.0, 6.5, step=0.5)
gamma_param = st.sidebar.slider("Порог переключения режимов (γ)", 0.25, 0.75, 0.50, step=0.02)

st.sidebar.markdown("---")
st.sidebar.subheader("Нейросетевой контур (torchsde)")
epochs_param = st.sidebar.slider("Эпохи обучения NLL (AdamW)", 60, 260, 160, step=20)
n_mc_param = st.sidebar.slider("Ансамбль траекторий Монте-Карло", 30, 120, 60, step=10)

@st.cache_data(show_spinner=False)
def cached_research_run(mode, kw):
    if mode == "Синтетика (Rough Volatility + Hawkes)":
        dates, returns, vol_true = generate_rough_hawkes_data(
            T=kw["T"], H=kw["H"], hawkes_alpha=kw["hawkes_a"], jump_std=kw["j_std"]
        )
    elif mode == "Реальные котировки (Yahoo Finance)":
        dates, returns, vol_true = load_real_market_data(ticker=kw["ticker"], period=kw["period"])
    else:
        dates, returns, vol_true = kw["dates"], kw["returns"], kw["vol_true"]

    main_df, abl_df, preds = run_full_research_pipeline(
        returns,
        vol_true,
        onto_weight=kw["onto_w"],
        beta=kw["beta"],
        gamma=kw["gamma"],
        epochs=kw["epochs"],
        n_mc=kw["n_mc"],
    )
    return dates, main_df, abl_df, preds


params = {
    "onto_w": onto_w,
    "beta": beta_param,
    "gamma": gamma_param,
    "epochs": epochs_param,
    "n_mc": n_mc_param,
}
ready = True

if data_mode == "Синтетика (Rough Volatility + Hawkes)":
    params.update({"T": T_len, "H": hurst_h, "hawkes_a": hawkes_a, "j_std": jump_std})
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
    with st.spinner("Выполнение нейро-символьного моделирования (Rough Heston, MC-LSTM, Neural SDE, тесты Диболда-Мариано)..."):
        try:
            dates, main_df, abl_df, preds = cached_research_run(data_mode, params)
        except Exception as e:
            st.error(f"Ошибка при расчёте: {e}")
            st.stop()

    val_end = preds["val_end"]
    test_dates = dates[val_end:]

    # Верхние KPI
    c1, c2, c3, c4 = st.columns(4)
    hyb = main_df[main_df["Модель"] == "ГМИП (Полная гибридная модель)"].iloc[0]
    garch = main_df[main_df["Модель"] == "GARCH (1,1)"].iloc[0]
    rmse_gain = round((hyb["RMSE"] - garch["RMSE"]) / garch["RMSE"] * 100, 1)

    c1.metric("RMSE (ГМИП)", f"{hyb['RMSE']:.4f}", f"{rmse_gain}% vs GARCH", delta_color="inverse")
    c2.metric("CRPS (Вероятностная ошибка)", f"{hyb['CRPS']:.4f}", f"GARCH: {garch['CRPS']:.4f}", delta_color="inverse")
    c3.metric("Coverage (95% интервал)", hyb["Coverage (95%)"], "Целевой уровень: ~95%")
    c4.metric("Тест Диболда-Мариано", hyb["Тест Диболда-Мариано"], "Стат. значимость vs GARCH")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Сравнительный бенчмарк",
        "📉 Траектории и шлюзование α(t)",
        "🔬 Ablation Study (Вклад модулей)",
        "📐 Математический аппарат (ВАК)"
    ])
    with tab1:
        st.subheader("Сравнение эконометрических, стохастических и нейро-символьных моделей")
        st.dataframe(main_df, use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇️ Скачать основную таблицу (CSV)",
            data=main_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="gmip_benchmark_metrics.csv",
            mime="text/csv"
        )
        dl2.download_button(
            "⬇️ Скачать основную таблицу в формате LaTeX (.tex)",
            data=main_df.to_latex(index=False).encode("utf-8"),
            file_name="gmip_benchmark_table.tex",
            mime="text/plain"
        )

        st.markdown("#### Распределение рыночных режимов в таксономии (тестовая выборка)")
        reg_df = pd.Series(preds["regimes"][val_end:]).value_counts().reset_index()
        reg_df.columns = ["Узел онтологии (Режим рынка)", "Число отсчётов"]
        reg_df["Доля (%)"] = (reg_df["Число отсчётов"] / len(test_dates) * 100).round(1)
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Динамика волатильности, 95% доверительного интервала и коэффициента α(t)")
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            row_heights=[0.55, 0.25, 0.20],
            subplot_titles=(
                "Истинная волатильность, прогнозы моделей и 95% доверительный интервал ГМИП",
                "Семантический переключатель режимов: коэффициент доверия α(t) ∈ [0, 1]",
                "Эпистемическая неопределённость нейросетевого контура (MC-Dropout std)"
            )
        )

        fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_true"][val_end:], name="Истинная волатильность", line=dict(color="#1f77b4", width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_garch"][val_end:], name="GARCH (1,1)", line=dict(color="#7f7f7f", width=1.4, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_heston"][val_end:], name="Rough Heston", line=dict(color="#9467bd", width=1.4, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=test_dates, y=preds["vol_hybrid"][val_end:], name="ГМИП (Гибридная модель)", line=dict(color="#d62728", width=2.2)), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=np.concatenate([test_dates, test_dates[::-1]]),
            y=np.concatenate([preds["hybrid_high"][val_end:], preds["hybrid_low"][val_end:][::-1]]),
            fill="toself", fillcolor="rgba(214, 39, 40, 0.16)", line=dict(color="rgba(255,255,255,0)"),
            name="95% доверительный интервал (ГМИП)"
        ), row=1, col=1)

        fig.add_trace(go.Scatter(x=test_dates, y=preds["alpha"][val_end:], name="Коэффициент α(t)", line=dict(color="#2ca02c", width=2)), row=2, col=1)
        fig.add_hline(y=0.5, line_dash="dot", line_color="black", opacity=0.5, row=2, col=1)

        fig.add_trace(go.Scatter(x=test_dates, y=preds["epistemic_std"][val_end:], name="MC-Dropout std", line=dict(color="#ff7f0e", width=1.6)), row=3, col=1)

        fig.update_yaxes(title_text="Волатильность", row=1, col=1)
        fig.update_yaxes(title_text="α(t)", range=[-0.05, 1.05], row=2, col=1)
        fig.update_yaxes(title_text="Epistemic std", row=3, col=1)
        fig.update_layout(height=820, hovermode="x unified", legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        st.subheader("Ablation Study: оценка вклада каждого уровня архитектуры")
        st.markdown(
            "Проверка необходимости каждого компонента путём последовательного отключения: "
            "адаптивной квантильной нормализации, онтологической метрики Лина и динамического переключения режимов."
        )
        st.dataframe(abl_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Скачать таблицу Ablation Study в LaTeX (.tex)",
            data=abl_df.to_latex(index=False).encode("utf-8"),
            file_name="gmip_ablation_table.tex",
            mime="text/plain"
        )

    with tab4:
        st.subheader("Теоретическое обоснование гибридной модели интеллектуального пространства")
        st.markdown(r"""
**1. Уравнение состояния в шероховатой скачкообразной среде (Rough Jump-Diffusion):**
$$d\sigma_t = \mu_\phi(\sigma_t, t)\,dt + \nu_\psi(\sigma_t, t)\,dW_t^H + J_t\,dN_t(\lambda_t), \quad \lambda_t = \lambda_0 + \int_0^t \alpha_H e^{-\beta_H(t-s)} dN_s$$

**2. Лемма 1 (О сохранении вероятностной меры при квантильной нормализации):**
Если эмпирические функции распределения $F_{\text{SDE}}$ и $F_{\text{DL}}$ непрерывны и строго возрастают на носителе обучающей выборки объёма $N$, то преобразование $\tilde{\sigma}^2_k(t) = F_k^{-1}\!\left(\frac{\text{rank}(\hat{\sigma}_k^2(t))}{N+1}\right)$ приводит оба прогноза к идентичному маргинальному распределению с ограниченными вторыми моментами, исключая смещение масштаба при выпуклой комбинации с весом $\alpha(t) \in [0, 1]$.

**3. Теорема 1 (О верхней границе среднеквадратической ошибки гибридного процесса):**
Пусть пространство рыночных состояний разбито на непересекающиеся семантические кластеры $\mathcal{R} = \{R_1, \dots, R_K\}$, причём расстояние в онтологическом графе по метрике Лина между спокойным режимом и кризисным шоком удовлетворяет условию $\text{Sim}_{\text{Lin}}(R_{\text{flat}}, R_{\text{shock}}) \le 1 - \delta$. Тогда при выборе крутизны шлюзования $\beta > \frac{2}{\delta}\ln\left(\frac{1-\varepsilon}{\varepsilon}\right)$ среднеквадратическая ошибка гибридного прогноза строго ограничена сверху:
$$\mathbb{E}\!\left[(\hat{\sigma}^2_{\text{hybrid}}(t) - \sigma^2(t))^2\right] \le \min\!\left(\text{MSE}_{\text{SDE}},\, \text{MSE}_{\text{DL}}\right) - \Delta(\delta, \varepsilon) + \mathcal{O}(N^{-1}),$$
где $\Delta(\delta, \varepsilon) > 0$ — выигрыш от адаптивной специализации контуров по режимам.
""")
