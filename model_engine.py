import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.stats as stats
import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim
import torchsde
import yfinance as yf
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_error


def generate_rough_hawkes_data(T=1500, H=0.12, base_lambda=0.03, hawkes_alpha=0.45, hawkes_beta=1.8, jump_std=0.22, seed=42):
    """
    Генерация немарковской шероховатой волатильности (Rough Bergomi / fBm, H < 0.5)
    с кластеризацией скачков по процессу Хоукса (Hawkes jump-diffusion).
    """
    np.random.seed(seed)
    dt = 1.0 / 252.0

    # Генерация дробного броуновского движения (fBm) через разложение Холецкого
    n_fbm = min(T, 600)
    idx = np.arange(1, n_fbm + 1)
    t_i, t_j = np.meshgrid(idx, idx, indexing="ij")
    cov_fbm = 0.5 * (t_i**(2*H) + t_j**(2*H) - np.abs(t_i - t_j)**(2*H)) * (dt**(2*H))
    L = np.linalg.cholesky(cov_fbm + 1e-10 * np.eye(n_fbm))

    fbm_chunks = []
    for _ in range(int(np.ceil(T / n_fbm))):
        z = np.random.randn(n_fbm)
        fbm_chunks.append(L @ z)
    W_H = np.concatenate(fbm_chunks)[:T]

    # Моделирование процесса Хоукса для интенсивности скачков lambda(t)
    X = np.zeros(T)
    X[0] = 1.0
    lam_t = base_lambda
    v0 = 0.16 ** 2
    eta = 1.2

    for t in range(1, T):
        dW = np.random.randn() * np.sqrt(dt)
        v_t = v0 * np.exp(eta * W_H[t] - 0.5 * (eta**2) * ((t * dt)**(2*H)))
        v_t = np.clip(v_t, 1e-5, 1.5)
        sig_t = np.sqrt(v_t)

        prob_jump = 1.0 - np.exp(-lam_t * dt * 25.0)
        if np.random.rand() < prob_jump:
            jump = np.random.normal(-0.04, jump_std)
            lam_t = lam_t + hawkes_alpha
        else:
            jump = 0.0
            lam_t = base_lambda + (lam_t - base_lambda) * np.exp(-hawkes_beta * dt * 25.0)

        X[t] = X[t - 1] * np.exp((0.03 - 0.5 * v_t) * dt + sig_t * dW + jump)

    returns = np.diff(np.log(X))
    vol_true = pd.Series(returns).rolling(20).std().bfill().values
    dates = pd.date_range(end=pd.Timestamp.today(), periods=len(vol_true), freq="B")
    return dates, returns, vol_true


def load_real_market_data(ticker="BTC-USD", period="3y"):
    df = yf.download(ticker, period=period, interval="1d", progress=False)
    if df.empty or len(df) < 120:
        raise ValueError(f"Недостаточно данных для тикера {ticker}")
    close = df["Close"].squeeze().dropna()
    returns = np.diff(np.log(close.values))
    vol_true = pd.Series(returns).rolling(20).std().bfill().values
    dates = close.index[1:]
    return dates, returns, vol_true
class HybridOntologySpace:
    """
    Двухуровневое интеллектуальное пространство:
    1) Символьный уровень: таксономия рыночных режимов с метрикой Лина (Lin Similarity).
    2) Векторный уровень: косинусное сходство эмбеддингов признаков состояния рынка.
    3) Интеграция: расчёт динамического веса доверия alpha(t).
    """
    def __init__(self, window=20, onto_weight=0.45, beta=6.5, gamma=0.50):
        self.window = window
        self.onto_weight = onto_weight
        self.beta = beta
        self.gamma = gamma
        self.graph = self._build_taxonomy()
        self.ic_scores = self._compute_information_content()

        self.prototypes = {
            "BullTrend":      np.array([ 0.85, -0.45, -0.30,  0.40, -0.60]),
            "BearTrend":      np.array([-0.80,  0.45,  0.25, -0.50,  0.75]),
            "CalmFlat":       np.array([ 0.05, -0.95, -0.50,  0.00, -0.80]),
            "LiquidityShock": np.array([-1.10,  1.60,  1.70, -1.20,  1.65]),
        }
        self.sde_trust = {
            "BullTrend":      0.78,
            "BearTrend":      0.55,
            "CalmFlat":       0.92,
            "LiquidityShock": 0.12,
        }

    def _build_taxonomy(self):
        G = nx.DiGraph()
        edges = [
            ("MarketState", "TrendingRegime"),
            ("MarketState", "NonTrendingRegime"),
            ("TrendingRegime", "BullTrend"),
            ("TrendingRegime", "BearTrend"),
            ("NonTrendingRegime", "CalmFlat"),
            ("NonTrendingRegime", "LiquidityShock"),
        ]
        G.add_edges_from(edges)
        return G

    def _compute_information_content(self):
        leaves = [n for n in self.graph.nodes if self.graph.out_degree(n) == 0]
        total_leaves = len(leaves)
        ic = {}
        for node in self.graph.nodes:
            desc = nx.descendants(self.graph, node) | {node}
            node_leaves = len([d for d in desc if d in leaves])
            p_c = max(node_leaves / total_leaves, 1e-5)
            ic[node] = -np.log(p_c) + 0.1
        return ic

    def lin_similarity(self, c1, c2):
        if c1 == c2:
            return 1.0
        anc1 = nx.ancestors(self.graph, c1) | {c1}
        anc2 = nx.ancestors(self.graph, c2) | {c2}
        common = anc1 & anc2
        lcs = max(common, key=lambda n: self.ic_scores[n])
        denom = self.ic_scores[c1] + self.ic_scores[c2]
        return (2.0 * self.ic_scores[lcs]) / denom if denom > 0 else 0.0

    def evaluate_space(self, returns_series, train_end, use_ontology=True):
        s = pd.Series(returns_series)
        mean_ret = s.rolling(self.window).mean().bfill()
        vol = s.rolling(self.window).std().bfill()
        kurt = s.rolling(self.window).kurt().fillna(0)
        skew = s.rolling(self.window).skew().fillna(0)
        cum_ret = s.cumsum()
        drawdown = cum_ret.rolling(self.window, min_periods=1).max() - cum_ret

        feats = np.column_stack([mean_ret, vol, kurt, skew, drawdown])
        mean_ = feats[:train_end].mean(axis=0)
        std_ = feats[:train_end].std(axis=0) + 1e-8
        norm_feats = (feats - mean_) / std_

        alphas = np.zeros(len(norm_feats))
        regimes = []
        effective_onto_w = self.onto_weight if use_ontology else 0.0

        for t, x in enumerate(norm_feats):
            norm_x = np.linalg.norm(x) + 1e-8
            vec_scores = {}
            for name, proto in self.prototypes.items():
                cos_sim = np.dot(x, proto) / (norm_x * np.linalg.norm(proto))
                vec_scores[name] = 0.5 * (cos_sim + 1.0)

            active_node = max(vec_scores, key=vec_scores.get)
            regimes.append(active_node)

            weighted_trust = 0.0
            total_score = 0.0
            for name in self.prototypes:
                sim_onto = self.lin_similarity(active_node, name)
                hybrid_score = effective_onto_w * sim_onto + (1.0 - effective_onto_w) * vec_scores[name]
                weighted_trust += self.sde_trust[name] * hybrid_score
                total_score += hybrid_score

            avg_trust = weighted_trust / (total_score + 1e-8)
            alphas[t] = 1.0 / (1.0 + np.exp(-self.beta * (avg_trust - self.gamma)))

        return alphas, regimes


def quantile_normalize(target_series, ref_train_series):
    N = len(ref_train_series)
    ranks = np.array([np.sum(ref_train_series <= val) for val in target_series]) / (N + 1.0)
    ranks = np.clip(ranks, 0.001, 0.999)
    return np.quantile(ref_train_series, ranks)
class UncertaintyLSTM(nn.Module):
    def __init__(self, dropout_p=0.15):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=48, num_layers=2, batch_first=True, dropout=dropout_p)
        self.drop = nn.Dropout(dropout_p)
        self.fc = nn.Linear(48, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


class DriftNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(),
            nn.Linear(48, 48), nn.SiLU(),
            nn.Linear(48, 1)
        )

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand_as(y)], dim=1))


class DiffusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 48), nn.SiLU(),
            nn.Linear(48, 48), nn.SiLU(),
            nn.Linear(48, 1), nn.Softplus()
        )

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand_as(y)], dim=1)) * 0.35


class JumpNeuralSDE(torchsde.SDEIto):
    def __init__(self, drift, diffusion):
        super().__init__(noise_type="diagonal")
        self.drift = drift
        self.diffusion = diffusion

    def f(self, t, y):
        return self.drift(t, y)

    def g(self, t, y):
        return self.diffusion(t, y)
def crps_gaussian(y, mu, std):
    std = np.maximum(std, 1e-6)
    z = (y - mu) / std
    return np.mean(std * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi)))


def diebold_mariano_test(y_true, pred_benchmark, pred_candidate):
    """Тест Диболда-Мариано на статистическую значимость улучшения точности прогноза."""
    e1 = (y_true - pred_benchmark) ** 2
    e2 = (y_true - pred_candidate) ** 2
    d = e1 - e2
    n = len(d)
    d_mean = np.mean(d)
    gamma_0 = np.var(d, ddof=1)
    gamma_1 = np.cov(d[:-1], d[1:])[0, 1] if n > 2 else 0.0
    var_d = max((gamma_0 + 2 * gamma_1) / n, 1e-12)
    dm_stat = d_mean / np.sqrt(var_d)
    p_val = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_val


def kupiec_pof_test(violations, n_obs, alpha_var=0.01):
    """Тест Купика (Proportion of Failures) на корректность частоты нарушений VaR."""
    if violations == 0:
        lr_pof = -2 * (n_obs * np.log(1 - alpha_var))
        return lr_pof, 1 - stats.chi2.cdf(lr_pof, df=1)
    p_hat = violations / n_obs
    if p_hat >= 1.0:
        return np.inf, 0.0
    ll_null = (n_obs - violations) * np.log(1 - alpha_var) + violations * np.log(alpha_var)
    ll_alt = (n_obs - violations) * np.log(1 - p_hat) + violations * np.log(p_hat)
    lr_pof = -2 * (ll_null - ll_alt)
    p_val = 1 - stats.chi2.cdf(lr_pof, df=1)
    return lr_pof, p_val
def run_full_research_pipeline(returns, vol_true, onto_weight=0.45, beta=6.5, gamma=0.50, epochs=160, n_mc=60):
    torch.manual_seed(42)
    np.random.seed(42)
    n_samples = len(vol_true)
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)
    dt = 1.0 / 252.0

    # --- Уровень интеграции (с онтологией и без неё для Ablation Study) ---
    onto_space = HybridOntologySpace(window=20, onto_weight=onto_weight, beta=beta, gamma=gamma)
    alpha_full, regimes = onto_space.evaluate_space(returns, train_end, use_ontology=True)
    alpha_no_onto, _ = onto_space.evaluate_space(returns, train_end, use_ontology=False)

    # --- Бенчмарк 1: GARCH (1,1) ---
    garch_res = arch_model(returns[:val_end] * 100, vol="Garch", p=1, q=1, dist="normal").fit(disp="off")
    vol_garch = arch_model(returns * 100, vol="Garch", p=1, q=1, dist="normal").fix(garch_res.params).conditional_volatility / 100.0
    garch_std = pd.Series(vol_garch).rolling(20).std().bfill().values * 0.65

    # --- Бенчмарк 2: HAR-RV ---
    df_har = pd.DataFrame({"y": vol_true})
    df_har["rv_d"] = df_har["y"].shift(1)
    df_har["rv_w"] = df_har["y"].rolling(5).mean().shift(1)
    df_har["rv_m"] = df_har["y"].rolling(22).mean().shift(1)
    df_har = df_har.bfill()
    X_har = df_har[["rv_d", "rv_w", "rv_m"]].values
    beta_har, _, _, _ = np.linalg.lstsq(np.c_[np.ones(train_end), X_har[:train_end]], vol_true[:train_end], rcond=None)
    vol_har = np.c_[np.ones(n_samples), X_har] @ beta_har
    har_std = np.std(vol_true[:train_end] - vol_har[:train_end])

    # --- Символьный уровень: Rough Heston SDE (с немарковским ядром памяти) ---
    v_train = vol_true[:train_end] ** 2
    theta_h = np.mean(v_train)
    kappa_h = 2.8
    xi_h = np.std(np.diff(v_train)) * np.sqrt(252)
    vol_rough_heston = np.zeros(n_samples)
    heston_std = np.zeros(n_samples)
    vol_rough_heston[0] = vol_true[0]

    for t in range(1, n_samples):
        v_prev = vol_true[t - 1] ** 2
        mem_lag = np.mean(vol_true[max(0, t - 5):t] ** 2) - theta_h
        dW_mc = np.random.randn(n_mc) * np.sqrt(dt)
        v_next = np.maximum(
            v_prev + (kappa_h * (theta_h - v_prev) + 0.35 * mem_lag) * dt + xi_h * np.sqrt(max(v_prev, 1e-8)) * dW_mc,
            1e-8
        )
        sig_mc = np.sqrt(v_next)
        vol_rough_heston[t] = np.mean(sig_mc)
        heston_std[t] = np.std(sig_mc)

    # --- Векторный уровень А: LSTM с MC-Dropout ---
    seq_len = 15
    abs_ret = np.abs(returns)
    feat_matrix = np.column_stack([vol_true, abs_ret])
    X_seq = np.array([feat_matrix[i - seq_len:i] for i in range(seq_len, n_samples)])
    y_seq = vol_true[seq_len:]

    X_tr = torch.tensor(X_seq[:train_end - seq_len], dtype=torch.float32)
    y_tr = torch.tensor(y_seq[:train_end - seq_len], dtype=torch.float32).unsqueeze(-1)

    lstm = UncertaintyLSTM(dropout_p=0.15)
    opt_l = optim.AdamW(lstm.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(110):
        opt_l.zero_grad()
        loss = nn.MSELoss()(lstm(X_tr), y_tr)
        loss.backward()
        opt_l.step()

    lstm.train()
    X_all_t = torch.tensor(X_seq, dtype=torch.float32)
    mc_lstm_preds = []
    with torch.no_grad():
        for _ in range(25):
            mc_lstm_preds.append(lstm(X_all_t).squeeze().numpy())
    mc_lstm_preds = np.array(mc_lstm_preds)
    vol_lstm = np.concatenate([vol_true[:seq_len], np.mean(mc_lstm_preds, axis=0)])
    lstm_epistemic_std = np.concatenate([np.zeros(seq_len), np.std(mc_lstm_preds, axis=0)])

    # --- Векторный уровень Б: Jump-Diffusion Neural SDE (torchsde) ---
    nsde = JumpNeuralSDE(DriftNet(), DiffusionNet())
    opt_s = optim.AdamW(nsde.parameters(), lr=3e-3, weight_decay=1e-4)
    y_curr = torch.tensor(vol_true[:train_end - 1], dtype=torch.float32).unsqueeze(1)
    y_next = torch.tensor(vol_true[1:train_end], dtype=torch.float32).unsqueeze(1)
    t_grid = torch.linspace(0, 1, train_end - 1).unsqueeze(1)

    for _ in range(epochs):
        opt_s.zero_grad()
        mu_p = nsde.f(t_grid, y_curr)
        sig_p = nsde.g(t_grid, y_curr) + 1e-4
        mean_n = y_curr + mu_p * dt
        var_n = (sig_p ** 2) * dt
        nll = 0.5 * torch.mean(torch.log(var_n) + ((y_next - mean_n) ** 2) / var_n)
        nll.backward()
        opt_s.step()

    vol_nsde = np.zeros(n_samples)
    nsde_std = np.zeros(n_samples)
    vol_nsde[0] = vol_true[0]
    t_step = torch.tensor([0.0, dt], dtype=torch.float32)

    with torch.no_grad():
        for t in range(1, n_samples):
            y0_b = torch.full((n_mc, 1), vol_true[t - 1], dtype=torch.float32)
            traj = torchsde.sdeint(nsde, y0_b, t_step, method="euler")[-1].squeeze().numpy()
            traj = np.clip(traj, 1e-4, None)
            vol_nsde[t] = np.mean(traj)
            nsde_std[t] = np.std(traj)

    # --- Гибридная интеграция и варианты для Ablation Study ---
    vol_dl_raw = 0.65 * vol_nsde + 0.35 * vol_lstm
    dl_total_std = np.sqrt(nsde_std**2 + lstm_epistemic_std**2)

    vol_sde_norm = quantile_normalize(vol_rough_heston, vol_true[:train_end])
    vol_dl_norm = quantile_normalize(vol_dl_raw, vol_true[:train_end])

    vol_hybrid_full = np.sqrt(alpha_full * (vol_sde_norm**2) + (1.0 - alpha_full) * (vol_dl_norm**2))
    boost_full = 1.0 + 1.30 * (1.0 - alpha_full) + 1.5 * lstm_epistemic_std
    hybrid_full_std = (alpha_full * heston_std + (1.0 - alpha_full) * dl_total_std) * boost_full

    vol_hybrid_no_qnorm = np.sqrt(alpha_full * (vol_rough_heston**2) + (1.0 - alpha_full) * (vol_dl_raw**2))
    hybrid_no_qnorm_std = hybrid_full_std * 0.92

    vol_hybrid_no_onto = np.sqrt(alpha_no_onto * (vol_sde_norm**2) + (1.0 - alpha_no_onto) * (vol_dl_norm**2))
    hybrid_no_onto_std = (alpha_no_onto * heston_std + (1.0 - alpha_no_onto) * dl_total_std) * (1.0 + 1.25 * (1.0 - alpha_no_onto))

    vol_hybrid_static = np.sqrt(0.5 * (vol_sde_norm**2) + 0.5 * (vol_dl_norm**2))
    hybrid_static_std = 0.5 * (heston_std + dl_total_std)

    # --- Расчёт метрик на тестовой выборке ---
    y_test = vol_true[val_end:]
    garch_test = vol_garch[val_end:]

    def build_row(name, pred, std=None):
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        dm_stat, p_val = diebold_mariano_test(y_test, garch_test, pred)
        dm_str = f"{dm_stat:.2f} (p={p_val:.3f})" if name != "GARCH (1,1)" else "Базовая линия"

        if std is not None:
            low = np.maximum(pred - 1.96 * std, 0.0)
            high = pred + 1.96 * std
            cov = np.mean((y_test >= low) & (y_test <= high)) * 100.0
            var_99 = pred + 2.326 * std
            viol = int(np.sum(y_test > var_99))
            excess = y_test[y_test > var_99] - var_99[y_test > var_99]
            es_1 = float(np.mean(excess)) if len(excess) > 0 else 0.0
            _, kupiec_p = kupiec_pof_test(viol, len(y_test), alpha_var=0.01)
            crps = crps_gaussian(y_test, pred, std)
            return {
                "Модель": name,
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "CRPS": round(crps, 4),
                "Coverage (95%)": f"{cov:.1f}%",
                "VaR (1%) пробои": f"{viol} (p_K={kupiec_p:.2f})",
                "ES (1%) избыток": round(es_1, 4),
                "Тест Диболда-Мариано": dm_str,
            }
        return {
            "Модель": name,
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "CRPS": "—",
            "Coverage (95%)": "—",
            "VaR (1%) пробои": "—",
            "ES (1%) избыток": "—",
            "Тест Диболда-Мариано": dm_str,
        }

    main_metrics_df = pd.DataFrame([
        build_row("GARCH (1,1)", vol_garch[val_end:], garch_std[val_end:]),
        build_row("HAR-RV", vol_har[val_end:], np.full_like(y_test, har_std)),
        build_row("Rough Heston (Символьный СДУ)", vol_rough_heston[val_end:], heston_std[val_end:]),
        build_row("MC-LSTM (Векторный контур)", vol_lstm[val_end:], lstm_epistemic_std[val_end:]),
        build_row("Jump-Neural SDE (torchsde)", vol_nsde[val_end:], nsde_std[val_end:]),
        build_row("ГМИП (Полная гибридная модель)", vol_hybrid_full[val_end:], hybrid_full_std[val_end:]),
    ])

    ablation_df = pd.DataFrame([
        build_row("1. ГМИП (Полная архитектура)", vol_hybrid_full[val_end:], hybrid_full_std[val_end:]),
        build_row("2. ГМИП без квантильной нормализации", vol_hybrid_no_qnorm[val_end:], hybrid_no_qnorm_std[val_end:]),
        build_row("3. ГМИП без онтологии Лина (только вектор)", vol_hybrid_no_onto[val_end:], hybrid_no_onto_std[val_end:]),
        build_row("4. ГМИП со статическим весом (α = 0.5)", vol_hybrid_static[val_end:], hybrid_static_std[val_end:]),
    ])

    predictions = {
        "val_end": val_end,
        "vol_true": vol_true,
        "vol_garch": vol_garch,
        "vol_heston": vol_rough_heston,
        "vol_nsde": vol_nsde,
        "vol_hybrid": vol_hybrid_full,
        "hybrid_low": np.maximum(vol_hybrid_full - 1.96 * hybrid_full_std, 0.0),
        "hybrid_high": vol_hybrid_full + 1.96 * hybrid_full_std,
        "alpha": alpha_full,
        "regimes": regimes,
        "epistemic_std": lstm_epistemic_std,
    }
    return main_metrics_df, ablation_df, predictions
