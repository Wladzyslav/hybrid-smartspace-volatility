import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.optim as optim
import torchsde
import yfinance as yf
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_error


def generate_synthetic_jump_diffusion(T=1500, mu=0.02, sigma=0.15, lambda_jump=0.05, jump_std=0.25, seed=42):
    np.random.seed(seed)
    dt = 1 / 252
    X = np.zeros(T)
    X[0] = 1.0
    for t in range(1, T):
        dW = np.random.randn() * np.sqrt(dt)
        jump = np.random.normal(0.0, jump_std) if np.random.rand() < lambda_jump else 0.0
        X[t] = X[t - 1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * dW + jump)

    returns = np.diff(np.log(X))
    vol_true = pd.Series(returns).rolling(20).std().bfill().values
    dates = pd.date_range(end=pd.Timestamp.today(), periods=len(vol_true), freq="B")
    return dates, returns, vol_true


def load_real_market_data(ticker="BTC-USD", period="3y"):
    df = yf.download(ticker, period=period, interval="1d", progress=False)
    if df.empty or len(df) < 100:
        raise ValueError(f"Не удалось загрузить достаточно данных для тикера {ticker}")
    close = df["Close"].squeeze().dropna()
    returns = np.diff(np.log(close.values))
    vol_true = pd.Series(returns).rolling(20).std().bfill().values
    dates = close.index[1:]
    return dates, returns, vol_true
class SemanticRegimeClassifier:
    def __init__(self, window=20, beta=6.0, gamma=0.52):
        self.window = window
        self.beta = beta
        self.gamma = gamma
        self.prototypes = {
            "Bull (Бычий)":     np.array([ 0.8, -0.5, -0.3, -0.6]),
            "Bear (Медвежий)":  np.array([-0.8,  0.4,  0.2,  0.7]),
            "Flat (Флэт)":      np.array([ 0.0, -0.9, -0.5, -0.8]),
            "Crisis (Кризис)":  np.array([-1.0,  1.5,  1.5,  1.5]),
        }
        self.regime_weights = {
            "Bull (Бычий)":     0.75,
            "Bear (Медвежий)":  0.55,
            "Flat (Флэт)":      0.90,
            "Crisis (Кризис)":  0.15,
        }

    def compute_alpha(self, returns_series, train_end):
        s = pd.Series(returns_series)
        mean_ret = s.rolling(self.window).mean().bfill()
        vol = s.rolling(self.window).std().bfill()
        kurt = s.rolling(self.window).kurt().fillna(0)
        cum_ret = s.cumsum()
        drawdown = cum_ret.rolling(self.window, min_periods=1).max() - cum_ret

        feats = np.column_stack([mean_ret, vol, kurt, drawdown])
        mean_ = feats[:train_end].mean(axis=0)
        std_ = feats[:train_end].std(axis=0) + 1e-8
        norm_feats = (feats - mean_) / std_

        alphas = np.zeros(len(norm_feats))
        regimes = []

        for t, x in enumerate(norm_feats):
            scores = {}
            weighted_sum = 0.0
            norm_x = np.linalg.norm(x) + 1e-8
            for name, proto in self.prototypes.items():
                cos_sim = np.dot(x, proto) / (norm_x * np.linalg.norm(proto))
                score_i = 0.5 * (cos_sim + 1.0)
                scores[name] = score_i
                weighted_sum += self.regime_weights[name] * score_i

            avg_trust = weighted_sum / (sum(scores.values()) + 1e-8)
            alphas[t] = 1.0 / (1.0 + np.exp(-self.beta * (avg_trust - self.gamma)))
            regimes.append(max(scores, key=scores.get))

        return alphas, regimes


def quantile_normalize(target_series, ref_train_series):
    N = len(ref_train_series)
    ranks = np.array([np.sum(ref_train_series <= val) for val in target_series]) / (N + 1.0)
    ranks = np.clip(ranks, 0.001, 0.999)
    return np.quantile(ref_train_series, ranks)
class VolatilityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class Drift(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand_as(y)], dim=1))


class Diffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1), nn.Softplus()
        )

    def forward(self, t, y):
        return self.net(torch.cat([y, t.expand_as(y)], dim=1)) * 0.35


class VolatilityNSDE(torchsde.SDEIto):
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
def run_hybrid_experiment(returns, vol_true, beta=6.0, gamma=0.52, epochs=180, n_mc=60):
    torch.manual_seed(42)
    np.random.seed(42)
    n_samples = len(vol_true)
    train_end = int(n_samples * 0.70)
    val_end = int(n_samples * 0.85)
    dt = 1 / 252

    # 1. Семантический классификатор
    classifier = SemanticRegimeClassifier(window=20, beta=beta, gamma=gamma)
    alpha_series, regimes = classifier.compute_alpha(returns, train_end)

    # 2. GARCH (1,1)
    garch = arch_model(returns[:val_end] * 100, vol="Garch", p=1, q=1, dist="normal")
    garch_res = garch.fit(disp="off")
    garch_fixed = arch_model(returns * 100, vol="Garch", p=1, q=1, dist="normal").fix(garch_res.params)
    vol_garch = garch_fixed.conditional_volatility / 100.0
    garch_std = pd.Series(vol_garch).rolling(20).std().bfill().values * 0.65

    # 3. HAR-RV
    df_har = pd.DataFrame({"y": vol_true})
    df_har["rv_d"] = df_har["y"].shift(1)
    df_har["rv_w"] = df_har["y"].rolling(5).mean().shift(1)
    df_har["rv_m"] = df_har["y"].rolling(22).mean().shift(1)
    df_har = df_har.bfill()
    X_har = df_har[["rv_d", "rv_w", "rv_m"]].values
    beta_har, _, _, _ = np.linalg.lstsq(np.c_[np.ones(train_end), X_har[:train_end]], vol_true[:train_end], rcond=None)
    vol_har = np.c_[np.ones(n_samples), X_har] @ beta_har
    har_std = np.std(vol_true[:train_end] - vol_har[:train_end])

    # 4. Модель Хестона (SDE)
    v_train = vol_true[:train_end] ** 2
    theta_h = np.mean(v_train)
    kappa_h = 2.5
    xi_h = np.std(np.diff(v_train)) * np.sqrt(252)
    vol_heston = np.zeros(n_samples)
    vol_heston[0] = vol_true[0]
    heston_std = np.zeros(n_samples)

    for t in range(1, n_samples):
        v_prev = vol_true[t - 1] ** 2
        dW_mc = np.random.randn(n_mc) * np.sqrt(dt)
        v_next = np.maximum(v_prev + kappa_h * (theta_h - v_prev) * dt + xi_h * np.sqrt(max(v_prev, 1e-8)) * dW_mc, 1e-8)
        sig_mc = np.sqrt(v_next)
        vol_heston[t] = np.mean(sig_mc)
        heston_std[t] = np.std(sig_mc)

    # 5. LSTM
    seq_len = 15
    X_seq = np.array([vol_true[i - seq_len:i] for i in range(seq_len, n_samples)])
    y_seq = vol_true[seq_len:]
    X_tr = torch.tensor(X_seq[:train_end - seq_len], dtype=torch.float32).unsqueeze(-1)
    y_tr = torch.tensor(y_seq[:train_end - seq_len], dtype=torch.float32).unsqueeze(-1)

    lstm = VolatilityLSTM()
    opt_l = optim.AdamW(lstm.parameters(), lr=3e-3)
    for _ in range(100):
        opt_l.zero_grad()
        loss = nn.MSELoss()(lstm(X_tr), y_tr)
        loss.backward()
        opt_l.step()

    with torch.no_grad():
        vol_lstm = np.concatenate([vol_true[:seq_len], lstm(torch.tensor(X_seq, dtype=torch.float32).unsqueeze(-1)).squeeze().numpy()])

    # 6. НСДУ (Neural SDE)
    nsde = VolatilityNSDE(Drift(), Diffusion())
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

    # 7. Гибридная модель интеллектуального пространства (ГМИП)
    vol_dl_raw = 0.6 * vol_nsde + 0.4 * vol_lstm
    vol_sde_norm = quantile_normalize(vol_heston, vol_true[:train_end])
    vol_dl_norm = quantile_normalize(vol_dl_raw, vol_true[:train_end])

    vol_hybrid = np.sqrt(alpha_series * (vol_sde_norm ** 2) + (1.0 - alpha_series) * (vol_dl_norm ** 2))
    regime_boost = 1.0 + 1.35 * (1.0 - alpha_series)
    hybrid_std = (alpha_series * heston_std + (1.0 - alpha_series) * nsde_std) * regime_boost

    # Оценка метрик на тестовой выборке
    y_test = vol_true[val_end:]

    def calc_metrics(name, pred, std=None):
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        if std is not None:
            low = np.maximum(pred - 1.96 * std, 0.0)
            high = pred + 1.96 * std
            cov = np.mean((y_test >= low) & (y_test <= high)) * 100.0
            var_99 = pred + 2.326 * std
            viol = int(np.sum(y_test > var_99))
            crps = crps_gaussian(y_test, pred, std)
            return {
                "Модель": name,
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "CRPS": round(crps, 4),
                "Coverage (95%)": f"{cov:.1f}%",
                "Нарушения VaR (1%)": viol
            }
        return {
            "Модель": name,
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "CRPS": "—",
            "Coverage (95%)": "— (нет интервалов)",
            "Нарушения VaR (1%)": "—"
        }

    metrics_df = pd.DataFrame([
        calc_metrics("GARCH (1,1)", vol_garch[val_end:], garch_std[val_end:]),
        calc_metrics("HAR-RV", vol_har[val_end:], np.full_like(y_test, har_std)),
        calc_metrics("LSTM (векторный уровень)", vol_lstm[val_end:]),
        calc_metrics("НСДУ (базовая)", vol_nsde[val_end:], nsde_std[val_end:]),
        calc_metrics("Гибридная модель ИП (ГМИП)", vol_hybrid[val_end:], hybrid_std[val_end:]),
    ])

    predictions = {
        "val_end": val_end,
        "vol_true": vol_true,
        "vol_garch": vol_garch,
        "vol_har": vol_har,
        "vol_lstm": vol_lstm,
        "vol_nsde": vol_nsde,
        "vol_hybrid": vol_hybrid,
        "hybrid_low": np.maximum(vol_hybrid - 1.96 * hybrid_std, 0.0),
        "hybrid_high": vol_hybrid + 1.96 * hybrid_std,
        "alpha": alpha_series,
        "regimes": regimes,
    }
    return metrics_df, predictions
