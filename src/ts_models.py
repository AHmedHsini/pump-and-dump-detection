"""Séries temporelles (sujet II.A et II.D).

Deux usages différents :
  A. PRÉVOIR (prix du BTC à 48 h)  : ARIMA, SARIMA, LSTM (réseau de neurones), Chronos
  B. DÉTECTER (anomalie avant pump) : ARMA–GARCH(1,1)-Student -> résidus -> CUSUM ; Isolation Forest
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tools import sm_exceptions  # noqa: F401  (statsmodels force ses avertissements à l'import)

warnings.filterwarnings("ignore")


# ============================================================ 1. tests
def stationarity_tests(x: pd.Series, lags: int = 24) -> dict:
    """ADF (H0 : racine unitaire), KPSS (H0 : stationnaire), Ljung–Box (H0 : pas d'autocorrélation)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import adfuller, kpss
    x = pd.Series(x).dropna()
    adf = adfuller(x, autolag="AIC")
    kp = kpss(x, regression="c", nlags="auto")
    lb = acorr_ljungbox(x, lags=[lags], return_df=True)
    lb2 = acorr_ljungbox(x ** 2, lags=[lags], return_df=True)   # effet ARCH (volatilité groupée)
    return {"ADF_stat": adf[0], "ADF_p": adf[1], "KPSS_stat": kp[0], "KPSS_p": kp[1],
            "LjungBox_p": float(lb["lb_pvalue"].iloc[0]), "LjungBox_sq_p": float(lb2["lb_pvalue"].iloc[0])}


# ======================================================= 2. prévision
def select_arima_order(y, max_p=3, max_q=3, d=1, seasonal=None):
    """Choix de (p, q) par AIC (critère d'information d'Akaike : ajustement - complexité)."""
    from statsmodels.tsa.arima.model import ARIMA
    best = (np.inf, None)
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                r = ARIMA(y, order=(p, d, q), seasonal_order=seasonal or (0, 0, 0, 0)).fit()
                if r.aic < best[0]:
                    best = (r.aic, (p, d, q))
            except Exception:
                continue
    return best[1], best[0]


def _quiet(f):
    """Décorateur : masque les avertissements de convergence de statsmodels (très verbeux)."""
    import functools

    @functools.wraps(f)
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return f(*a, **k)
    return g


@_quiet
def forecast_arima(y: np.ndarray, h: int, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), exog=None, exog_future=None):
    """ARIMA si seasonal_order = (0,0,0,0) ; SARIMA sinon, ex. (1,0,1,24) = saison de 24 h."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    m = SARIMAX(y, order=order, seasonal_order=seasonal_order, exog=exog,
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.asarray(m.forecast(h, exog=exog_future))


def forecast_naive(y: np.ndarray, h: int):
    """Marche aléatoire : le meilleur prédicteur est la dernière valeur. Base de comparaison."""
    return np.repeat(y[-1], h)


class LSTMForecaster:
    """Réseau de neurones récurrent : 200 h d'historique -> 48 h futures (log-prix normalisés)."""

    def __init__(self, lookback=200, horizon=48, hidden=32, epochs=30, lr=1e-3, seed=0):
        self.lookback, self.horizon, self.hidden, self.epochs, self.lr, self.seed = lookback, horizon, hidden, epochs, lr, seed

    def _windows(self, y):
        X, Y = [], []
        for t in range(self.lookback, len(y) - self.horizon + 1, 6):
            w = y[t - self.lookback:t]
            X.append(w - w[-1]); Y.append(y[t:t + self.horizon] - w[-1])   # niveau relatif à la dernière valeur
        return np.array(X, np.float32), np.array(Y, np.float32)

    def fit(self, y_train: np.ndarray):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        X, Y = self._windows(y_train)
        self.scale = float(np.std(np.diff(y_train))) * 10 or 1.0
        X, Y = torch.tensor(X / self.scale).unsqueeze(-1), torch.tensor(Y / self.scale)

        class Net(nn.Module):
            def __init__(s, hdim, h):
                super().__init__()
                s.lstm = nn.LSTM(1, hdim, batch_first=True)
                s.head = nn.Linear(hdim, h)

            def forward(s, x):
                o, _ = s.lstm(x)
                return s.head(o[:, -1])
        self.net = Net(self.hidden, self.horizon)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), 64):
                idx = perm[i:i + 64]
                opt.zero_grad()
                loss = nn.functional.l1_loss(self.net(X[idx]), Y[idx])   # perte MAE
                loss.backward()
                opt.step()
        return self

    def predict(self, hist: np.ndarray):
        import torch
        w = hist[-self.lookback:]
        x = torch.tensor(((w - w[-1]) / self.scale).astype(np.float32)).view(1, -1, 1)
        with torch.no_grad():
            return self.net(x).numpy()[0] * self.scale + w[-1]


def load_chronos(model_name: str = "amazon/chronos-bolt-small"):
    """Chronos (Amazon, 2024) : modèle de fondation pré-entraîné sur des milliers de séries.

    Il prévoit SANS entraînement sur nos données (« zero-shot »). Nécessite internet
    au premier lancement pour télécharger les poids depuis HuggingFace.
    """
    try:
        from chronos import BaseChronosPipeline
        return BaseChronosPipeline.from_pretrained(model_name, device_map="cpu")
    except Exception as e:   # pas d'internet / package absent
        print(f"[Chronos] indisponible : {type(e).__name__}: {str(e)[:120]}")
        return None


def forecast_chronos(pipe, hist: np.ndarray, h: int):
    """Renvoie la médiane prédite (quantile 0.5) ; Chronos donne aussi un intervalle."""
    import torch
    q, mean = pipe.predict_quantiles(torch.tensor(hist, dtype=torch.float32), prediction_length=h,
                                     quantile_levels=[0.1, 0.5, 0.9])
    return q[0, :, 1].numpy(), q[0, :, 0].numpy(), q[0, :, 2].numpy()


def walk_forward(y: pd.Series, forecasters: dict, lookback=200, horizon=48, step=48, start=None, to_price=np.exp):
    """Validation glissante : à chaque origine t, on prévoit [t, t+48h) avec les 200 h passées.

    y est le LOG-prix ; to_price=np.exp ramène chaque trajectoire prévue en dollars avant de moyenner.
    Chaque prévisionniste est appelé f(historique, horizon, origine) (l'origine sert aux variables exogènes).
    Cible du sujet II.D : PRIX MOYEN du BTC sur les 48 h suivantes -> erreur absolue sur la moyenne.
    """
    vals = y.values
    start = start or lookback
    rows = []
    for t in range(start, len(vals) - horizon + 1, step):
        hist, fut = vals[t - lookback:t], vals[t:t + horizon]
        row = {"origin": y.index[t], "true_mean": float(np.mean(to_price(fut)))}
        for name, f in forecasters.items():
            try:
                row[name] = float(np.mean(to_price(np.asarray(f(hist, horizon, y.index[t])))))
            except Exception:
                row[name] = np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("origin")


# ============================================ 3. ARMA-GARCH + CUSUM (détection)
@_quiet
def fit_arma_garch(r: pd.Series, p: int = 1, q: int = 1) -> dict:
    """Étape 1 : ARMA(p,q) sur les rendements (moyenne) ; étape 2 : GARCH(1,1)-Student sur les résidus.

        r_t = mu + sum phi_i r_{t-i} + eps_t + sum theta_j eps_{t-j}
        eps_t = sigma_t eta_t,  eta_t ~ Student(nu) de variance 1
        sigma_t^2 = omega + alpha eps_{t-1}^2 + beta sigma_{t-1}^2

    Renvoie un dict : params, nu, eta (résidus standardisés dans l'échantillon), sigma, aic,
    et resid_fn(r_new) qui filtre de NOUVELLES données avec les paramètres estimés (sans ré-estimer).
    """
    from arch import arch_model
    from statsmodels.tsa.arima.model import ARIMA
    scale = 100.0                                   # rendements en % : meilleure convergence numérique
    x = r.dropna() * scale
    arma = ARIMA(x.values, order=(p, 0, q)).fit()
    eps = pd.Series(arma.resid, index=x.index)
    g = arch_model(eps, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    params = {**{f"arma_{k}": v for k, v in zip(arma.model.param_names, arma.params)},
              **{f"garch_{k}": v for k, v in g.params.items()}}
    om, al, be = g.params["omega"], g.params["alpha[1]"], g.params["beta[1]"]

    def standardized_residuals(r_new: pd.Series) -> pd.Series:
        xn = r_new.dropna() * scale
        e = pd.Series(arma.apply(xn.values).resid, index=xn.index)
        s2 = np.empty(len(e)); s2[0] = np.var(eps)
        ev = e.values
        for t in range(1, len(e)):
            s2[t] = om + al * ev[t - 1] ** 2 + be * s2[t - 1]
        return pd.Series(ev / np.sqrt(s2), index=e.index)

    return {"params": params, "nu": float(g.params["nu"]), "eta": g.std_resid, "sigma": g.conditional_volatility,
            "aic": float(arma.aic + g.aic), "aic_arma": float(arma.aic), "resid_fn": standardized_residuals,
            "persistence": float(al + be)}


@_quiet
def select_arma_garch(r: pd.Series, max_p: int = 2, max_q: int = 2) -> dict:
    """Choisit (p, q) de la partie ARMA par AIC, puis ajuste le GARCH."""
    from statsmodels.tsa.arima.model import ARIMA
    x = r.dropna().values * 100
    best = (np.inf, (1, 1))
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                a = ARIMA(x, order=(p, 0, q)).fit().aic
                if a < best[0]:
                    best = (a, (p, q))
            except Exception:
                pass
    out = fit_arma_garch(r, *best[1])
    out["order"] = best[1]
    return out


def cusum(u: np.ndarray, k: float = 0.5, h: float = 5.0):
    """CUSUM unilatéral : S_t = max(0, S_{t-1} + u_t - k), alarme quand S_t > h (puis remise à 0)."""
    S = np.zeros(len(u)); alarms = np.zeros(len(u), bool); s = 0.0
    for t, x in enumerate(np.nan_to_num(u)):
        s = max(0.0, s + x - k)
        if s > h:
            alarms[t] = True
            s = 0.0
        S[t] = s
    return S, alarms


def simulate_arl0(h: float, k: float = 0.5, nu: float = 5.0, n_sim: int = 300, max_len: int = 20_000, seed: int = 0):
    """ARL0 = durée moyenne avant une FAUSSE alarme quand il n'y a pas de pump (données sous H0).

    Sous H0 les résidus eta_t sont i.i.d. Student(nu) de variance 1.
    """
    rng = np.random.default_rng(seed)
    sd = np.sqrt(nu / (nu - 2)) if nu > 2 else 1.0
    S = np.zeros(n_sim)
    run = np.full(n_sim, max_len, dtype=float)
    alive = np.ones(n_sim, bool)
    for t in range(max_len):                       # on simule les n_sim trajectoires en parallèle
        S = np.maximum(0.0, S + rng.standard_t(nu, size=n_sim) / sd - k)
        hit = alive & (S > h)
        run[hit] = t + 1
        alive &= ~hit
        if not alive.any():
            break
    return float(run.mean())


def calibrate_h(target_arl0: float = 24 * 30, k: float = 0.5, nu: float = 5.0, grid=None, seed: int = 0):
    """Plus petit h tel que ARL0(h) >= cible (ex. 1 fausse alarme par mois en données horaires)."""
    grid = grid if grid is not None else np.arange(2.0, 15.01, 0.5)
    table = []
    for h in grid:
        a = simulate_arl0(h, k, nu, seed=seed)
        table.append((h, a))
        if a >= target_arl0:
            return float(h), pd.DataFrame(table, columns=["h", "ARL0"])
    return float(grid[-1]), pd.DataFrame(table, columns=["h", "ARL0"])


def volume_zscore(v: pd.Series, mu: float, sd: float) -> pd.Series:
    """z_t^V = (log V_t - mu) / sigma, mu et sigma estimés en période calme."""
    return (np.log1p(v) - mu) / sd


def index_at_close(k: pd.DataFrame, interval: str = "1h") -> pd.DataFrame:
    """Re-date des chandeliers Binance (indexés par l'heure d'OUVERTURE) à leur heure de CLÔTURE.

    Le prix de clôture et le volume d'une bougie ouverte à t ne sont connus qu'à t + 1 h : c'est l'instant
    où un signal calculé dessus (rendement, z^V, S_t, alarme) devient disponible. Les notebooks 06 et 10
    datent ainsi chaque alarme ; detection_metrics compare ensuite ces instants à tau - 1 h.
    """
    out = k.copy()
    out.index = out.index + pd.Timedelta(interval)
    out.index.name = "disponible_a"
    return out


def detection_metrics(alarm_times: pd.DatetimeIndex, tau: pd.Timestamp, window_h: int = 72,
                      calm_start=None, calm_end=None, gap_hours: int = 1) -> dict:
    """Détection = au moins une alarme dans [tau - 72 h, tau - 1 h] (une alarme à tau même est trop tard).

    alarm_times = instants où chaque alarme est DISPONIBLE (heure de clôture de la bougie, cf. index_at_close).
    Avance = tau - première alarme, en heures.
    """
    pre = alarm_times[(alarm_times >= tau - pd.Timedelta(hours=window_h)) &
                      (alarm_times <= tau - pd.Timedelta(hours=gap_hours))]
    out = {"detected": len(pre) > 0,
           "lead_hours": (tau - pre.min()).total_seconds() / 3600 if len(pre) else np.nan}
    if calm_start is not None:
        calm = alarm_times[(alarm_times >= calm_start) & (alarm_times < calm_end)]
        days = (calm_end - calm_start).total_seconds() / 86400
        out["false_alarms_per_day"] = len(calm) / days
    return out


stationarity_tests = _quiet(stationarity_tests)
select_arima_order = _quiet(select_arima_order)
