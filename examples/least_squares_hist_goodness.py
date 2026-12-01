"""
Goodness-of-fit test via Q² for a histogram fit.

The model pdf is normalised to 1; N (total events) is fixed and known.
Expected bin counts:  mu_i = N * integral of pdf over bin i.
The normalisation is NOT a free parameter, so:
    ndf = N_bins - N_shape_params - 1
The -1 accounts for the constraint sum(n_i) = N (multinomial, fixed N).

Q² is computed with the Pearson definition:
    Q² = sum_i (n_i - mu_i)^2 / mu_i
(Pearson is preferred here: mu_i is well-defined even for empty bins,
and the model pdf never gives zero inside the fit range.)

Models available (all fitted by minimising Q² over shape params only):
  Gaussian   : mu, sigma            (2 shape params, ndf = Nbins - 3)
  Exponential: lambda               (1 shape param,  ndf = Nbins - 2)
  Cauchy     : x0, gamma            (2 shape params, ndf = Nbins - 3)
  Uniform    : a, b (edge params)   (2 shape params, ndf = Nbins - 3)

The left panel shows the latest toy: histogram + fitted pdf curve.
The right panel shows the Q² histogram vs chi2(ndf).

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist, norm, expon, cauchy, gamma as gamma_dist
from iminuit import Minuit
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
X_MIN  = -4.0
X_MAX  =  4.0

# Default true model for data generation: Gaussian with these parameters
TRUE_MU    = 0.0
TRUE_SIGMA = 1.0
TRUE_LAM   = 1.0    # for exponential (rate), mapped to [X_MIN, X_MAX]


# ---------------------------------------------------------------------------
# Model definitions
# Each entry: (label, n_shape_params, generator_fn, pdf_fn, init_params_fn)
#   generator_fn(N, rng) -> array of N samples in [X_MIN, X_MAX]
#   pdf_fn(x, params)    -> pdf values (normalised over full real line,
#                           we renormalise to [X_MIN, X_MAX] via bin integrals)
#   init_params_fn()     -> initial parameter guess for minimiser
#   bounds_fn()          -> list of (lo, hi) bounds per param
# ---------------------------------------------------------------------------

# -- Gaussian ----------------------------------------------------------------
def _gauss_gen(N, rng):
    # generate and keep only events inside range (truncated Gaussian)
    xs = []
    while len(xs) < N:
        s = rng.normal(TRUE_MU, TRUE_SIGMA, size=N * 3)
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _gauss_bin_probs(params, edges):
    mu, sigma = params
    sigma = max(sigma, 0.01)
    p = norm.cdf(edges[1:], mu, sigma) - norm.cdf(edges[:-1], mu, sigma)
    total = norm.cdf(X_MAX, mu, sigma) - norm.cdf(X_MIN, mu, sigma)
    return p / max(total, 1e-10)

# -- Gaussian (narrow, sigma=0.5, all bins well-populated) -------------------
# Used to test whether the Q² mean discrepancy is due to empty tail bins.
# With sigma=0.5 over [-4,4] the outermost bins have mu >> 1 even at N=200.
TRUE_MU_NARROW    = 0.0
TRUE_SIGMA_NARROW = 0.5
TRUE_MU_WIDE      = 0.0
TRUE_SIGMA_WIDE   = 2.0

def _gauss_narrow_gen(N, rng):
    xs = []
    while len(xs) < N:
        s = rng.normal(TRUE_MU_NARROW, TRUE_SIGMA_NARROW, size=N * 3)
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _gauss_narrow_bin_probs(params, edges):
    return _gauss_bin_probs(params, edges)   # same formula

def _gauss_narrow_pdf(params, x):
    return _gauss_pdf(params, x)             # same formula

# -- Gaussian (wide, sigma=2, events spread across all bins) -----------------
def _gauss_wide_gen(N, rng):
    xs = []
    while len(xs) < N:
        s = rng.normal(TRUE_MU_WIDE, TRUE_SIGMA_WIDE, size=N * 3)
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _gauss_wide_bin_probs(params, edges):
    return _gauss_bin_probs(params, edges)

def _gauss_wide_pdf(params, x):
    return _gauss_pdf(params, x)

# -- Gaussian signal + quadratic background ----------------------------------
# Model: f(x) = (1-fs)*bkg(x) + fs*sig(x)
# bkg(x) = normalised quadratic: (1 + beta*(x/X_MAX)^2), beta in (-1, inf)
#           chosen positive so the background rises at the edges -> no empty bins
# sig(x) = normalised Gaussian(mu_s, sigma_s)
# Free params: mu_s, sigma_s, fs, beta  (4 params)
TRUE_SB_MU    =  0.5    # signal mean
TRUE_SB_SIGMA =  0.5    # signal width
TRUE_SB_FS    =  0.3    # signal fraction
TRUE_SB_BETA  =  2.0    # background curvature (positive -> U-shaped, no zeros)


def _bkg_norm(beta):
    """Normalisation of (1 + beta*(x/X_MAX)^2) over [X_MIN, X_MAX]."""
    L = X_MAX - X_MIN
    return L * (1.0 + beta / 3.0)   # integral of 1 + beta*u^2 over [-1,1]*L/2


def _bkg_cdf(x, beta):
    """CDF of the quadratic background at x."""
    # integral from X_MIN to x of (1 + beta*((t-centre)/half)^2)
    centre = 0.5 * (X_MIN + X_MAX)
    half   = 0.5 * (X_MAX - X_MIN)
    u      = (x - centre) / half           # u in [-1, 1]
    u_min  = (X_MIN - centre) / half       # = -1
    # integral = half * [u + beta/3 * u^3] from u_min to u
    integral = half * ((u + beta / 3.0 * u**3) - (u_min + beta / 3.0 * u_min**3))
    norm     = _bkg_norm(beta)
    return integral / norm


def _sb_bin_probs(params, edges):
    mu_s, sigma_s, fs, beta = params
    sigma_s = max(sigma_s, 0.01)
    fs      = np.clip(fs, 0.0, 1.0)
    beta    = max(beta, -0.9)   # keep bkg positive everywhere

    # Background bin probabilities
    p_bkg = _bkg_cdf(edges[1:], beta) - _bkg_cdf(edges[:-1], beta)
    p_bkg = np.maximum(p_bkg, 0.0)

    # Signal bin probabilities (Gaussian, renormalised to range)
    sig_total = norm.cdf(X_MAX, mu_s, sigma_s) - norm.cdf(X_MIN, mu_s, sigma_s)
    sig_total = max(sig_total, 1e-10)
    p_sig = (norm.cdf(edges[1:], mu_s, sigma_s) -
             norm.cdf(edges[:-1], mu_s, sigma_s)) / sig_total

    return (1.0 - fs) * p_bkg + fs * p_sig


def _sb_pdf(params, x):
    mu_s, sigma_s, fs, beta = params
    sigma_s = max(sigma_s, 0.01)
    fs      = np.clip(fs, 0.0, 1.0)
    beta    = max(beta, -0.9)
    centre  = 0.5 * (X_MIN + X_MAX)
    half    = 0.5 * (X_MAX - X_MIN)
    u       = (x - centre) / half
    bkg_pdf = (1.0 + beta * u**2) / _bkg_norm(beta)
    sig_total = norm.cdf(X_MAX, mu_s, sigma_s) - norm.cdf(X_MIN, mu_s, sigma_s)
    sig_pdf   = norm.pdf(x, mu_s, sigma_s) / max(sig_total, 1e-10)
    return (1.0 - fs) * bkg_pdf + fs * sig_pdf


def _sb_gen(N, rng):
    """Generate N events from signal+background mixture via rejection sampling."""
    half   = 0.5 * (X_MAX - X_MIN)
    centre = 0.5 * (X_MIN + X_MAX)
    beta   = TRUE_SB_BETA
    u_max  = 1.0 + beta          # maximum of (1 + beta*u^2) on [-1,1]
    xs = []
    while len(xs) < N:
        n_try  = (N - len(xs)) * 6
        # decide signal or background for each candidate
        is_sig = rng.random(size=n_try) < TRUE_SB_FS
        # signal candidates
        s_sig  = rng.normal(TRUE_SB_MU, TRUE_SB_SIGMA, size=n_try)
        # background candidates via rejection sampling
        u      = rng.uniform(-1.0, 1.0,  size=n_try)
        f      = rng.uniform( 0.0, u_max, size=n_try)
        s_bkg  = np.where(f < (1.0 + beta * u**2),
                          u * half + centre, np.nan)
        x_try  = np.where(is_sig, s_sig, s_bkg)
        x_try  = x_try[(~np.isnan(x_try)) & (x_try >= X_MIN) & (x_try < X_MAX)]
        xs.extend(x_try.tolist())
    return np.array(xs[:N])

# -- Exponential -------------------------------------------------------------
def _exp_gen(N, rng):
    xs = []
    while len(xs) < N:
        s = rng.exponential(1.0 / TRUE_LAM, size=N * 3) + X_MIN
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _exp_bin_probs(params, edges):
    lam = max(params[0], 0.01)
    # exponential shifted to start at X_MIN
    scale = 1.0 / lam
    p = (expon.cdf(edges[1:]  - X_MIN, scale=scale) -
         expon.cdf(edges[:-1] - X_MIN, scale=scale))
    total = expon.cdf(X_MAX - X_MIN, scale=scale)
    return p / max(total, 1e-10)

# -- Cauchy ------------------------------------------------------------------
def _cauchy_gen(N, rng):
    xs = []
    while len(xs) < N:
        s = TRUE_MU + rng.standard_cauchy(size=N * 10) * TRUE_SIGMA
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _cauchy_bin_probs(params, edges):
    x0, gamma = params
    gamma = max(gamma, 0.01)
    p = cauchy.cdf(edges[1:], x0, gamma) - cauchy.cdf(edges[:-1], x0, gamma)
    total = cauchy.cdf(X_MAX, x0, gamma) - cauchy.cdf(X_MIN, x0, gamma)
    return p / max(total, 1e-10)

# -- Gamma -------------------------------------------------------------------
# Gamma(k, theta) shifted so it lives on [X_MIN, X_MAX].
# We shift by X_MIN so the support starts there.
# True params: k=2.0, theta=1.0  -> mean = X_MIN + k*theta = -4 + 2 = -2
TRUE_GAMMA_K     = 2.0
TRUE_GAMMA_THETA = 1.5

def _gamma_gen(N, rng):
    xs = []
    while len(xs) < N:
        s = rng.gamma(TRUE_GAMMA_K, TRUE_GAMMA_THETA, size=N * 3) + X_MIN
        s = s[(s >= X_MIN) & (s < X_MAX)]
        xs.extend(s.tolist())
    return np.array(xs[:N])

def _gamma_bin_probs(params, edges):
    k, theta = params
    k     = max(k,     0.1)
    theta = max(theta, 0.1)
    # shift: gamma lives on [0, inf), data shifted by X_MIN
    p = (gamma_dist.cdf(edges[1:]  - X_MIN, a=k, scale=theta) -
         gamma_dist.cdf(edges[:-1] - X_MIN, a=k, scale=theta))
    total = gamma_dist.cdf(X_MAX - X_MIN, a=k, scale=theta)
    return p / max(total, 1e-10)


def _gauss_pdf(params, x):
    mu, sigma = params;  sigma = max(sigma, 0.01)
    total = norm.cdf(X_MAX, mu, sigma) - norm.cdf(X_MIN, mu, sigma)
    return norm.pdf(x, mu, sigma) / max(total, 1e-10)

def _exp_pdf(params, x):
    lam = max(params[0], 0.01);  scale = 1.0 / lam
    total = expon.cdf(X_MAX - X_MIN, scale=scale)
    return expon.pdf(x - X_MIN, scale=scale) / max(total, 1e-10)

def _cauchy_pdf(params, x):
    x0, gamma = params;  gamma = max(gamma, 0.01)
    total = cauchy.cdf(X_MAX, x0, gamma) - cauchy.cdf(X_MIN, x0, gamma)
    return cauchy.pdf(x, x0, gamma) / max(total, 1e-10)

def _gamma_pdf(params, x):
    k, theta = params
    k     = max(k,     0.1)
    theta = max(theta, 0.1)
    total = gamma_dist.cdf(X_MAX - X_MIN, a=k, scale=theta)
    return gamma_dist.pdf(x - X_MIN, a=k, scale=theta) / max(total, 1e-10)


# -- Power law ---------------------------------------------------------------
# f(x) ∝ x^{-alpha},  x in [PL_MIN, PL_MAX],  alpha > 1
# Common in cosmic-ray spectra, galaxy luminosity functions, etc.
PL_MIN, PL_MAX   = 0.5, 8.0
TRUE_PL_ALPHA    = 2.5

def _pl_norm(alpha, xlo, xhi):
    if abs(alpha - 1.0) < 1e-6:
        return np.log(xhi / xlo)
    return (xhi**(1 - alpha) - xlo**(1 - alpha)) / (1 - alpha)

def _pl_gen(N, rng):
    # inverse-CDF sampling: F(x) = (x^{1-alpha} - xlo^{1-alpha}) / norm
    a    = TRUE_PL_ALPHA
    norm = _pl_norm(a, PL_MIN, PL_MAX)
    u    = rng.uniform(0, 1, size=N)
    xs   = (PL_MIN**(1 - a) + u * norm * (1 - a)) ** (1.0 / (1 - a))
    return xs

def _pl_bin_probs(params, edges):
    alpha = max(params[0], 1.001)
    xlo, xhi = edges[:-1], edges[1:]
    p     = (_pl_norm(alpha, xlo, xhi))
    total = _pl_norm(alpha, edges[0], edges[-1])
    return np.maximum(p, 0.0) / max(total, 1e-10)

def _pl_pdf(params, x):
    alpha = max(params[0], 1.001)
    total = _pl_norm(alpha, edges[0] if False else PL_MIN, PL_MAX)
    return x**(-alpha) / max(total, 1e-10)


# -- Maxwell-Boltzmann -------------------------------------------------------
# f(v) ∝ v^2 * exp(-v^2 / (2*sigma_v^2)),  v >= 0
# Speed distribution of particles at thermal equilibrium.
MB_MIN, MB_MAX   = 0.0, 6.0
TRUE_MB_SIGMA    = 1.2

def _mb_pdf_unnorm(v, sigma_v):
    return v**2 * np.exp(-v**2 / (2.0 * sigma_v**2))

def _mb_norm_numerical(sigma_v, xlo, xhi, n=2000):
    v = np.linspace(xlo, xhi, n)
    return np.trapezoid(_mb_pdf_unnorm(v, sigma_v), v)

def _mb_gen(N, rng):
    # Rejection sampling: envelope is v^2 * exp(...) <= peak
    sigma = TRUE_MB_SIGMA
    v_peak = sigma * np.sqrt(2)   # mode of f(v)
    f_peak = _mb_pdf_unnorm(v_peak, sigma)
    xs = []
    while len(xs) < N:
        v = rng.uniform(MB_MIN, MB_MAX, size=N * 4)
        u = rng.uniform(0, f_peak, size=N * 4)
        v = v[u < _mb_pdf_unnorm(v, sigma)]
        xs.extend(v.tolist())
    return np.array(xs[:N])

def _mb_bin_probs(params, edges):
    sigma_v = max(params[0], 0.01)
    p = np.array([
        _mb_norm_numerical(sigma_v, edges[i], edges[i+1])
        for i in range(len(edges) - 1)
    ])
    total = _mb_norm_numerical(sigma_v, edges[0], edges[-1])
    return np.maximum(p, 0.0) / max(total, 1e-10)

def _mb_pdf(params, x):
    sigma_v = max(params[0], 0.01)
    total   = _mb_norm_numerical(sigma_v, MB_MIN, MB_MAX)
    return _mb_pdf_unnorm(x, sigma_v) / max(total, 1e-10)


MODELS = {
    "Gaussian (narrow)": (_gauss_narrow_gen, _gauss_narrow_bin_probs, _gauss_narrow_pdf, 2,
                          ["mu", "sigma"], [0.0, 0.5],
                          [(-2.0, 2.0), (0.05, 2.0)],        (X_MIN, X_MAX)),
    "Gaussian (wide)":   (_gauss_wide_gen,   _gauss_wide_bin_probs,   _gauss_wide_pdf,   2,
                          ["mu", "sigma"], [0.0, 2.0],
                          [(-3.0, 3.0), (0.5, 4.0)],         (X_MIN, X_MAX)),
    "Signal + bkg":      (_sb_gen, _sb_bin_probs, _sb_pdf, 4,
                          ["mu_s", "sigma_s", "fs", "beta"],
                          [0.5, 0.5, 0.3, 2.0],
                          [(-3.0, 3.0), (0.05, 2.0), (0.0, 1.0), (-0.9, 10.0)],
                          (X_MIN, X_MAX)),
    "Exponential":       (_exp_gen,    _exp_bin_probs,    _exp_pdf,    1,
                          ["lam"], [1.0],
                          [(0.05, 5.0)],                      (X_MIN, X_MAX)),
    "Cauchy":            (_cauchy_gen, _cauchy_bin_probs, _cauchy_pdf, 2,
                          ["x0", "gamma"], [0.0, 1.0],
                          [(-3.0, 3.0), (0.05, 4.0)],        (X_MIN, X_MAX)),
    "Gamma":             (_gamma_gen,  _gamma_bin_probs,  _gamma_pdf,  2,
                          ["k", "theta"], [2.0, 1.5],
                          [(0.1, 10.0), (0.1, 5.0)],         (X_MIN, X_MAX)),
    "Power law":         (_pl_gen,     _pl_bin_probs,     _pl_pdf,     1,
                          ["alpha"], [2.5],
                          [(1.01, 6.0)],                      (0.5, 8.0)),
    "Maxwell-Boltzmann": (_mb_gen,     _mb_bin_probs,     _mb_pdf,     1,
                          ["sigma_v"], [1.0],
                          [(0.1, 5.0)],                       (0.0, 6.0)),
}

COLORS = {
    "Gaussian (narrow)":  "#4dd0e1",
    "Gaussian (wide)":    "#0288d1",
    "Signal + bkg":       "#ffb74d",
    "Power law":          "#ef9a9a",
    "Maxwell-Boltzmann":  "#a5d6a7",
    "Exponential":        "#ff7043",
    "Cauchy":      "#ce93d8",
    "Gamma":       "#aed581",
}


# ---------------------------------------------------------------------------
# Core: expected counts and Q²
# ---------------------------------------------------------------------------

def _expected_counts(params, prob_fn, N, edges):
    p = prob_fn(params, edges)
    p = np.maximum(p, 0.0)
    return N * p


def _pearson_q2(n, mu):
    mask = mu > 0
    return float(np.sum((n[mask] - mu[mask])**2 / mu[mask]))


def _fit(n, N, prob_fn, param_names, init_params, bounds, edges):
    """Minimise Pearson Q² over shape params using iminuit."""

    def cost(*args):
        mu = _expected_counts(list(args), prob_fn, N, edges)
        return _pearson_q2(n, mu)

    cost.errordef = 1.0   # Q² is chi2-like: Δ=1 gives 1-sigma errors

    m = Minuit(cost, *init_params, name=param_names)
    for i, (lo, hi) in enumerate(bounds):
        m.limits[i] = (lo, hi)
    m.migrad()

    params_hat = list(m.values)
    mu_hat     = _expected_counts(params_hat, prob_fn, N, edges)
    q2         = float(m.fval)
    return params_hat, mu_hat, q2


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "lshg_rng" not in st.session_state:
        st.session_state.lshg_rng = np.random.default_rng(42)


def _run_toys(n_toys, N, n_bins, model_name, rng):
    gen_fn, prob_fn, pdf_fn, n_params, param_names, init_p, bounds, x_range = MODELS[model_name]
    edges = np.linspace(x_range[0], x_range[1], n_bins + 1)
    q2_vals = []
    last = {}
    for i in range(n_toys):
        xs = gen_fn(N, rng)
        n  = np.histogram(xs, bins=edges)[0].astype(float)
        params_hat, mu_hat, q2 = _fit(
            n, N, prob_fn, param_names, init_p, bounds, edges)
        q2_vals.append(q2)
        if i == n_toys - 1:
            last = {"n": n, "mu_hat": mu_hat,
                    "params_hat": params_hat, "q2": q2,
                    "edges": edges}
    return q2_vals, last


def _reset(N, n_bins, model_name):
    st.session_state.lshg_rng = np.random.default_rng(42)
    q2_vals, last = _run_toys(1, N, n_bins, model_name,
                               st.session_state.lshg_rng)
    st.session_state.lshg_q2   = q2_vals
    st.session_state.lshg_last = last


def _add_toys(n_toys, N, n_bins, model_name):
    q2_vals, last = _run_toys(n_toys, N, n_bins, model_name,
                               st.session_state.lshg_rng)
    st.session_state.lshg_q2.extend(q2_vals)
    st.session_state.lshg_last = last


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_fit(last, model_name, N, n_bins, color):
    n       = last["n"]
    mu_hat  = last["mu_hat"]
    edges   = last["edges"]
    q2      = last["q2"]
    bw      = edges[1] - edges[0]
    centres = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Data bars
    for lo, ni in zip(edges[:-1], n):
        c = "#ef5350" if ni == 0 else "#aed581"
        a = 0.4       if ni == 0 else 0.75
        ax.bar(lo, ni, width=bw, align="edge",
               color=c, alpha=a, edgecolor="#0e1117", linewidth=0.4)

    # Fitted pdf as a continuous curve, scaled to counts per bin width
    x_range    = MODELS[model_name][7]
    x_fine     = np.linspace(x_range[0], x_range[1], 500)
    params_hat = last["params_hat"]
    _, _, pdf_fn, _, _, _, _, _ = MODELS[model_name]
    ax.plot(x_fine, pdf_fn(params_hat, x_fine) * N * bw,
            color=color, lw=2, label=fr"fit  $Q^2$={q2:.2f}")

    # ax.bar(0, 0, color="#ef5350", alpha=0.5, label="empty bin")

    ax.set_xlim(x_range)
    ax.set_xlabel("$x$", color="white")
    ax.set_ylabel("counts", color="white")
    ax.set_title(fr"{model_name} fit   $N$={N}   bins={n_bins}",
                 color="white", fontsize=9, pad=4)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=8, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper right")
    fig.tight_layout()
    return fig


def _plot_q2_dist(q2_vals, ndf, color, model_name):
    n_toys = len(q2_vals)
    q2_arr = np.array(q2_vals)

    x_max = max(chi2_dist.ppf(0.9, max(ndf, 1)) * 2.5,
                float(np.percentile(q2_arr, 99)) * 1.1)
    x_max = min(x_max, chi2_dist.ppf(0.9999, max(ndf, 1)) * 3)
    x_vals = np.linspace(0, x_max, 400)
    n_bins_hist = max(10, min(60, n_toys // 5))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.hist(q2_arr, bins=n_bins_hist, range=(0, x_max),
            density=True, color=color, alpha=0.65,
            label=fr"toys  (n={n_toys})")

    ax.plot(x_vals, chi2_dist.pdf(x_vals, ndf),
            color="white", lw=2,
            label=fr"$\chi^2$({ndf})")
    ax.fill_between(x_vals, chi2_dist.pdf(x_vals, ndf),
                    color="white", alpha=0.05)

    ymax = ax.get_ylim()[1]
    ax.plot(q2_arr[-1], ymax * 0.04, "v",
            color=color, ms=9, zorder=5,
            label=fr"latest $Q^2$={q2_arr[-1]:.2f}")
    ax.axvline(q2_arr.mean(), color=color, lw=1.2, ls=":",
               label=fr"mean={q2_arr.mean():.2f} (exp. {ndf})")
    ax.axvline(ndf, color="white", lw=1.0, ls="--", alpha=0.4)

    ax.set_xlim(0, x_max)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$Q^2$", color="white")
    ax.set_ylabel("density", color="white")
    ax.set_title(fr"ndf = $N_{{bins}}$ − {MODELS[model_name][3]} params − 1 = {ndf}",
                 color="white", fontsize=9, pad=4)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.5, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render():
    _init_state()

    st.title ("Histogram fit and $Q^2$ distribution")

    col_ctrl, col_fit, col_q2 = st.columns([1, 2, 2])

    with col_ctrl:
        # st.markdown(
        #     fr"**Fit:** normalised pdf to histogram"
        #     fr"<br>$N$ fixed, normalisation not free"
        #     fr"<br>ndf = $N_\text{{bins}}$ − $N_\text{{params}}$ − 1",
        #     unsafe_allow_html=True,
        # )
        # st.markdown("")
        model_name = st.selectbox(
            "PDF shape", options=list(MODELS.keys()), key="lshg_model"
        )
        N = st.select_slider(
            "Total events $N$",
            options=[20, 50, 100, 200, 500, 1000, 5000],
            value=200, key="lshg_N",
        )
        n_bins = st.slider(
            "Number of bins", 5, 40, 20, 1, key="lshg_nbins"
        )
        # st.markdown("")
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 100, 500, 1000],
            value=100, key="lshg_ntoys",
        )
        # st.markdown("")
        add_btn   = st.button("▶ Add toys", use_container_width=True,
                              key="lshg_add")
        reset_btn = st.button("↺ Reset",    use_container_width=True,
                              key="lshg_reset")

    color  = COLORS[model_name]
    n_params = MODELS[model_name][3]   # index 3: n_params (after pdf_fn)
    ndf    = max(n_bins - n_params - 1, 1)

    params_last = (model_name, N, n_bins)
    if reset_btn or "lshg_q2" not in st.session_state \
            or st.session_state.get("lshg_params_last") != params_last:
        if reset_btn:
            st.session_state.lshg_rng = np.random.default_rng(42)
        _reset(N, n_bins, model_name)
        st.session_state.lshg_params_last = params_last

    if add_btn:
        _add_toys(n_toys_add, N, n_bins, model_name)

    last    = st.session_state.lshg_last
    q2_vals = st.session_state.lshg_q2
    q2_arr  = np.array(q2_vals)

    with col_fit:
        st.markdown("#### Latest toy fit")
        fig_fit = _plot_fit(last, model_name, N, n_bins, color)
        st.pyplot(fig_fit, use_container_width=True)
        plt.close(fig_fit)

    with col_q2:
        st.markdown(r"#### $Q^2$ distribution")
        fig_q2 = _plot_q2_dist(q2_vals, ndf, color, model_name)
        st.pyplot(fig_q2, use_container_width=True)
        plt.close(fig_q2)

    # # ── Annotation ───────────────────────────────────────────────────────────
    # n_empty = int((last["n"] == 0).sum())
    # st.markdown(
    #     fr"**{model_name}** &nbsp;|&nbsp; "
    #     fr"$N$={N}, bins={n_bins}, ndf={ndf} "
    #     fr"(bins − {n_params} params − 1) &nbsp;|&nbsp; "
    #     fr"empty bins in latest toy: {n_empty} &nbsp;|&nbsp; "
    #     fr"emp. mean $Q^2$ = {q2_arr.mean():.3f} (exp. {ndf}) &nbsp;|&nbsp; "
    #     fr"emp. std = {q2_arr.std(ddof=1):.3f} (exp. {np.sqrt(2*ndf):.3f})",
    #     unsafe_allow_html=True,
    # )
