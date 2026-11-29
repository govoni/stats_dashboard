"""
Distribution of estimators from histogram fits: Neyman, Pearson, Binomial, ML.

For each toy experiment:
  1. Draw N events from N(mu_true, sigma^2) and histogram them.
  2. Minimise each of the four objective functions over mu to get mu_hat.
  3. Accumulate the four estimator distributions.

The right panel shows the four histograms overlaid, with the true value
and the theoretical Cramér-Rao std marked.  The left panel shows the
latest toy histogram and its four fitted curves, so the student can see
both the individual fit and the population behaviour simultaneously.

Shared maths (expected counts, Q² definitions, NLL, sigma_mu) are
re-implemented here identically to least_squares_histogram.py so this
file is self-contained.

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_SIGMA   = 1.0
TRUE_MU      = 0.0
X_MIN, X_MAX = -4.0, 4.0
N_SCAN       = 300          # points for profile scan (latest toy display only)


# ---------------------------------------------------------------------------
# Model & Q² definitions  (self-contained copy)
# ---------------------------------------------------------------------------

def _expected_counts(mu, sigma, N, bin_edges):
    cdf_hi = norm.cdf(bin_edges[1:],  mu, sigma)
    cdf_lo = norm.cdf(bin_edges[:-1], mu, sigma)
    return N * (cdf_hi - cdf_lo)

def _chi2_neyman(n, mu):
    mask = n > 0
    return float(np.sum((n[mask] - mu[mask])**2 / n[mask]))

def _chi2_pearson(n, mu):
    mask = mu > 0
    return float(np.sum((n[mask] - mu[mask])**2 / mu[mask]))

def _chi2_binomial(n, mu, N):
    p    = mu / N
    mask = (p > 0) & (p < 1)
    return float(np.sum((n[mask] - mu[mask])**2 / (N * p[mask] * (1 - p[mask]))))

def _nll(n, mu):
    mask = mu > 0
    return float(-2.0 * np.sum(n[mask] * np.log(mu[mask]) - mu[mask]))

def _theoretical_sigma_mu(sigma, N, bin_edges):
    mu  = TRUE_MU
    phi = _expected_counts(mu, sigma, N, bin_edges) / N
    dm  = sigma * 1e-4
    phi_p = _expected_counts(mu + dm, sigma, N, bin_edges) / N
    phi_m = _expected_counts(mu - dm, sigma, N, bin_edges) / N
    dphi  = (phi_p - phi_m) / (2 * dm)
    mask  = phi > 1e-10
    fisher = N * np.sum(dphi[mask]**2 / phi[mask])
    return float(1.0 / np.sqrt(fisher)) if fisher > 0 else sigma / np.sqrt(N)


# ---------------------------------------------------------------------------
# Single-toy fit: minimise each objective over mu
# ---------------------------------------------------------------------------

def _fit_one_toy(n, sigma, N, bin_edges, mu_bounds):
    """
    Returns (mu_N, mu_P, mu_B, mu_ML) — the four estimators for one toy.
    Uses bounded scalar minimisation; falls back to scan-argmin on failure.
    """
    lo, hi = mu_bounds

    def _minimise(fn):
        try:
            res = minimize_scalar(fn, bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-6})
            return float(res.x) if res.success else None
        except Exception:
            return None

    exp_fn   = lambda mu: _expected_counts(mu, sigma, N, bin_edges)
    mu_N  = _minimise(lambda mu: _chi2_neyman  (n, exp_fn(mu)))
    mu_P  = _minimise(lambda mu: _chi2_pearson (n, exp_fn(mu)))
    mu_B  = _minimise(lambda mu: _chi2_binomial(n, exp_fn(mu), N))
    mu_ML = _minimise(lambda mu: _nll          (n, exp_fn(mu)))

    # fallback: coarse scan
    mu_grid = np.linspace(lo, hi, N_SCAN)
    for i, (val, fn) in enumerate([
        (mu_N,  lambda mu: _chi2_neyman  (n, exp_fn(mu))),
        (mu_P,  lambda mu: _chi2_pearson (n, exp_fn(mu))),
        (mu_B,  lambda mu: _chi2_binomial(n, exp_fn(mu), N)),
        (mu_ML, lambda mu: _nll          (n, exp_fn(mu))),
    ]):
        if val is None:
            vals = np.array([fn(mu) for mu in mu_grid])
            [mu_N, mu_P, mu_B, mu_ML][i]  # reference — not used below
            result = float(mu_grid[np.argmin(vals)])
            if   i == 0: mu_N  = result
            elif i == 1: mu_P  = result
            elif i == 2: mu_B  = result
            else:        mu_ML = result

    return mu_N, mu_P, mu_B, mu_ML


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "lsht_rng" not in st.session_state:
        st.session_state.lsht_rng = np.random.default_rng(42)


def _run_toys(n_toys, N, n_bins, sigma, bin_edges, mu_bounds, rng):
    """Generate n_toys histograms and fit each one. Returns dict of lists."""
    results = {"N": [], "P": [], "B": [], "ML": [], "last_n": None}
    for i in range(n_toys):
        xs = rng.normal(TRUE_MU, sigma, size=N)
        xs = xs[(xs >= X_MIN) & (xs < X_MAX)]   # drop under/overflow
        counts = np.histogram(xs, bins=bin_edges)[0].astype(float)
        mu_N, mu_P, mu_B, mu_ML = _fit_one_toy(
            counts, sigma, N, bin_edges, mu_bounds)
        results["N"].append(mu_N)
        results["P"].append(mu_P)
        results["B"].append(mu_B)
        results["ML"].append(mu_ML)
        if i == n_toys - 1:
            results["last_n"] = counts
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_histogram(n, mu_fits, sigma, N, bin_edges):
    """Latest toy: data bars + four fitted curves."""
    bw = bin_edges[1] - bin_edges[0]
    x_fine = np.linspace(X_MIN, X_MAX, 400)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # for lo, ni in zip(bin_edges[:-1], n):
    for lo, ni in zip(bin_edges[1:-1], n[1:-1]):   # skip first and last bins
        color = "#ef5350" if ni == 0 else "#4fc3f7"
        alpha = 0.4       if ni == 0 else 0.70
        ax.bar(lo, ni, width=bw, align="edge",
               color=color, alpha=alpha, edgecolor="#0e1117", linewidth=0.5)

    styles = [
        ("N",  "#ff7043", "-",  "Neyman"),
        ("P",  "#4fc3f7", "-",  "Pearson"),
        ("B",  "#aed581", "--", "Binomial"),
        ("ML", "#ce93d8", "-.", "ML"),
    ]
    for key, col, ls, label in styles:
        mu_h = mu_fits[key]
        if mu_h is not None:
            ax.plot(x_fine, norm.pdf(x_fine, mu_h, sigma) * N * bw,
                    color=col, lw=1.6, ls=ls,
                    label=fr"{label} $\hat\mu$={mu_h:.3f}")

    ax.plot(x_fine, norm.pdf(x_fine, TRUE_MU, sigma) * N * bw,
            color="white", lw=1.2, ls=":", alpha=0.5,
            label=fr"true $\mu$={TRUE_MU}")

    ax.bar(0, 0, color="#ef5350", alpha=0.5,
           label="empty bin\n(Neyman undef.)")

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("$x$", color="white")
    ax.set_ylabel("counts", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.0, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper right")
    fig.tight_layout()
    return fig


def _plot_one_estimator(vals, label, color, x_range, sigma_th, n_toys):
    """
    One panel for a single estimator: histogram + true value + CR band.
    vals: array of hat-mu values from all toys.
    """
    fig, ax = plt.subplots(figsize=(2.6, 2.8))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    if len(vals) > 1:
        n_bins_hist = max(8, min(60, n_toys // 5)//3)
        ax.hist(vals, bins=n_bins_hist, range=x_range,
                color=color, alpha=0.75, density=True,
                edgecolor="#0e1117", linewidth=0.4)

    # True value
    ax.axvline(TRUE_MU, color="white", lw=1.4, ls=":")

    # Cramér-Rao ±1σ band
    ax.axvspan(TRUE_MU - sigma_th, TRUE_MU + sigma_th,
               color="white", alpha=0.08)
    ax.axvline(TRUE_MU - sigma_th, color="white", lw=0.8, ls="--", alpha=0.4)
    ax.axvline(TRUE_MU + sigma_th, color="white", lw=0.8, ls="--", alpha=0.4)

    if len(vals) > 1:
        mean_str = fr"$\bar\mu$={vals.mean():.3f}"
        std_str  = fr"std={vals.std(ddof=1):.3f}"
        ax.set_title(f"{label}\n{mean_str}   {std_str}",
                     color="white", fontsize=8, pad=3)
    else:
        ax.set_title(label, color="white", fontsize=8, pad=3)

    ax.set_xlim(x_range)
    ax.set_xlabel("$\\hat{\\mu}$", color="white", fontsize=8)
    ax.set_ylabel("density",       color="white", fontsize=8)
    ax.tick_params(colors="white", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    fig.tight_layout(pad=0.6)
    return fig


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render():
    _init_state()

    st.title ("Histogram fit: toys")

    col_ctrl, col_hist = st.columns([3, 2])

    with col_ctrl:
        st.markdown("**Model:** Gaussian in a histogram")
        N = st.select_slider(
            "Total events $N$",
            options=[20, 50, 100, 200, 500, 1000, 5000],
            value=100, key="lsht_N",
        )
        n_bins = st.slider(
            "Number of bins", 5, 50, 20, 1, key="lsht_nbins"
        )
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 50, 100, 500, 1000],
            value=100, key="lsht_ntoys",
        )
        sigma   = TRUE_SIGMA
        true_mu = TRUE_MU

        # st.markdown(
        #     fr"$\mu$ = {true_mu} (fixed)"
        #     fr"<br>$\sigma$ = {sigma} (fixed)"
        #     fr"<br>range [{X_MIN}, {X_MAX}]",
        #     unsafe_allow_html=True,
        # )
        # st.markdown("")
        add_btn   = st.button("▶ Add toys",  use_container_width=True,
                              key="lsht_add")
        reset_btn = st.button("↺ Reset",     use_container_width=True,
                              key="lsht_reset")

    # Derived quantities (model-only, don't depend on data)
    bin_edges = np.linspace(X_MIN, X_MAX, n_bins + 1)
    sigma_th  = _theoretical_sigma_mu(sigma, N, bin_edges)
    half      = 2.5 * sigma_th
    x_range   = (true_mu - half, true_mu + half)
    # mu_bounds = x_range   # search range for minimiser
    mu_bounds = (true_mu - 5 * sigma_th, true_mu + 5 * sigma_th)  # wider than x_range

    # State key: accumulation is per (N, n_bins) combination
    state_key = f"lsht_est_{N}_{n_bins}"

    if reset_btn or state_key not in st.session_state:
        if reset_btn:
            st.session_state.lsht_rng = np.random.default_rng(42)
        # Seed with one toy so there's always something to display
        init = _run_toys(1, N, n_bins, sigma, bin_edges, mu_bounds,
                         st.session_state.lsht_rng)
        st.session_state[state_key] = init
        # Clear stale state from other (N, n_bins) combinations
        for k in list(st.session_state.keys()):
            if k.startswith("lsht_est_") and k != state_key:
                del st.session_state[k]

    if add_btn:
        new = _run_toys(n_toys_add, N, n_bins, sigma, bin_edges, mu_bounds,
                        st.session_state.lsht_rng)
        acc = st.session_state[state_key]
        for key in ("N", "P", "B", "ML"):
            acc[key].extend(new[key])
        acc["last_n"] = new["last_n"]
        st.session_state[state_key] = acc

    est = st.session_state[state_key]
    last_n = est["last_n"]
    n_total = len(est["N"])

    # Latest fits (for the histogram panel)
    mu_fits = {}
    for key in ("N", "P", "B", "ML"):
        vals = est[key]
        mu_fits[key] = vals[-1] if vals else None

    # ── Top row: histogram ────────────────────────────────────────────────────
    with col_hist:
        st.markdown("#### Latest toy fit")
        fig_hist = _plot_histogram(last_n, mu_fits, sigma, N, bin_edges)
        st.pyplot(fig_hist, use_container_width=True)
        plt.close(fig_hist)


    # ── Bottom row: one panel per estimator ───────────────────────────────────
    st.header(f"Estimator distributions")
    # st.markdown(
    #     f"#### Estimator distributions &nbsp; "
    #     f"<span style='color:#aaa; font-size:0.85em'>"
    #     f"{n_total} toys &nbsp;|&nbsp; "
    #     fr"Cramér-Rao $\sigma_\mu$ = {sigma_th:.4f} (white band)"
    #     f"</span>",
    #     unsafe_allow_html=True,
    # )
    styles = [
        ("N",  "#ff7043", "Neyman"),
        ("P",  "#4fc3f7", "Pearson"),
        ("B",  "#aed581", "Binomial"),
        ("ML", "#ce93d8", "ML"),
    ]
    bot_cols = st.columns(4)
    for col, (key, color, label) in zip(bot_cols, styles):
        vals = np.array([v for v in est[key] if v is not None])
        with col:
            st.header (label)
            fig_e = _plot_one_estimator(
                vals, label, color, x_range, sigma_th, n_total)
            st.pyplot(fig_e, use_container_width=True)
            plt.close(fig_e)
            st.markdown(fr"mean={vals.mean():.4f}, std={vals.std(ddof=1):.4f}")


    # # ── Annotation ───────────────────────────────────────────────────────────
    # lines = []
    # for key, label, _, __ in [(s[0], s[2], None, None) for s in styles]:
    #     vals = np.array([v for v in est[key] if v is not None])
    #     if len(vals) > 1:
    #         lines.append(
    #             fr"mean={vals.mean():.4f}, std={vals.std(ddof=1):.4f}"
    #         )
    # st.markdown(" &nbsp;|&nbsp; ".join(lines), unsafe_allow_html=True)
