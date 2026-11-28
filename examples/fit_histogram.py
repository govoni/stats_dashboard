"""
Least-squares fit of a histogram: Neyman vs Pearson vs Binomial χ².

True model: Gaussian signal  f(x; mu, sigma) = N * Gauss(x; mu, sigma)
            spread over a fixed number of bins.

We scan the parameter mu (the mean) and plot all three chi-squared
profiles as a function of mu, keeping sigma and N fixed.

Definitions
-----------
Let n_i  = observed count in bin i  (the data)
    mu_i = N * integral of model over bin i  (the expectation)
    N    = total number of events
    p_i  = mu_i / N  (bin probability)

Neyman chi2:   sum_i  (n_i - mu_i)^2 / n_i
               -- denominator uses OBSERVED count
               -- undefined when n_i = 0  (bin excluded from sum)
               -- biased: underestimates chi2 near minimum because
                  empty-ish bins with large residuals are down-weighted

Pearson chi2:  sum_i  (n_i - mu_i)^2 / mu_i
               -- denominator uses EXPECTED count from model
               -- undefined when mu_i = 0  (bin excluded)
               -- well-defined for empty observed bins
               -- less biased than Neyman

Binomial chi2: sum_i  (n_i - mu_i)^2 / (N * p_i * (1 - p_i))
               -- exact variance of a binomial count
               -- always well-defined (p_i > 0 for all bins in range)
               -- slightly wider denominator than Pearson for mu_i << N

All three converge to the same value as N -> infinity and as
the bin counts become large.

Layout
------
Left column  : controls (slider for N, slider for true mu, new toy button)
Middle column: histogram of the toy data with the model at the scan minimum
Right column : the three chi2 profiles as a function of scanned mu

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_SIGMA   = 1.0
TRUE_MU      = 0.0
X_MIN, X_MAX = -4.0, 4.0
# BIN_EDGES / BIN_CENTRES / BIN_WIDTH are computed at runtime from the slider

# Scan range for mu — set adaptively from the Pearson profile (see below)
MU_SCAN_HALF_INIT = 2.0     # first coarse pass to locate the minimum
N_SCAN            = 400


# ---------------------------------------------------------------------------
# Model: expected bin counts
# ---------------------------------------------------------------------------

def _expected_counts(mu: float, sigma: float, N: int,
                     bin_edges: np.ndarray) -> np.ndarray:
    """mu_i = N * [Phi((edge_hi - mu)/sigma) - Phi((edge_lo - mu)/sigma)]"""
    cdf_hi = norm.cdf(bin_edges[1:],  mu, sigma)
    cdf_lo = norm.cdf(bin_edges[:-1], mu, sigma)
    return N * (cdf_hi - cdf_lo)


# ---------------------------------------------------------------------------
# Chi-squared functions
# ---------------------------------------------------------------------------

def _chi2_neyman(n: np.ndarray, mu: np.ndarray) -> float:
    """
    Neyman: (n_i - mu_i)^2 / n_i
    Bins with n_i == 0 are excluded (undefined).
    """
    mask = n > 0
    return float(np.sum((n[mask] - mu[mask])**2 / n[mask]))


def _chi2_pearson(n: np.ndarray, mu: np.ndarray) -> float:
    """
    Pearson: (n_i - mu_i)^2 / mu_i
    Bins with mu_i == 0 are excluded (undefined — model gives zero probability).
    """
    mask = mu > 0
    return float(np.sum((n[mask] - mu[mask])**2 / mu[mask]))


def _chi2_binomial(n: np.ndarray, mu: np.ndarray, N: int) -> float:
    """
    Binomial: (n_i - mu_i)^2 / (N * p_i * (1 - p_i))
    p_i = mu_i / N.  Always defined for p_i in (0, 1).
    """
    p = mu / N
    mask = (p > 0) & (p < 1)
    var  = N * p[mask] * (1 - p[mask])
    return float(np.sum((n[mask] - mu[mask])**2 / var))


def _nll_binned_poisson(n: np.ndarray, mu: np.ndarray) -> float:
    """
    Binned Poisson log-likelihood:
        ln L = sum_i [ n_i * ln(mu_i) - mu_i ]   (dropping ln(n_i!) constant)

    Returns -2 * ln L so the profile can be compared directly to the Q²
    definitions (same scale, same Δ=1 rule at the minimum).
    Bins with mu_i == 0 are excluded (undefined log); bins with n_i == 0
    contribute 0 * ln(mu_i) = 0, so they are automatically well-defined
    as long as mu_i > 0.
    """
    mask = mu > 0
    return float(-2.0 * np.sum(
        n[mask] * np.log(mu[mask]) - mu[mask]
    ))


def _theoretical_sigma_mu(sigma: float, N: int,
                          bin_edges: np.ndarray) -> float:
    """
    Theoretical 1-sigma uncertainty on the fitted mean from a Gaussian
    histogram fit, derived from the Fisher information of the Pearson Q².

    For a Gaussian model the Cramér-Rao bound gives:
        sigma_mu = sigma / sqrt(N_eff)
    where N_eff = N * sum_i [ (dphi_i/dmu)^2 / phi_i ]^{-1}  (Fisher info).

    Here phi_i = integral of Gauss over bin i.  We evaluate this numerically
    at the true mu so the result depends only on the model, not on the data.
    This is used to set a FIXED x-axis range = ±2.5 * sigma_mu across all toys.
    """
    mu = TRUE_MU
    phi = _expected_counts(mu, sigma, N, bin_edges) / N   # bin probabilities
    # derivative d(phi_i)/d(mu) via finite difference
    dm   = sigma * 1e-4
    phi_p = _expected_counts(mu + dm, sigma, N, bin_edges) / N
    phi_m = _expected_counts(mu - dm, sigma, N, bin_edges) / N
    dphi  = (phi_p - phi_m) / (2 * dm)
    # Fisher information for mu (Pearson approximation)
    mask = phi > 1e-10
    fisher = N * np.sum(dphi[mask]**2 / phi[mask])
    if fisher <= 0:
        return sigma / np.sqrt(max(N, 1))
    return float(1.0 / np.sqrt(fisher))


def _sigma_from_profile(mu_vals: np.ndarray, q2: np.ndarray) -> float:
    """
    Estimate the 1-sigma half-width from a Q² profile by finding where
    ΔQ² = Q²(mu) - Q²_min = 1 on each side of the minimum.
    Falls back to a fraction of the scan range if the crossings are not found.
    """
    min_idx = int(q2.argmin())
    q2_min  = q2[min_idx]
    mu_hat  = mu_vals[min_idx]
    target  = q2_min + 1.0

    # left crossing: search to the left of minimum
    sigma_lo = None
    for i in range(min_idx, 0, -1):
        if q2[i - 1] >= target:
            # linear interpolation
            frac = (target - q2[i]) / (q2[i - 1] - q2[i])
            sigma_lo = mu_hat - (mu_vals[i] - frac * (mu_vals[i] - mu_vals[i - 1]))
            break

    # right crossing
    sigma_hi = None
    for i in range(min_idx, len(q2) - 1):
        if q2[i + 1] >= target:
            frac = (target - q2[i]) / (q2[i + 1] - q2[i])
            sigma_hi = (mu_vals[i] + frac * (mu_vals[i + 1] - mu_vals[i])) - mu_hat
            break

    # use the larger of the two half-widths (asymmetric profiles)
    halves = [v for v in [sigma_lo, sigma_hi] if v is not None and v > 0]
    if halves:
        return float(max(halves))
    # fallback: 20% of scan range
    return float((mu_vals[-1] - mu_vals[0]) * 0.20)


def _scan_profiles(n: np.ndarray, true_mu: float, sigma: float, N: int,
                   bin_edges: np.ndarray, x_range: tuple):
    """
    Scan Q² profiles over x_range (the fixed plot axis), plus a small
    margin so curves reach the edges cleanly.
    Returns (mu_vals, q2_N, q2_P, q2_B).
    """
    margin  = (x_range[1] - x_range[0]) * 0.05
    mu_vals = np.linspace(x_range[0] - margin,
                          x_range[1] + margin, N_SCAN)
    q2_N, q2_P, q2_B, nll = [], [], [], []
    for mu in mu_vals:
        exp = _expected_counts(mu, sigma, N, bin_edges)
        q2_N.append(_chi2_neyman(n, exp))
        q2_P.append(_chi2_pearson(n, exp))
        q2_B.append(_chi2_binomial(n, exp, N))
        nll.append(_nll_binned_poisson(n, exp))

    return (mu_vals,
            np.array(q2_N), np.array(q2_P), np.array(q2_B),
            np.array(nll))


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _new_toy(true_mu: float, sigma: float, N: int, rng):
    return rng.choice(
        np.array([], dtype=float),  # placeholder; use proper sampling below
        size=0
    )


def _sample_histogram(true_mu: float, sigma: float, N: int,
                      bin_edges: np.ndarray, rng) -> np.ndarray:
    """Draw N events from the Gaussian and histogram them."""
    xs = rng.normal(true_mu, sigma, size=N)
    counts, _ = np.histogram(xs, bins=bin_edges)
    return counts.astype(float)


def _init_state():
    if "lsh_rng" not in st.session_state:
        st.session_state.lsh_rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_histogram(n: np.ndarray, mu_fit: float,
                    true_mu: float, sigma: float, N: int,
                    bin_edges: np.ndarray):
    """
    Histogram panel: data bars + model curve at mu_fit + true model.
    Bins with n_i = 0 are highlighted to show where Neyman is undefined.
    No error bars: the uncertainty is on the model, not the measurements.
    """
    bin_width   = bin_edges[1] - bin_edges[0]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Data bars — empty bins in red
    for lo, ni in zip(bin_edges[:-1], n):
        color = "#ef5350" if ni == 0 else "#4fc3f7"
        alpha = 0.4       if ni == 0 else 0.75
        ax.bar(lo, ni, width=bin_width, align="edge",
               color=color, alpha=alpha, edgecolor="#0e1117", linewidth=0.5)

    # Model curves (smooth)
    x_fine = np.linspace(X_MIN, X_MAX, 400)
    ax.plot(x_fine, norm.pdf(x_fine, mu_fit, sigma) * N * bin_width,
            color="#ff7043", lw=2, label=fr"fit $\hat\mu$ = {mu_fit:.3f}")
    ax.plot(x_fine, norm.pdf(x_fine, true_mu, sigma) * N * bin_width,
            color="#aed581", lw=1.5, ls="--",
            label=fr"true $\mu$ = {true_mu:.2f}")

    # Legend proxy for empty bins
    ax.bar(0, 0, color="#ef5350", alpha=0.6,
           label="empty bin ($n_i=0$,\nNeyman undef.)")

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("$x$", color="white")
    ax.set_ylabel("counts", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.5, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper right")
    fig.tight_layout()
    return fig


def _plot_profiles(mu_vals, q2_N, q2_P, q2_B, nll_prof, x_range: tuple):
    """
    Profile panel: ΔQ² for each least-squares definition and
    -2ΔlnL from the binned Poisson likelihood.

    All curves are shifted to their own minimum so they start at zero.
    The Δ=1 horizontal line marks the 1-sigma interval for all of them
    (by Wilks' theorem for -2ΔlnL, and by definition for ΔQ²).

    -2ΔlnL uses the binned Poisson log-likelihood:
        ln L(mu) = sum_i [ n_i * ln(mu_i) - mu_i ]
    It is always well-defined for mu_i > 0, even when n_i = 0.
    """
    min_N   = q2_N.min();    mu_N   = mu_vals[q2_N.argmin()]
    min_P   = q2_P.min();    mu_P   = mu_vals[q2_P.argmin()]
    min_B   = q2_B.min();    mu_B   = mu_vals[q2_B.argmin()]
    min_NLL = nll_prof.min();mu_ML  = mu_vals[nll_prof.argmin()]

    dq2_N   = q2_N    - min_N
    dq2_P   = q2_P    - min_P
    dq2_B   = q2_B    - min_B
    d2nll   = nll_prof - min_NLL   # already -2*lnL, so this is -2*ΔlnL

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.plot(mu_vals, dq2_N, color="#ff7043", lw=1.8,
            label=fr"Neyman $\hat\mu$={mu_N:.3f}")
    ax.plot(mu_vals, dq2_P, color="#4fc3f7", lw=1.8,
            label=fr"Pearson $\hat\mu$={mu_P:.3f}")
    ax.plot(mu_vals, dq2_B, color="#aed581", lw=1.8, ls="--",
            label=fr"Binomial $\hat\mu$={mu_B:.3f}")
    ax.plot(mu_vals, d2nll, color="#ce93d8", lw=2.5, ls="-.",
            label=fr"$-2\Delta\ln L$ $\hat\mu$={mu_ML:.3f}")

    # Δ = 1 line
    ax.axhline(1.0, color="#ffb74d", lw=1.2, ls=":",
               label=r"$\Delta = 1$  (1σ)")

    # True mu reference
    ax.axvline(TRUE_MU, color="#888", lw=0.8, ls=":", alpha=0.6)

    # Mark minima
    for mu_hat, col in [(mu_N,  "#ff7043"), (mu_P,  "#4fc3f7"),
                        (mu_B,  "#aed581"), (mu_ML, "#ce93d8")]:
        ax.axvline(mu_hat, color=col, lw=0.8, ls=":", alpha=0.4)

    ax.set_xlim(x_range)
    ax.set_ylim(0, 8.0)
    ax.set_xlabel("scanned $\\mu$", color="white")
    ax.set_ylabel("profile ($\\Delta Q^2$ or $-2\\Delta\\ln L$)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.0, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render():
    _init_state()

    st.title("Histogram fit")
    # ── Layout ───────────────────────────────────────────────────────────────
    col_ctrl, col_hist, col_prof = st.columns([1, 2, 2])

    with col_ctrl:
        st.markdown("**Model:** Gaussian in a histogram")
        N = st.select_slider(
            "Total events $N$",
            options=[20, 50, 100, 200, 500, 1000, 5000],
            value=100, key="lsh_N",
        )
        n_bins = st.slider(
            "Number of bins", 5, 50, 20, 1, key="lsh_nbins"
        )
        sigma   = TRUE_SIGMA
        true_mu = TRUE_MU

        # st.markdown(
        #     fr"$\mu$ = {true_mu} (fixed), $\sigma$ = {sigma} (fixed)"
        #     fr"<br>range [{X_MIN}, {X_MAX}]",
        #     unsafe_allow_html=True,
        # )
        # st.markdown("")
        new_toy = st.button("▶ New toy", use_container_width=True,
                            key="lsh_new")
        reset   = st.button("↺ Reset",   use_container_width=True,
                            key="lsh_reset")

    # Bin edges derived from slider — recomputed every render
    bin_edges = np.linspace(X_MIN, X_MAX, n_bins + 1)

    # Fixed x-axis range for the Q² profile: ±2.5 theoretical sigma_mu.
    # Cached by (N, n_bins) so it never changes between toys.
    range_key = f"lsh_xrange_{N}_{n_bins}"
    if range_key not in st.session_state:
        sig_mu = _theoretical_sigma_mu(TRUE_SIGMA, N, bin_edges)
        half   = 2.5 * sig_mu
        st.session_state[range_key] = (TRUE_MU - half, TRUE_MU + half)
    x_range = st.session_state[range_key]

    # Regenerate toy when N or n_bins changes
    state_key = f"lsh_counts_{N}_{n_bins}"
    if new_toy or reset or state_key not in st.session_state:
        if reset:
            st.session_state.lsh_rng = np.random.default_rng(42)
        counts = _sample_histogram(true_mu, sigma, N, bin_edges,
                                   st.session_state.lsh_rng)
        st.session_state[state_key] = counts
        for k in list(st.session_state.keys()):
            if k.startswith("lsh_counts_") and k != state_key:
                del st.session_state[k]

    n = st.session_state[state_key]

    # ── Compute profiles ─────────────────────────────────────────────────────
    mu_vals, q2_N, q2_P, q2_B, nll_prof = _scan_profiles(
        n, true_mu, sigma, N, bin_edges, x_range)
    mu_fit_P  = mu_vals[q2_P.argmin()]
    mu_fit_N  = mu_vals[q2_N.argmin()]
    mu_fit_B  = mu_vals[q2_B.argmin()]
    mu_fit_ML = mu_vals[nll_prof.argmin()]

    # ── Plots ─────────────────────────────────────────────────────────────────
    with col_hist:
        st.markdown("#### Histogram & model")
        fig_hist = _plot_histogram(n, mu_fit_P, true_mu, sigma, N, bin_edges)
        st.pyplot(fig_hist, use_container_width=True)
        plt.close(fig_hist)

    with col_prof:
        st.markdown("#### $\\Delta Q^2$ and $-2\\Delta\\ln L$ profiles")
        fig_prof = _plot_profiles(mu_vals, q2_N, q2_P, q2_B, nll_prof, x_range)
        st.pyplot(fig_prof, use_container_width=True)
        plt.close(fig_prof)

    # ── Annotation ───────────────────────────────────────────────────────────
    n_empty = int((n == 0).sum())
    n_small = int((n < 5).sum())
    min_N   = float(q2_N.min())
    min_P   = float(q2_P.min())
    min_B   = float(q2_B.min())
    ndf     = int((n > 0).sum()) - 1

    # st.markdown(
    #     fr"**Empty bins:** {n_empty} / {n_bins} &nbsp;(Neyman undefined there) &nbsp;|&nbsp; "
    #     fr"**Bins with $n_i < 5$:** {n_small} / {n_bins} &nbsp;(Gaussian approx. questionable)"
    #     "<br>"
    #     fr"**$Q^2_\min$ / $\hat\mu$:** &nbsp;"
    #     fr"Neyman = {min_N:.2f} / {mu_fit_N:.4f} &nbsp;|&nbsp; "
    #     fr"Pearson = {min_P:.2f} / {mu_fit_P:.4f} &nbsp;|&nbsp; "
    #     fr"Binomial = {min_B:.2f} / {mu_fit_B:.4f} &nbsp;|&nbsp; "
    #     fr"ML $\hat\mu$ = {mu_fit_ML:.4f} &nbsp;|&nbsp; "
    #     fr"true $\mu$ = {true_mu:.2f} &nbsp;|&nbsp; ndf ≈ {ndf}",
    #     unsafe_allow_html=True,
    # )
