"""
Effect of wrong sigma on the Q² distribution: parabolic fit.

True model:  y = a*x^2 + b*x + c
Noise:       epsilon_i ~ N(0, SIGMA_TRUE^2)   (fixed, not shown as a slider)

For each toy the parabola is fitted with OLS and Q² is computed as:
    Q² = sum_i (y_i - y_hat_i)^2 / sigma_calc^2

where sigma_calc is the sigma assumed in the Q² formula — tunable via slider.

If sigma_calc == SIGMA_TRUE:  Q² ~ chi2(N_PTS - 3)   [correct]
If sigma_calc  < SIGMA_TRUE:  Q² is inflated  -> distribution shifts RIGHT
If sigma_calc  > SIGMA_TRUE:  Q² is deflated  -> distribution shifts LEFT

The left panel shows:
  - data points with error bars of size sigma_calc  (the assumed uncertainty)
  - the true parabola
  - the fitted parabola
  - a shaded band of ±SIGMA_TRUE around the true curve  (the actual scatter)
  so the student can see directly whether the error bars match the scatter.

The right panel shows:
  - histogram of Q² values from all toys
  - theoretical chi2(N_PTS - 3) pdf
  - vertical line at the latest toy's Q²

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_A     =  0.8
TRUE_B     = -0.5
TRUE_C     =  2.0
SIGMA_TRUE =  1.0    # true noise — large enough to be clearly visible
X_MIN      = -2.0
X_MAX      =  2.0
N_PTS      =  7      # fixed number of points per toy


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def _x_fixed():
    return np.linspace(X_MIN, X_MAX, N_PTS)


def _true_y(x):
    return TRUE_A * x**2 + TRUE_B * x + TRUE_C


def _generate_toy(rng):
    x = _x_fixed()
    y = _true_y(x) + rng.normal(0.0, SIGMA_TRUE, size=N_PTS)
    return x, y


def _fit_parabola(x, y, sigma_calc):
    """OLS fit; Q² uses sigma_calc (may differ from SIGMA_TRUE)."""
    X = np.column_stack([x**2, x, np.ones_like(x)])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ theta
    q2 = float(np.sum((y - y_hat)**2) / sigma_calc**2)
    return theta, y_hat, q2


NDF = N_PTS - 3   # degrees of freedom for the parabola fit


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "lsse_rng" not in st.session_state:
        st.session_state.lsse_rng = np.random.default_rng(42)


def _run_toys(n_toys, sigma_calc, rng):
    q2_vals = []
    last = {}
    for i in range(n_toys):
        x, y = _generate_toy(rng)
        theta, y_hat, q2 = _fit_parabola(x, y, sigma_calc)
        q2_vals.append(q2)
        if i == n_toys - 1:
            last = {"x": x, "y": y, "theta": theta, "y_hat": y_hat, "q2": q2}
    return q2_vals, last


def _reset(sigma_calc):
    st.session_state.lsse_rng = np.random.default_rng(42)
    q2_vals, last = _run_toys(1, sigma_calc, st.session_state.lsse_rng)
    st.session_state.lsse_q2   = q2_vals
    st.session_state.lsse_last = last


def _add_toys(n_toys, sigma_calc):
    q2_vals, last = _run_toys(n_toys, sigma_calc, st.session_state.lsse_rng)
    st.session_state.lsse_q2.extend(q2_vals)
    st.session_state.lsse_last = last


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_fit(last, sigma_calc):
    x     = last["x"]
    y     = last["y"]
    theta = last["theta"]
    q2    = last["q2"]

    x_fine = np.linspace(X_MIN, X_MAX, 300)
    y_true_fine = _true_y(x_fine)
    y_fit_fine  = theta[0]*x_fine**2 + theta[1]*x_fine + theta[2]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # ±SIGMA_TRUE band around the true curve (actual scatter)
    ax.fill_between(x_fine,
                    y_true_fine - SIGMA_TRUE,
                    y_true_fine + SIGMA_TRUE,
                    color="#aed581", alpha=0.15,
                    label=fr"$\pm\sigma_{{true}}$ = {SIGMA_TRUE}")

    # True parabola
    ax.plot(x_fine, y_true_fine,
            color="#aed581", lw=1.5, ls="--", label="true parabola")

    # Fitted parabola
    ax.plot(x_fine, y_fit_fine,
            color="#4fc3f7", lw=2,
            label=fr"fit   $Q^2$ = {q2:.2f}")

    # Data points with error bars of size sigma_calc
    ax.errorbar(x, y, yerr=sigma_calc,
                fmt="o", color="#ff7043", ms=5,
                ecolor="#ff7043", elinewidth=1.5, capsize=4,
                label=fr"data  $\sigma_{{calc}}$ = {sigma_calc:.2f}",
                zorder=5)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("$x$", color="white")
    ax.set_ylabel("$y$", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.5, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper center")
    fig.tight_layout()
    return fig


def _plot_q2_dist(q2_vals, sigma_calc):
    n_toys  = len(q2_vals)
    q2_arr  = np.array(q2_vals)

    # x range: cover the chi2 pdf and the actual distribution
    x_max = max(chi2_dist.ppf(0.999, NDF) * 3.0, float(np.percentile(q2_arr, 99)) * 1.1)
    x_max = min(x_max, chi2_dist.ppf(0.999, NDF) * 6)
    x_vals = np.linspace(0, x_max, 400)

    n_bins_hist = max(10, min(60, n_toys // 5))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Histogram of Q² values
    color_hist = "#4fc3f7" if abs(sigma_calc - SIGMA_TRUE) < 0.05 else "#ff7043"
    ax.hist(q2_arr, bins=n_bins_hist, range=(0, x_max),
            density=True, color=color_hist, alpha=0.6,
            label=fr"toys  $\sigma_{{calc}}$={sigma_calc:.2f}")

    # Theoretical chi2(NDF) pdf
    ax.plot(x_vals, chi2_dist.pdf(x_vals, NDF),
            color="white", lw=2,
            label=fr"$\chi^2$({NDF})  [correct]")

    # Shade the chi2 pdf for reference
    ax.fill_between(x_vals, chi2_dist.pdf(x_vals, NDF),
                    color="white", alpha=0.05)

    # Latest toy marker
    ymax = ax.get_ylim()[1]
    ax.plot(q2_arr[-1], ymax * 0.04, "v",
            color=color_hist, ms=9, zorder=5,
            label=fr"latest $Q^2$ = {q2_arr[-1]:.2f}")

    # Empirical mean line
    ax.axvline(q2_arr.mean(), color=color_hist, lw=1.2, ls=":",
               label=fr"emp. mean = {q2_arr.mean():.2f}  (exp. {NDF})")

    # True mean = NDF
    ax.axvline(NDF, color="white", lw=1.0, ls="--", alpha=0.5,
               label=fr"expected mean = {NDF}")

    ax.set_xlim(0, x_max)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$Q^2$", color="white")
    ax.set_ylabel("density", color="white")
    ax.set_title(f"{n_toys} toys", color="white", fontsize=9, pad=4)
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

    st.title ("$Q^2$ with different sigmas")

    col_ctrl, col_fit, col_q2 = st.columns([1, 2, 2])

    with col_ctrl:
        st.markdown(
            fr"**True model:**"
            fr"<br>$y = ax^2 + bx + c$"
            # fr"<br>$a$={TRUE_A}, $b$={TRUE_B}, $c$={TRUE_C}"
            fr"<br>$\sigma_{{true}}$ = {SIGMA_TRUE}",
            # fr"<br>$N$ = {N_PTS} pts,  ndf = {NDF}"
            # fr"<br>$x \in [{X_MIN}, {X_MAX}]$",
            unsafe_allow_html=True,
        )
        st.markdown("")
        sigma_calc = st.select_slider(
            "$\\sigma$ used in $Q^2$",
            options=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0],
            value=1.0, key="lsse_sigma",
        )
        st.markdown("")
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 100, 500, 1000],
            value=100, key="lsse_ntoys",
        )
        st.markdown("")
        add_btn   = st.button("▶ Add toys", use_container_width=True,
                              key="lsse_add")
        reset_btn = st.button("↺ Reset",    use_container_width=True,
                              key="lsse_reset")

    # Reset when sigma_calc changes or on explicit reset
    if reset_btn or "lsse_q2" not in st.session_state \
            or st.session_state.get("lsse_sigma_last") != sigma_calc:
        if reset_btn:
            st.session_state.lsse_rng = np.random.default_rng(42)
        _reset(sigma_calc)
        st.session_state.lsse_sigma_last = sigma_calc

    if add_btn:
        _add_toys(n_toys_add, sigma_calc)

    last    = st.session_state.lsse_last
    q2_vals = st.session_state.lsse_q2
    n_total = len(q2_vals)
    q2_arr  = np.array(q2_vals)

    with col_fit:
        st.markdown("#### Latest toy fit")
        fig_fit = _plot_fit(last, sigma_calc)
        st.pyplot(fig_fit, use_container_width=True)
        plt.close(fig_fit)

    with col_q2:
        st.markdown(r"#### $Q^2$ distribution")
        fig_q2 = _plot_q2_dist(q2_vals, sigma_calc)
        st.pyplot(fig_q2, use_container_width=True)
        plt.close(fig_q2)

    # # ── Annotation ───────────────────────────────────────────────────────────
    # ratio = sigma_calc / SIGMA_TRUE
    # direction = "correct" if abs(ratio - 1) < 0.05 \
    #             else ("deflated (σ_calc > σ_true)" if ratio > 1
    #                   else "inflated (σ_calc < σ_true)")
    # st.markdown(
    #     fr"$\sigma_{{calc}}$ / $\sigma_{{true}}$ = {sigma_calc}/{SIGMA_TRUE} = {ratio:.2f}"
    #     fr" &nbsp;→&nbsp; $Q^2$ is **{direction}**"
    #     fr" &nbsp;|&nbsp; "
    #     fr"empirical mean = {q2_arr.mean():.3f}"
    #     fr" (expected {NDF},"
    #     fr" actual {NDF * ratio**(-2):.3f} $\times$ ndf / ratio²)"
    #     fr" &nbsp;|&nbsp; "
    #     fr"empirical std = {q2_arr.std(ddof=1):.3f}"
    #     fr" (expected {np.sqrt(2*NDF):.3f})",
    #     unsafe_allow_html=True,
    # )
