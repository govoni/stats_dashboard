"""
Q² distribution for correct vs wrong model: parabola vs line.

True model:  y = a*x^2 + b*x + c  (parabola)
Data:        N_PTS points at evenly spaced x values, with Gaussian noise sigma.

For each toy:
  1. Generate y_i = true_model(x_i) + epsilon_i,  epsilon_i ~ N(0, sigma^2)
  2. Fit with a PARABOLA (3 parameters) -> Q2_parabola = chi2_min(parabola)
  3. Fit with a LINE     (2 parameters) -> Q2_line     = chi2_min(line)

Expected distributions:
  Q2_parabola ~ chi2(N_PTS - 3)   [correct model, ndf = N_PTS - 3]
  Q2_line     ~ ??? (shifted right, NOT chi2(N_PTS - 2) because model is wrong)

The right panel shows the two Q² histograms overlaid with the theoretical
chi2 pdfs for N_PTS-3 and N_PTS-2 degrees of freedom, so the student can
see directly which one matches and which one doesn't.

The left panel shows the latest toy: data points, true parabola,
fitted parabola, and fitted line.

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_A =  0.8    # coefficient of x^2
TRUE_B = -0.5    # coefficient of x
TRUE_C =  2.0    # intercept
SIGMA  =  0.5    # noise std-dev (assumed known for Q² calculation)
X_MIN  = -2.0
X_MAX  =  2.0


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def _x_fixed(n_pts):
    return np.linspace(X_MIN, X_MAX, n_pts)


def _true_y(x):
    return TRUE_A * x**2 + TRUE_B * x + TRUE_C


def _generate_toy(n_pts, rng):
    x = _x_fixed(n_pts)
    y = _true_y(x) + rng.normal(0.0, SIGMA, size=n_pts)
    return x, y


def _fit_parabola(x, y):
    """OLS fit of y = a*x^2 + b*x + c. Returns (params, y_hat, Q2)."""
    X = np.column_stack([x**2, x, np.ones_like(x)])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ theta
    q2 = float(np.sum((y - y_hat)**2) / SIGMA**2)
    return theta, y_hat, q2


def _fit_line(x, y):
    """OLS fit of y = a*x + b. Returns (params, y_hat, Q2)."""
    X = np.column_stack([x, np.ones_like(x)])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ theta
    q2 = float(np.sum((y - y_hat)**2) / SIGMA**2)
    return theta, y_hat, q2


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "mcmp_rng" not in st.session_state:
        st.session_state.mcmp_rng = np.random.default_rng(42)


def _run_toys(n_toys, n_pts, rng):
    q2_par, q2_lin = [], []
    last = {}
    for i in range(n_toys):
        x, y = _generate_toy(n_pts, rng)
        _, y_par, q2p = _fit_parabola(x, y)
        _, y_lin, q2l = _fit_line(x, y)
        q2_par.append(q2p)
        q2_lin.append(q2l)
        if i == n_toys - 1:
            last = {"x": x, "y": y, "y_par": y_par, "y_lin": y_lin,
                    "q2p": q2p, "q2l": q2l}
    return q2_par, q2_lin, last


def _add_toys(n_toys, n_pts):
    q2_par, q2_lin, last = _run_toys(
        n_toys, n_pts, st.session_state.mcmp_rng)
    st.session_state.mcmp_q2_par.extend(q2_par)
    st.session_state.mcmp_q2_lin.extend(q2_lin)
    st.session_state.mcmp_last = last


def _reset(n_pts):
    st.session_state.mcmp_rng = np.random.default_rng(42)
    q2_par, q2_lin, last = _run_toys(1, n_pts, st.session_state.mcmp_rng)
    st.session_state.mcmp_q2_par = q2_par
    st.session_state.mcmp_q2_lin = q2_lin
    st.session_state.mcmp_last   = last


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_fit(last, n_pts):
    x     = last["x"]
    y     = last["y"]
    y_par = last["y_par"]
    y_lin = last["y_lin"]
    q2p   = last["q2p"]
    q2l   = last["q2l"]

    x_fine = np.linspace(X_MIN, X_MAX, 300)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # True model
    ax.plot(x_fine, _true_y(x_fine),
            color="white", lw=1.2, ls=":", alpha=0.5, label="true parabola")

    # Fitted parabola (re-evaluate on fine grid)
    theta_par, _, _ = _fit_parabola(x, y)
    ax.plot(x_fine,
            theta_par[0]*x_fine**2 + theta_par[1]*x_fine + theta_par[2],
            color="#4fc3f7", lw=2,
            label=fr"parabola fit  $Q^2$={q2p:.2f}")

    # Fitted line
    theta_lin, _, _ = _fit_line(x, y)
    ax.plot(x_fine, theta_lin[0]*x_fine + theta_lin[1],
            color="#ff7043", lw=2, ls="--",
            label=fr"line fit  $Q^2$={q2l:.2f}")

    # Data points
    ax.scatter(x, y, color="#aed581", s=40, zorder=5, label="data")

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


def _plot_q2_dist(q2_par, q2_lin, ndf_par, ndf_lin):
    n_toys = len(q2_par)
    q2_par = np.array(q2_par)
    q2_lin = np.array(q2_lin)

    # x range: cover both distributions
    x_max = max(chi2_dist.ppf(0.999, ndf_lin) * 1.5,
                float(q2_lin.max()) * 1.05)
    x_max = min(x_max, chi2_dist.ppf(0.999, ndf_lin) * 3)
    x_vals = np.linspace(0, x_max, 400)

    n_bins_hist = max(10, min(60, n_toys // 5))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    # Histograms
    ax.hist(q2_par, bins=n_bins_hist, range=(0, x_max),
            density=True, color="#4fc3f7", alpha=0.5,
            label=fr"parabola fit  (ndf={ndf_par})")
    ax.hist(q2_lin, bins=n_bins_hist, range=(0, x_max),
            density=True, color="#ff7043", alpha=0.5,
            label=fr"line fit  (ndf={ndf_lin}, wrong model)")

    # Theoretical chi2 pdfs
    ax.plot(x_vals, chi2_dist.pdf(x_vals, ndf_par),
            color="#4fc3f7", lw=2,
            label=fr"$\chi^2$({ndf_par}) — correct")
    ax.plot(x_vals, chi2_dist.pdf(x_vals, ndf_lin),
            color="#ff7043", lw=2, ls="--",
            label=fr"$\chi^2$({ndf_lin}) — wrong model ref.")

    # Latest toy markers
    ymax = ax.get_ylim()[1]
    ax.plot(q2_par[-1], ymax * 0.04, "v", color="#4fc3f7", ms=8, zorder=5)
    ax.plot(q2_lin[-1], ymax * 0.04, "v", color="#ff7043", ms=8, zorder=5)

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

    st.title ("Fit with different models")

    col_ctrl, col_fit, col_q2 = st.columns([1, 2, 2])

    with col_ctrl:
        st.markdown(
            fr"**True model:**"
            fr"<br> $y = ax^2 + bx + c$",
            # fr"<br>$a$={TRUE_A}, $b$={TRUE_B}, $c$={TRUE_C}"
            # fr"<br>$\sigma$={SIGMA} (known)"
            # fr"<br>$x \in [{X_MIN}, {X_MAX}]$",
            unsafe_allow_html=True,
        )
        st.markdown("")
        n_pts = st.slider(
            "Points per toy", 3, 20, 10, 1, key="mcmp_npts"
        )
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 100, 500, 1000],
            value=1, key="mcmp_ntoys",
        )
        st.markdown("")
        add_btn   = st.button("▶ Add toys", use_container_width=True,
                              key="mcmp_add")
        reset_btn = st.button("↺ Reset",    use_container_width=True,
                              key="mcmp_reset")

    # ndf
    ndf_par = max(n_pts - 3, 1)
    ndf_lin = max(n_pts - 2, 1)

    # State init / reset
    state_key = f"mcmp_{n_pts}"
    if reset_btn or "mcmp_q2_par" not in st.session_state \
            or f"mcmp_npts_last" not in st.session_state \
            or st.session_state.get("mcmp_npts_last") != n_pts:
        if reset_btn:
            st.session_state.mcmp_rng = np.random.default_rng(42)
        _reset(n_pts)
        st.session_state.mcmp_npts_last = n_pts

    if add_btn:
        _add_toys(n_toys_add, n_pts)

    last   = st.session_state.mcmp_last
    q2_par = st.session_state.mcmp_q2_par
    q2_lin = st.session_state.mcmp_q2_lin

    with col_fit:
        st.markdown("#### Latest toy fit")
        fig_fit = _plot_fit(last, n_pts)
        st.pyplot(fig_fit, use_container_width=True)
        plt.close(fig_fit)

    with col_q2:
        st.markdown(r"#### $Q^2$ distributions")
        fig_q2 = _plot_q2_dist(q2_par, q2_lin, ndf_par, ndf_lin)
        st.pyplot(fig_q2, use_container_width=True)
        plt.close(fig_q2)

    # ── Annotation ───────────────────────────────────────────────────────────
    # q2_par_arr = np.array(q2_par)
    # q2_lin_arr = np.array(q2_lin)
    # st.markdown(
    #     fr"**Parabola fit:** mean $Q^2$ = {q2_par_arr.mean():.3f} "
    #     fr"(expected {ndf_par}) &nbsp;|&nbsp; "
    #     fr"std = {q2_par_arr.std(ddof=1):.3f} "
    #     fr"(expected {np.sqrt(2*ndf_par):.3f})"
    #     fr" &nbsp;|&nbsp;&nbsp; "
    #     fr"**Line fit:** mean $Q^2$ = {q2_lin_arr.mean():.3f} "
    #     fr"(would expect {ndf_lin} if correct) &nbsp;|&nbsp; "
    #     fr"std = {q2_lin_arr.std(ddof=1):.3f}",
    #     unsafe_allow_html=True,
    # )
