"""
Q² distribution for correct vs wrong model: parabola vs line or cubic.

True model:  y = a*x^2 + b*x + c  (parabola)
Comparison:  user chooses via dropdown — line (underfitting) or cubic (overfitting)

For each toy:
  1. Generate y_i = true_model(x_i) + epsilon_i
  2. Fit with PARABOLA (correct, ndf = N-3)
  3. Fit with the chosen alternative model

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_A =  0.8
TRUE_B = -0.5
TRUE_C =  2.0
X_MIN  = -2.0
X_MAX  =  2.0

# Alternative model definitions: (label, degree, n_params, color, linestyle)
ALT_MODELS = {
    "Line  (2 params)":  (1, 2, "#ff7043", "--"),
    "Cubic (4 params)":  (3, 4, "#ce93d8", "-."),
}


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def _x_fixed(n_pts):
    return np.linspace(X_MIN, X_MAX, n_pts)


def _true_y(x):
    return TRUE_A * x**2 + TRUE_B * x + TRUE_C


def _generate_toy(n_pts, sigma, rng):
    x = _x_fixed(n_pts)
    y = _true_y(x) + rng.normal(0.0, sigma, size=n_pts)
    return x, y


def _fit_poly(x, y, sigma, degree):
    """OLS polynomial fit of given degree. Returns (theta, y_hat, Q2)."""
    X = np.column_stack([x**d for d in range(degree, -1, -1)])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ theta
    q2 = float(np.sum((y - y_hat)**2) / sigma**2)
    return theta, y_hat, q2


def _eval_poly(theta, degree, x_fine):
    X = np.column_stack([x_fine**d for d in range(degree, -1, -1)])
    return X @ theta


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "mcmp_rng" not in st.session_state:
        st.session_state.mcmp_rng = np.random.default_rng(42)


def _run_toys(n_toys, n_pts, sigma, alt_degree, rng):
    q2_par, q2_alt = [], []
    last = {}
    for i in range(n_toys):
        x, y = _generate_toy(n_pts, sigma, rng)
        theta_par, y_par, q2p = _fit_poly(x, y, sigma, 2)
        theta_alt, y_alt, q2a = _fit_poly(x, y, sigma, alt_degree)
        q2_par.append(q2p)
        q2_alt.append(q2a)
        if i == n_toys - 1:
            last = {"x": x, "y": y,
                    "theta_par": theta_par, "q2p": q2p,
                    "theta_alt": theta_alt, "q2a": q2a}
    return q2_par, q2_alt, last


def _add_toys(n_toys, n_pts, sigma, alt_degree):
    q2_par, q2_alt, last = _run_toys(
        n_toys, n_pts, sigma, alt_degree, st.session_state.mcmp_rng)
    st.session_state.mcmp_q2_par.extend(q2_par)
    st.session_state.mcmp_q2_alt.extend(q2_alt)
    st.session_state.mcmp_last = last


def _reset(n_pts, sigma, alt_degree):
    st.session_state.mcmp_rng = np.random.default_rng(42)
    q2_par, q2_alt, last = _run_toys(
        1, n_pts, sigma, alt_degree, st.session_state.mcmp_rng)
    st.session_state.mcmp_q2_par = q2_par
    st.session_state.mcmp_q2_alt = q2_alt
    st.session_state.mcmp_last   = last


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_fit(last, sigma, alt_degree, alt_label, alt_color, alt_ls):
    x         = last["x"]
    y         = last["y"]
    theta_par = last["theta_par"]
    theta_alt = last["theta_alt"]
    q2p       = last["q2p"]
    q2a       = last["q2a"]

    x_fine = np.linspace(X_MIN, X_MAX, 300)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.plot(x_fine, _true_y(x_fine),
            color="white", lw=1.2, ls=":", alpha=0.5, label="true parabola")
    ax.plot(x_fine, _eval_poly(theta_par, 2, x_fine),
            color="#4fc3f7", lw=2,
            label=fr"parabola fit  $Q^2$={q2p:.2f}")
    ax.plot(x_fine, _eval_poly(theta_alt, alt_degree, x_fine),
            color=alt_color, lw=2, ls=alt_ls,
            label=fr"{alt_label}  $Q^2$={q2a:.2f}")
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


def _plot_q2_dist(q2_par, q2_alt, ndf_par, ndf_alt,
                  alt_label, alt_color, alt_ls):
    n_toys  = len(q2_par)
    q2_par  = np.array(q2_par)
    q2_alt  = np.array(q2_alt)

    x_max = max(chi2_dist.ppf(0.9, max(ndf_par, ndf_alt)) * 2.0,
                float(np.percentile(q2_alt, 99)) * 1.05)
    x_max = min(x_max, chi2_dist.ppf(0.999, max(ndf_par, ndf_alt)) * 4)
    x_vals = np.linspace(0, x_max, 400)
    n_bins_hist = max(10, min(60, n_toys // 5))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.hist(q2_par, bins=n_bins_hist, range=(0, x_max),
            density=True, color="#4fc3f7", alpha=0.5,
            label=fr"parabola  (ndf={ndf_par})")
    ax.hist(q2_alt, bins=n_bins_hist, range=(0, x_max),
            density=True, color=alt_color, alpha=0.5,
            label=fr"{alt_label}  (ndf={ndf_alt})")

    ax.plot(x_vals, chi2_dist.pdf(x_vals, ndf_par),
            color="#4fc3f7", lw=2,
            label=fr"$\chi^2$({ndf_par}) — correct")
    ax.plot(x_vals, chi2_dist.pdf(x_vals, ndf_alt),
            color=alt_color, lw=2, ls=alt_ls,
            label=fr"$\chi^2$({ndf_alt}) — wrong model ref.")

    ymax = ax.get_ylim()[1]
    ax.plot(q2_par[-1], ymax * 0.04, "v", color="#4fc3f7", ms=8, zorder=5)
    ax.plot(q2_alt[-1], ymax * 0.04, "v", color=alt_color,  ms=8, zorder=5)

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
            # fr"**True model:** $y = ax^2 + bx + c$"
            # fr"<br>$a$={TRUE_A}, $b$={TRUE_B}, $c$={TRUE_C}"
            # fr"<br>$x \in [{X_MIN}, {X_MAX}]$",
            unsafe_allow_html=True,
        )
        st.markdown("")
        alt_choice = st.selectbox(
            "Alternative model",
            options=list(ALT_MODELS.keys()),
            key="mcmp_alt",
        )
        n_pts = st.slider(
            "Points per toy", 5, 20, 7, 1, key="mcmp_npts"
        )
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 100, 500, 1000],
            value=100, key="mcmp_ntoys",
        )
        st.markdown("")
        add_btn   = st.button("▶ Add toys", use_container_width=True,
                              key="mcmp_add")
        reset_btn = st.button("↺ Reset",    use_container_width=True,
                              key="mcmp_reset")

    sigma = 1.0   # cancels in Q², kept only for toy generation
    alt_degree, alt_nparams, alt_color, alt_ls = ALT_MODELS[alt_choice]
    # Short label for plots (strip the parenthetical)
    alt_label = alt_choice.split("(")[0].strip()
    ndf_par   = max(n_pts - 3, 1)
    ndf_alt   = max(n_pts - alt_nparams, 1)

    params_last = (n_pts, alt_choice)
    if reset_btn or "mcmp_q2_par" not in st.session_state \
            or st.session_state.get("mcmp_params_last") != params_last:
        if reset_btn:
            st.session_state.mcmp_rng = np.random.default_rng(42)
        _reset(n_pts, sigma, alt_degree)
        st.session_state.mcmp_params_last = params_last

    if add_btn:
        _add_toys(n_toys_add, n_pts, sigma, alt_degree)

    last   = st.session_state.mcmp_last
    q2_par = st.session_state.mcmp_q2_par
    q2_alt = st.session_state.mcmp_q2_alt

    with col_fit:
        st.markdown("#### Latest toy fit")
        fig_fit = _plot_fit(last, sigma, alt_degree,
                            alt_label, alt_color, alt_ls)
        st.pyplot(fig_fit, use_container_width=True)
        plt.close(fig_fit)

    with col_q2:
        st.markdown(r"#### $Q^2$ distributions")
        fig_q2 = _plot_q2_dist(q2_par, q2_alt, ndf_par, ndf_alt,
                                alt_label, alt_color, alt_ls)
        st.pyplot(fig_q2, use_container_width=True)
        plt.close(fig_q2)

    # # ── Annotation ───────────────────────────────────────────────────────────
    # q2_par_arr = np.array(q2_par)
    # q2_alt_arr = np.array(q2_alt)
    # st.markdown(
    #     fr"**Parabola:** mean $Q^2$ = {q2_par_arr.mean():.3f} "
    #     fr"(expected {ndf_par}),  "
    #     fr"std = {q2_par_arr.std(ddof=1):.3f} "
    #     fr"(expected {np.sqrt(2*ndf_par):.3f})"
    #     fr" &nbsp;|&nbsp; "
    #     fr"**{alt_label}:** mean $Q^2$ = {q2_alt_arr.mean():.3f} "
    #     fr"(χ²({ndf_alt}) would give {ndf_alt}),  "
    #     fr"std = {q2_alt_arr.std(ddof=1):.3f}",
    #     unsafe_allow_html=True,
    # )
