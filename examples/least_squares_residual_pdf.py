"""
Effect of non-Gaussian residuals on the Q² distribution.

True model:  y = a*x^2 + b*x + c  (parabola, fitted correctly)
Noise:       four choices, all with the same sigma (zero mean, unit variance
             scaled to SIGMA_TRUE), so Q² uses the correct sigma in all cases.
             Only the SHAPE of the noise distribution changes.

Noise options:
  Gaussian  : the correct assumption -> Q² ~ chi2(ndf)  [reference]
  Uniform   : flat distribution on [-sqrt(3), sqrt(3)] * sigma, same variance
  Laplace   : double-exponential, heavier tails, same variance
  Bimodal   : 50/50 mixture of N(-mu0, s0^2) and N(+mu0, s0^2), same variance

For the Gaussian case Q² follows chi2(ndf) exactly.
For the others it generally does not, illustrating that the chi2 theorem
requires Gaussian residuals, not just correct sigma.

The left panel shows the latest toy: data, true curve, fitted curve,
plus a small inset showing the noise pdf used.
The right panel shows the Q² histogram vs chi2(ndf).

Layout rules: no title/back button, only implement render().
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import chi2 as chi2_dist, norm, laplace, uniform
import streamlit as st


# ---------------------------------------------------------------------------
# Fixed parameters
# ---------------------------------------------------------------------------
TRUE_A     =  0.8
TRUE_B     = -0.5
TRUE_C     =  2.0
SIGMA_TRUE =  1.0
X_MIN      = -2.0
X_MAX      =  2.0
N_PTS      =  7
NDF        =  N_PTS - 3


# ---------------------------------------------------------------------------
# Noise generators  — all zero-mean, std = SIGMA_TRUE
# ---------------------------------------------------------------------------

def _noise_gaussian(size, rng):
    return rng.normal(0.0, SIGMA_TRUE, size=size)


def _noise_uniform(size, rng):
    # Uniform on [-a, a]: std = a/sqrt(3)  =>  a = sqrt(3)*SIGMA_TRUE
    a = np.sqrt(3) * SIGMA_TRUE
    return rng.uniform(-a, a, size=size)


def _noise_laplace(size, rng):
    # Laplace(0, b): std = b*sqrt(2)  =>  b = SIGMA_TRUE/sqrt(2)
    b = SIGMA_TRUE / np.sqrt(2)
    return rng.laplace(0.0, b, size=size)


def _noise_bimodal(size, rng):
    # 50/50 mixture of N(-mu0, s0^2) and N(+mu0, s0^2)
    # variance = mu0^2 + s0^2 = SIGMA_TRUE^2
    # choose mu0 = 0.8*SIGMA_TRUE, s0 = 0.6*SIGMA_TRUE  (3-4-5 triangle)
    mu0 = 0.8 * SIGMA_TRUE
    s0  = 0.6 * SIGMA_TRUE
    signs = rng.choice([-1, 1], size=size)
    return signs * mu0 + rng.normal(0.0, s0, size=size)


NOISE_OPTIONS = {
    "Gaussian (correct)": (_noise_gaussian, "#4fc3f7", "normal"),
    "Uniform":            (_noise_uniform,  "#ff7043", "uniform"),
    "Laplace":            (_noise_laplace,  "#aed581", "laplace"),
    "Bimodal":            (_noise_bimodal,  "#ce93d8", "bimodal"),
}


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------

def _x_fixed():
    return np.linspace(X_MIN, X_MAX, N_PTS)


def _true_y(x):
    return TRUE_A * x**2 + TRUE_B * x + TRUE_C


def _generate_toy(noise_fn, rng):
    x = _x_fixed()
    y = _true_y(x) + noise_fn(N_PTS, rng)
    return x, y


def _fit_parabola(x, y):
    X = np.column_stack([x**2, x, np.ones_like(x)])
    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ theta
    q2 = float(np.sum((y - y_hat)**2) / SIGMA_TRUE**2)
    return theta, y_hat, q2


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "lsrp_rng" not in st.session_state:
        st.session_state.lsrp_rng = np.random.default_rng(42)


def _run_toys(n_toys, noise_fn, rng):
    q2_vals = []
    last = {}
    for i in range(n_toys):
        x, y = _generate_toy(noise_fn, rng)
        theta, y_hat, q2 = _fit_parabola(x, y)
        q2_vals.append(q2)
        if i == n_toys - 1:
            last = {"x": x, "y": y, "theta": theta, "q2": q2}
    return q2_vals, last


def _reset(noise_fn):
    st.session_state.lsrp_rng = np.random.default_rng(42)
    q2_vals, last = _run_toys(1, noise_fn, st.session_state.lsrp_rng)
    st.session_state.lsrp_q2   = q2_vals
    st.session_state.lsrp_last = last


def _add_toys(n_toys, noise_fn):
    q2_vals, last = _run_toys(n_toys, noise_fn, st.session_state.lsrp_rng)
    st.session_state.lsrp_q2.extend(q2_vals)
    st.session_state.lsrp_last = last


# ---------------------------------------------------------------------------
# Noise pdf curves for the inset
# ---------------------------------------------------------------------------

def _noise_pdf_curve(noise_name, x_arr):
    """Return pdf values on x_arr for display in the inset."""
    if noise_name == "normal":
        return norm.pdf(x_arr, 0, SIGMA_TRUE)
    elif noise_name == "uniform":
        a = np.sqrt(3) * SIGMA_TRUE
        return uniform.pdf(x_arr, -a, 2 * a)
    elif noise_name == "laplace":
        b = SIGMA_TRUE / np.sqrt(2)
        return laplace.pdf(x_arr, 0, b)
    elif noise_name == "bimodal":
        mu0 = 0.8 * SIGMA_TRUE
        s0  = 0.6 * SIGMA_TRUE
        return 0.5 * (norm.pdf(x_arr, -mu0, s0) + norm.pdf(x_arr, mu0, s0))
    return np.zeros_like(x_arr)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_fit(last, color, noise_name):
    x     = last["x"]
    y     = last["y"]
    theta = last["theta"]
    q2    = last["q2"]

    x_fine = np.linspace(X_MIN, X_MAX, 300)
    y_fit  = theta[0]*x_fine**2 + theta[1]*x_fine + theta[2]

    fig = plt.figure(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")

    # Main axes
    ax = fig.add_axes([0.12, 0.12, 0.84, 0.72])
    ax.set_facecolor("#0e1117")

    ax.plot(x_fine, _true_y(x_fine),
            color="white", lw=1.2, ls=":", alpha=0.5, label="true parabola")
    ax.plot(x_fine, y_fit,
            color=color, lw=2, label=fr"fit  $Q^2$={q2:.2f}")
    ax.scatter(x, y, color="#aed581", s=40, zorder=5, label="data")

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("$x$", color="white")
    ax.set_ylabel("$y$", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7.5, facecolor="#1e2127", labelcolor="white",
              edgecolor="#444", loc="upper left")

    # Noise pdf inset (top-right corner)
    ax_in = fig.add_axes([0.63, 0.60, 0.30, 0.28])
    ax_in.set_facecolor("#1e2127")
    x_pdf = np.linspace(-3 * SIGMA_TRUE, 3 * SIGMA_TRUE, 300)
    # Reference Gaussian in grey
    ax_in.plot(x_pdf, norm.pdf(x_pdf, 0, SIGMA_TRUE),
               color="#888", lw=1.0, ls="--")
    # Actual noise pdf
    ax_in.plot(x_pdf, _noise_pdf_curve(noise_name, x_pdf),
               color=color, lw=1.5)
    ax_in.set_xlim(x_pdf[0], x_pdf[-1])
    ax_in.set_yticks([])
    ax_in.tick_params(colors="white", labelsize=6)
    ax_in.set_title("noise pdf", color="white", fontsize=6, pad=2)
    for spine in ax_in.spines.values():
        spine.set_edgecolor("#555")

    return fig


def _plot_q2_dist(q2_vals, color, label):
    n_toys = len(q2_vals)
    q2_arr = np.array(q2_vals)

    x_max = max(chi2_dist.ppf(0.9, NDF) * 2.5,
                float(np.percentile(q2_arr, 99)) * 1.1)
    x_max = min(x_max, chi2_dist.ppf(0.999, NDF) * 6)
    x_vals = np.linspace(0, x_max, 400)
    n_bins_hist = max(10, min(60, n_toys // 5))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    ax.hist(q2_arr, bins=n_bins_hist, range=(0, x_max),
            density=True, color=color, alpha=0.6,
            label=f"{label}")

    ax.plot(x_vals, chi2_dist.pdf(x_vals, NDF),
            color="white", lw=2,
            label=fr"$\chi^2$({NDF})  [Gaussian ref.]")
    ax.fill_between(x_vals, chi2_dist.pdf(x_vals, NDF),
                    color="white", alpha=0.05)

    ymax = ax.get_ylim()[1]
    ax.plot(q2_arr[-1], ymax * 0.04, "v",
            color=color, ms=9, zorder=5,
            label=fr"latest $Q^2$ = {q2_arr[-1]:.2f}")
    ax.axvline(q2_arr.mean(), color=color, lw=1.2, ls=":",
               label=fr"emp. mean = {q2_arr.mean():.2f}  (exp. {NDF})")
    ax.axvline(NDF, color="white", lw=1.0, ls="--", alpha=0.4)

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

    st.title ("Effect of different residual pdfs")

    col_ctrl, col_fit, col_q2 = st.columns([1, 2, 2])

    with col_ctrl:
        st.markdown(
            fr"**True model:**"
            fr"<br>$y = ax^2 + bx + c$",
            # fr"<br>$a$={TRUE_A}, $b$={TRUE_B}, $c$={TRUE_C}"
            # fr"<br>$\sigma$ = {SIGMA_TRUE} (fixed, known)"
            # fr"<br>$N$ = {N_PTS} pts,  ndf = {NDF}"
            # fr"<br>$x \in [{X_MIN}, {X_MAX}]$",
            unsafe_allow_html=True,
        )
        st.markdown("")
        noise_choice = st.selectbox(
            "Residual distribution",
            options=list(NOISE_OPTIONS.keys()),
            key="lsrp_noise",
        )
        st.markdown("")
        n_toys_add = st.select_slider(
            "Toys per click",
            options=[1, 10, 100, 500, 1000],
            value=100, key="lsrp_ntoys",
        )
        st.markdown("")
        add_btn   = st.button("▶ Add toys", use_container_width=True,
                              key="lsrp_add")
        reset_btn = st.button("↺ Reset",    use_container_width=True,
                              key="lsrp_reset")

    noise_fn, color, noise_name = NOISE_OPTIONS[noise_choice]

    if reset_btn or "lsrp_q2" not in st.session_state \
            or st.session_state.get("lsrp_noise_last") != noise_choice:
        if reset_btn:
            st.session_state.lsrp_rng = np.random.default_rng(42)
        _reset(noise_fn)
        st.session_state.lsrp_noise_last = noise_choice

    if add_btn:
        _add_toys(n_toys_add, noise_fn)

    last    = st.session_state.lsrp_last
    q2_vals = st.session_state.lsrp_q2
    q2_arr  = np.array(q2_vals)

    with col_fit:
        st.markdown("#### Latest toy fit")
        fig_fit = _plot_fit(last, color, noise_name)
        st.pyplot(fig_fit, use_container_width=True)
        plt.close(fig_fit)

    with col_q2:
        st.markdown(r"#### $Q^2$ distribution")
        fig_q2 = _plot_q2_dist(q2_vals, color, noise_choice)
        st.pyplot(fig_q2, use_container_width=True)
        plt.close(fig_q2)

    # # ── Annotation ───────────────────────────────────────────────────────────
    # st.markdown(
    #     fr"**{noise_choice}:** "
    #     fr"emp. mean = {q2_arr.mean():.3f} (exp. {NDF}) &nbsp;|&nbsp; "
    #     fr"emp. std = {q2_arr.std(ddof=1):.3f} (exp. {np.sqrt(2*NDF):.3f}) &nbsp;|&nbsp; "
    #     fr"All distributions have $\mu=0$, $\sigma={SIGMA_TRUE}$ — "
    #     fr"only the shape differs.",
    #     unsafe_allow_html=True,
    # )
