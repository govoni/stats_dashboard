"""
Registry of lectures and their examples.

This is the only file you edit to add content:
  - to add an example, write examples/your_example.py with a render()
    function (copy examples/_template.py to start), then add one entry
    to the relevant lecture's "examples" list below.
  - to add a lecture, add a new dict to LECTURES.

Each example entry is:
    {"id": "<unique-str>", "title": "<button label>", "render": <callable>}

"render" must be a zero-argument callable. For real examples this is
just the module's render function. For lectures you haven't built yet,
use `placeholder_for(title)` as a drop-in stand-in.
"""

import functools

from examples import dice_frequentist, uniform_sampling, uniform_sampling_2D, uniform_cumulative, non_uniform_sampling
from examples import mean_and_sigma, skewness_kurtosys, clt, mean_uncertainty, mean_uncertainty_2
from examples import histogram_sampler
from examples import change_of_variables, change_of_variables_MB
from examples import bivariate_pdf_mpl, gauss_2D, dependent_uncorrelated_2D
from examples import resonance_over_fluctuations
from examples import gaussian_mle_demo
from examples import radioactive_decay
from examples import exponential_likelihood_fit as exp_fit_ML
from examples import exponential_likelihood_many_fits as exp_fits_ML
from examples import least_squares_toys
from examples import least_squares_2par_toys
from examples import faulty_generalisation
from examples import least_squares_coverage
from examples import least_squares_chi2dist
from examples import least_squares_band
from examples import neyman_belt_poisson
from examples import neyman_belt_gaussian
from examples import neyman_belt_propgaussian
from examples import neyman_belt_all
from examples import histogram_fit
from examples import histogram_fit_toys
from examples import least_squares_model_comparison
from examples import least_squares_sigma_effect
from examples import least_squares_residual_pdf
from examples import least_squares_hist_goodness
from examples import z_t_residual

def placeholder_for(title):
    """Bind the generic placeholder module to a specific example title."""
    return functools.partial(placeholder.render, title=title)


LECTURES = [
    {
        "title": "Probability — foundations",
        "examples": [
            {"id": "dice_frequentist", 
             "title": "Rolling a die",
             "render": dice_frequentist.render},
            {"id": "uniform_sampling", 
             "title": "Uniform sampling — 1D",
             "render": uniform_sampling.render},
            {"id": "uniform_sampling_2D", 
             "title": "Uniform sampling — 2D",
             "render": uniform_sampling_2D.render},
            {"id": "uniform_cumulative", 
             "title": "Cumulative uniform sampling in 1D",
             "render": uniform_cumulative.render},
            {"id": "non_uniform_sampling", 
             "title": "Non-uniform sampling in 1D",
             "render": non_uniform_sampling.render},
        ],
    },
    {
        "title": "Probability — 1D continuous distributions",
        "examples": [
            {"id": "mean_and_sigma", 
             "title": "Mean and Sigma in 1D",
             "render": mean_and_sigma.render},
            {"id": "skewness_kurtosys", 
             "title": "Skewness and Kurtosis in 1D",
             "render": skewness_kurtosys.render},
            {"id": "clt", "title": "Central Limit Theorem",
             "render": clt.render},
            {"id": "mean_uncertainty", 
             "title": "Single Measure and Mean Uncertainty",
             "render": mean_uncertainty.render},
            {"id": "mean_uncertainty_2", 
             "title": "Single Measure and Mean Uncertainty V2",
             "render": mean_uncertainty_2.render},
            {"id": "change_of_variables", 
             "title": "1D change of variables",
             "render": change_of_variables.render},
            {"id": "change_of_variables_MB", 
             "title": "Maxwell-Boltzmann",
             "render": change_of_variables_MB.render},
            {"id": "radioactive_decay", 
             "title": "Radioactive decay",
             "render": radioactive_decay.render}, 
        ],
    },
    {
        "title": "Probability — 2D continuous distributions",
        "examples": [
            {"id": "bivariate_pdf_mpl", 
             "title": "2D distributions",
             "render": bivariate_pdf_mpl.render},
            {"id": "gauss_2D", 
             "title": "2D Gaussian",
             "render": gauss_2D.render},
             {"id": "dependent_uncorrelated_2D",
              "title": "Dependece and correlation",
              "render": dependent_uncorrelated_2D.render},
        ],
    },
    {
        "title": "Probability — discrete distributions",
        "examples": [
            {"id": "histogram_sampler", "title": 
             "Histogram bin distribution",
             "render": histogram_sampler.render},
            {"id": "resonance_over_fluctuations", 
             "title": "Resonance hunting",
             "render": resonance_over_fluctuations.render},
            {"id": "radioactive_decay", 
             "title": "Radioactive decay",
             "render": radioactive_decay.render}, 
        ],
    },
    {
        "title": "Statistics — estimators",
        "examples": [
            {"id": "faulty_generalisation",
             "title": "Law of Faulty Generalisation",
             "render": faulty_generalisation.render},
            {"id": "gaussian_mle_demo", 
             "title": "Maximum Likelihood — estimate",
             "render": gaussian_mle_demo.render},
            {"id": "exp_fit_ML", "title": 
             "Maximum Likelihood  — Exp fit", 
             "render": exp_fit_ML.render},
            {"id": "exp_fits_ML", "title": 
             "Maximum Likelihood — Exp fit toys", 
             "render": exp_fits_ML.render},
            { "id": "least_squares_toys",
              "title": "Least-squares — 1 parameter",
              "render": least_squares_toys.render},
            { "id": "least_squares_2par",
              "title": "Least-squares — 2 parameters",
              "render": least_squares_2par_toys.render },              
            { "id": "least_squares_coverage",
              "title": "Least-squares — uncertainty",
              "render": least_squares_coverage.render },
            { "id": "least_squares_chi2dist",
              "title": "Least-squares — χ²",
              "render": least_squares_chi2dist.render },
            { "id": "least_squares_band",
              "title": "Least-squares — extrapolation",
              "render": least_squares_band.render },  
            { "id": "histogram_fit",
              "title": "Histogram fit",
              "render": histogram_fit.render },
            { "id": "histogram_fit_toys",
              "title": "Histogram fit — estimator distributions",
              "render": histogram_fit_toys.render },
        ],
    },
    {
        "title": "Statistics — hypothesis testing",
        "examples": [
            { "id": "least_squares_chi2dist",
              "title": "Q² distribution",
              "render": least_squares_chi2dist.render },
            { "id": "least_squares_model_comparison",
              "title": "Q² distribution — different fitting models",
              "render": least_squares_model_comparison.render },
            { "id": "least_squares_sigma_effect",
              "title": "Q² distribution — choice of σ",
              "render": least_squares_sigma_effect.render},
            { "id": "least_squares_residual_pdf",
              "title": "Q² distribution - non-Gaussian residuals",
              "render": least_squares_residual_pdf.render },
            { "id": "least_squares_hist_goodness",
              "title": "Q² distribution - histogram fits",
              "render": least_squares_hist_goodness.render },
        ],
    },
    {
        "title": "Statistics — coverage",
        "examples": [
            { "id": "least_squares_coverage",
              "title": "Least-squares — uncertainty",
              "render": least_squares_coverage.render },
            { "id": "neyman_belt",
              "title": "Neyman belt",
              "render": neyman_belt_all.render },
            # { "id": "neyman_belt_poisson",
            #   "title": "Neyman belt - Poisson",
            #   "render": neyman_belt_poisson.render },
            # { "id": "neyman_belt_gaussian",
            #   "title": "Neyman belt — Gaussian observable",
            #   "render": neyman_belt_gaussian.render },
            # { "id": "neyman_belt_propgaussian",
            #   "title": "Neyman belt — proportional σ",
            #   "render": neyman_belt_propgaussian.render },
        ],
    },
]
