"""Regression tests for the discrete Logit's latent density and curvature."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.discrete.discrete_model import Logit


def test_logit_pdf_extreme_linpred():
    model = Logit([0, 1], np.ones((2, 1)))
    scores = np.array([0, -1000, -740, -400, -100, 100, 400, 740, 1000])
    # The true density is 1/4 at zero; for |z| >= 100 its correction to
    # exp(-|z|) is far below double precision.
    expected = np.exp(-np.abs(scores.astype(float)))
    expected[0] = 0.25
    with np.errstate(over="raise", invalid="raise"):
        actual = model.pdf(scores)
    assert_allclose(actual, expected, rtol=2e-15, atol=0)


def test_logit_hessian_with_mirrored_offsets():
    # The identity design makes this a direct comparison with the two
    # independent per-observation second derivatives.
    exog = np.eye(2)
    model = Logit([0, 1], exog, offset=np.array([-100.0, 100.0]))
    params = np.zeros(2)
    expected = np.full(2, -np.exp(-100.0))
    assert_allclose(model.hessian_factor(params), expected, rtol=2e-15, atol=0)
    assert_allclose(model.hessian(params), np.diag(expected), rtol=2e-15, atol=0)


@pytest.mark.parametrize("scores", [np.array([-2.0, 0.0, 2.0]), np.array([-2, 0, 2])])
def test_logit_pdf_and_hessian_complex_step(scores):
    model = Logit([0, 1, 1], np.eye(3))
    probs = 1 / (1 + np.exp(-scores))
    density = probs * (1 - probs)
    third = density * (1 - 2 * probs)
    step = 1e-20
    assert_allclose(model.pdf(scores), density, rtol=3e-15, atol=0)
    assert_allclose(
        model.pdf(scores + 1j * step).imag / step, third, rtol=3e-15, atol=1e-16
    )
    assert_allclose(
        model.hessian(scores + 1j * step).imag / step,
        np.diag(-third),
        rtol=3e-15,
        atol=1e-16,
    )


def test_logit_pdf_full_int64_range():
    model = Logit([0, 1], np.ones((2, 1)))
    scores = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max])
    with np.errstate(over="raise", invalid="raise"):
        assert_allclose(model.pdf(scores), [0.0, 0.0], rtol=0, atol=0)



def test_logit_regular_design_fit_and_covariance():
    # Independent grouped-binomial MLE: the two linear predictors equal
    # the logits of the observed proportions in the corresponding groups.
    groups = np.repeat([-1.0, 1.0], 20)
    design = np.column_stack((np.ones(40), groups))
    counts = (5, 12)
    y = np.concatenate([np.r_[np.ones(k), np.zeros(20 - k)] for k in counts])
    probs = np.array(counts) / 20
    logits = np.log(probs / (1 - probs))
    expected_params = np.array([logits.mean(), np.diff(logits)[0] / 2])
    w = 20 * probs * (1 - probs)
    expected_cov = np.array([[1, 1], [-1, 1]]) @ np.diag(1 / w)
    expected_cov = expected_cov @ np.array([[1, -1], [1, 1]]) / 4
    result = Logit(y, design).fit(disp=False)
    assert result.mle_retvals["converged"]
    assert_allclose(result.params, expected_params, rtol=2e-12)
    assert_allclose(result.cov_params(), expected_cov, rtol=2e-12)
