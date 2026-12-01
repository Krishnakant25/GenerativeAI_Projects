import numpy as np
import pytest

from volplatform.calibration import calibrate_heston
from volplatform.data.chain import build_chain
from volplatform.data.synthetic import synthetic_snapshot
from volplatform.models import HestonParams

TRUE = HestonParams(v0=0.03, kappa=2.5, theta=0.045, xi=0.6, rho=-0.7)


@pytest.fixture(scope="module")
def fit():
    chain, _ = build_chain(synthetic_snapshot(TRUE, rel_spread=0.0))
    return calibrate_heston(chain)


def test_reproduces_synthetic_surface(fit):  # spec P6: RMSE < 0.1 vol point
    assert fit.iv_rmse < 0.001
    assert fit.iv_max_abs < 0.005


def test_identifiable_parameters_recovered(fit):
    # v0 (short-dated ATM level) and rho (skew) are well identified; kappa/theta/xi trade off
    # against each other and are only reported (see experiments/p6_instability.py).
    assert fit.params.v0 == pytest.approx(TRUE.v0, rel=0.05)
    assert fit.params.rho == pytest.approx(TRUE.rho, abs=0.05)
    long_run_var = fit.params.theta
    assert long_run_var == pytest.approx(TRUE.theta, rel=0.15)


def test_residual_table(fit):
    assert {"T", "strike", "iv", "model_iv", "error"} <= set(fit.residuals.columns)
    assert np.isfinite(fit.residuals["error"]).mean() > 0.95


def test_refuses_tiny_chains():
    chain, _ = build_chain(synthetic_snapshot(TRUE))
    with pytest.raises(ValueError, match="at least 6"):
        calibrate_heston(chain.head(4))
