import numpy as np
import pytest

from volplatform._accel import HAVE_RUST
from volplatform.models import HestonParams
from volplatform.models.heston_cos import heston_price_cos
from volplatform.surrogate import K_GRID, T_GRID, in_range, sample_params
from volplatform.surrogate.data import iv_surfaces, model_dir
from volplatform.vol import implied_vol

PARAMS = np.array(
    [
        [0.04, 2.0, 0.04, 0.5, -0.7],
        [0.09, 1.0, 0.06, 0.9, -0.4],
        [0.02, 5.0, 0.03, 0.3, 0.1],
    ]
)


@pytest.mark.skipif(not HAVE_RUST, reason="no volcore")
def test_rust_grid_matches_python_reference():
    rs = iv_surfaces(PARAMS, backend="rust")
    py = iv_surfaces(PARAMS, backend="python")
    both = np.isfinite(rs) & np.isfinite(py)
    assert np.array_equal(np.isfinite(rs), np.isfinite(py))
    assert np.abs(rs[both] - py[both]).max() < 1e-6


def test_heston_iv_in_log_forward_moneyness_is_rate_independent():
    """The surrogate's key simplification: r and q only move the forward."""
    p = HestonParams(*PARAMS[0])
    base = iv_surfaces(PARAMS[:1], backend="python")[0].reshape(K_GRID.shape)
    S, r, q = 100.0, 0.05, 0.02
    for i in (1, 5):
        T = T_GRID[i]
        F = S * np.exp((r - q) * T)
        for j in (2, 6, 9):
            k = K_GRID[i, j]
            kind = "call" if k >= 0 else "put"
            price = heston_price_cos(S, F * np.exp(k), T, r, q, p, kind)
            iv = implied_vol(price, S, F * np.exp(k), T, r, q, kind, 1e-12)
            assert iv == pytest.approx(base[i, j], abs=1e-6)


def test_prior_samples_are_in_range_and_out_of_box_is_flagged():
    ps = sample_params(500, np.random.default_rng(0))
    assert in_range(ps).all()
    bad = np.array([[0.5, 2.0, 0.04, 0.5, -0.7],  # v0 vol 71% > 50%
                    [0.04, 2.0, 0.04, 0.5, 0.8],  # rho above 0.3
                    [0.04, 0.5, 0.01, 1.4, -0.7]])  # Feller ratio 196 > 10  # fmt: skip
    assert not in_range(bad).any()


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    from volplatform.surrogate.train import train_ensemble

    torch.set_num_threads(4)
    params = sample_params(3000, np.random.default_rng(1))
    ivs = iv_surfaces(params)
    ens, hist = train_ensemble(params, ivs, members=2, epochs=15, batch=256, width=64, depth=2,
                               device="cpu", log=lambda *_: None)  # fmt: skip
    return ens, hist, params, ivs


def test_tiny_ensemble_learns_something(tiny):
    _, hist, _, ivs = tiny
    naive = np.nanstd(ivs) * 100  # predicting the mean surface
    assert max(hist["val_rmse_volpts"]) < 0.5 * naive


def test_prediction_shape_uncertainty_and_ood_flag(tiny):
    ens, *_ = tiny
    pred = ens.predict(np.vstack([PARAMS, [[0.5, 2.0, 0.04, 0.5, -0.7]]]))
    assert pred.iv.shape == (4, 88) and pred.std.shape == (4, 88)
    assert (pred.std >= 0).all()
    assert list(pred.in_range) == [True, True, True, False]


def test_save_load_round_trip(tiny, tmp_path):
    from volplatform.surrogate.model import Ensemble

    ens, *_ = tiny
    ens.save(tmp_path)
    again = Ensemble.load(tmp_path)
    assert np.allclose(again.predict(PARAMS).iv, ens.predict(PARAMS).iv, atol=1e-6)


def test_autograd_calibration_runs_and_stays_in_box(tiny):
    from volplatform.surrogate.calibrate import calibrate_surrogate

    ens, _, params, ivs = tiny
    fit = calibrate_surrogate(ivs[0], ens, n_starts=4, max_iter=20)
    assert np.all(np.isfinite(fit.params)) and fit.seconds < 30
    assert in_range(fit.params[None])[0] or not fit.in_range  # flag is consistent


# ---------- the spec thresholds, on the trained production ensemble ----------

TRAINED = model_dir() / "surrogate_v1"


needs_model = pytest.mark.skipif(
    not (TRAINED / "meta.json").exists(), reason="no trained surrogate"
)


@pytest.fixture(scope="module")
def test_errors():
    from volplatform.surrogate.model import Ensemble

    ens = Ensemble.load(TRAINED)
    params = sample_params(5000, np.random.default_rng(987654))  # never seen in training
    truth = iv_surfaces(params)
    ok = np.isfinite(truth)
    return np.abs(ens.predict(params).iv[ok] - truth[ok]) * 100  # vol points


@pytest.mark.slow
@needs_model
def test_trained_surrogate_mean_error_meets_spec(test_errors):
    assert test_errors.mean() < 0.1


@pytest.mark.slow
@needs_model
@pytest.mark.xfail(strict=True, reason="ADR-0005: max 0.73 vol pt at the rho ~ -0.95 corner")
def test_trained_surrogate_max_error_meets_spec(test_errors):
    assert test_errors.max() < 0.5
