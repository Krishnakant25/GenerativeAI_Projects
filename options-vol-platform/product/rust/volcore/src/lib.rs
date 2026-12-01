//! volcore: the Rust compute core behind `volplatform`.
//!
//! Python is the reference implementation; every function here is tested against it
//! (see product/tests/accel). Inputs are 1-D float64 arrays already broadcast to one length.

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub mod bs;
pub mod heston;
pub mod iv;
pub mod mc;
pub mod rng;

type Arr<'py> = PyReadonlyArray1<'py, f64>;

fn same_len(xs: &[&[f64]]) -> PyResult<usize> {
    let n = xs[0].len();
    if xs.iter().any(|x| x.len() != n) {
        return Err(PyValueError::new_err("all input arrays must have the same length"));
    }
    Ok(n)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn bs_price_batch<'py>(
    py: Python<'py>,
    s: Arr<'py>,
    k: Arr<'py>,
    t: Arr<'py>,
    r: Arr<'py>,
    q: Arr<'py>,
    sigma: Arr<'py>,
    is_call: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (s, k, t, r, q, sg) =
        (s.as_slice()?, k.as_slice()?, t.as_slice()?, r.as_slice()?, q.as_slice()?, sigma.as_slice()?);
    let n = same_len(&[s, k, t, r, q, sg])?;
    let out: Vec<f64> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| bs::price(s[i], k[i], t[i], r[i], q[i], sg[i], is_call))
            .collect()
    });
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (price, s, k, t, r, q, is_call, tol=1e-10, max_iter=100))]
#[allow(clippy::too_many_arguments)]
fn implied_vol_batch<'py>(
    py: Python<'py>,
    price: Arr<'py>,
    s: Arr<'py>,
    k: Arr<'py>,
    t: Arr<'py>,
    r: Arr<'py>,
    q: Arr<'py>,
    is_call: bool,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (p, s, k, t, r, q) =
        (price.as_slice()?, s.as_slice()?, k.as_slice()?, t.as_slice()?, r.as_slice()?, q.as_slice()?);
    let n = same_len(&[p, s, k, t, r, q])?;
    let out: Vec<f64> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| iv::implied_vol(p[i], s[i], k[i], t[i], r[i], q[i], is_call, tol, max_iter))
            .collect()
    });
    Ok(PyArray1::from_vec(py, out))
}

/// Returns (price, std_error, n_samples).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mc_gbm_european(
    py: Python<'_>,
    s: f64,
    k: f64,
    t: f64,
    r: f64,
    q: f64,
    sigma: f64,
    is_call: bool,
    n_paths: usize,
    seed: u64,
    method: u8,
) -> PyResult<(f64, f64, usize)> {
    if method > 2 {
        return Err(PyValueError::new_err("method must be 0, 1 or 2"));
    }
    if n_paths < 4 {
        return Err(PyValueError::new_err("n_paths must be at least 4"));
    }
    Ok(py.allow_threads(|| mc::gbm_european(s, k, t, r, q, sigma, is_call, n_paths, seed, method)))
}

/// Heston terminal prices by Andersen's QE scheme. Returns (S_T array, min variance seen).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn heston_qe_terminal<'py>(
    py: Python<'py>,
    s: f64,
    t: f64,
    r: f64,
    q: f64,
    v0: f64,
    kappa: f64,
    theta: f64,
    xi: f64,
    rho: f64,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
    let p = heston::Params { v0, kappa, theta, xi, rho };
    let (st, vmin) =
        py.allow_threads(|| heston::qe_terminal(s, t, r, q, &p, n_steps, n_paths, seed));
    Ok((PyArray1::from_vec(py, st), vmin))
}

#[pymodule]
fn volcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bs_price_batch, m)?)?;
    m.add_function(wrap_pyfunction!(implied_vol_batch, m)?)?;
    m.add_function(wrap_pyfunction!(mc_gbm_european, m)?)?;
    m.add_function(wrap_pyfunction!(heston_qe_terminal, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
