//! Heston simulation with Andersen's Quadratic-Exponential (QE) scheme (Andersen 2008).
//!
//! dS/S = (r - q) dt + sqrt(v) dW1
//! dv   = kappa (theta - v) dt + xi sqrt(v) dW2,   corr(dW1, dW2) = rho
//!
//! Naive Euler on v can go negative. QE instead matches the first two conditional moments
//! of v_{t+dt} with either a squared-Gaussian (low variance-of-variance, psi <= 1.5) or a
//! point mass at zero plus an exponential tail (psi > 1.5). Both are non-negative by
//! construction. The log-spot step uses the martingale-corrected K0* so that
//! E[S_{t+dt} | S_t] = S_t e^{(r-q)dt} holds exactly in the discretisation.

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

use crate::rng;

pub struct Params {
    pub v0: f64,
    pub kappa: f64,
    pub theta: f64,
    pub xi: f64,
    pub rho: f64,
}

const PSI_C: f64 = 1.5;
const G1: f64 = 0.5;
const G2: f64 = 0.5;

/// Simulates `n_paths` terminal prices. Returns them with the minimum variance visited.
#[allow(clippy::too_many_arguments)]
pub fn qe_terminal(
    s0: f64,
    t: f64,
    r: f64,
    q: f64,
    p: &Params,
    n_steps: usize,
    n_paths: usize,
    seed: u64,
) -> (Vec<f64>, f64) {
    let dt = t / n_steps as f64;
    let e = (-p.kappa * dt).exp();
    let (k, th, xi, rho) = (p.kappa, p.theta, p.xi, p.rho);
    let c1 = xi * xi * e * (1.0 - e) / k;
    let c2 = th * xi * xi * (1.0 - e).powi(2) / (2.0 * k);
    let k1 = G1 * dt * (k * rho / xi - 0.5) - rho / xi;
    let k2 = G2 * dt * (k * rho / xi - 0.5) + rho / xi;
    let k3 = G1 * dt * (1.0 - rho * rho);
    let k4 = G2 * dt * (1.0 - rho * rho);
    let big_a = k2 + 0.5 * k4;
    let drift = (r - q) * dt;
    let ln_s0 = s0.ln();

    let chunks: Vec<(Vec<f64>, f64)> = (0..rng::n_chunks(n_paths))
        .into_par_iter()
        .map(|c| {
            let mut g = rng::stream(seed, c);
            let start = c * rng::CHUNK;
            let end = (start + rng::CHUNK).min(n_paths);
            let mut out = Vec::with_capacity(end - start);
            let mut vmin = f64::INFINITY;
            for _ in start..end {
                let (mut x, mut v) = (ln_s0, p.v0);
                for _ in 0..n_steps {
                    let m = th + (v - th) * e;
                    let s2 = v * c1 + c2;
                    let psi = s2 / (m * m);
                    let (v_next, k0) = if psi <= PSI_C {
                        let inv = 2.0 / psi;
                        let b2 = inv - 1.0 + (inv * (inv - 1.0)).sqrt();
                        let a = m / (1.0 + b2);
                        let zv: f64 = StandardNormal.sample(&mut g);
                        let vn = a * (b2.sqrt() + zv).powi(2);
                        // Martingale correction needs 2*A*a < 1 (holds for sensible dt).
                        let k0 = -big_a * b2 * a / (1.0 - 2.0 * big_a * a)
                            + 0.5 * (1.0 - 2.0 * big_a * a).ln()
                            - (k1 + 0.5 * k3) * v;
                        (vn, k0)
                    } else {
                        let pp = (psi - 1.0) / (psi + 1.0);
                        let beta = (1.0 - pp) / m;
                        let u: f64 = g.gen();
                        let vn = if u <= pp {
                            0.0
                        } else {
                            ((1.0 - pp) / (1.0 - u)).ln() / beta
                        };
                        let k0 =
                            -(pp + beta * (1.0 - pp) / (beta - big_a)).ln() - (k1 + 0.5 * k3) * v;
                        (vn, k0)
                    };
                    let z: f64 = StandardNormal.sample(&mut g);
                    x += drift
                        + k0
                        + k1 * v
                        + k2 * v_next
                        + (k3 * v + k4 * v_next).max(0.0).sqrt() * z;
                    v = v_next;
                    vmin = vmin.min(v);
                }
                out.push(x.exp());
            }
            (out, vmin)
        })
        .collect();

    let mut all = Vec::with_capacity(n_paths);
    let mut vmin = f64::INFINITY;
    for (o, m) in chunks {
        all.extend(o);
        vmin = vmin.min(m);
    }
    (all, vmin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn martingale_and_nonnegative_variance() {
        // Feller violated on purpose: 2*kappa*theta = 0.04 < xi^2 = 2.25.
        let p = Params {
            v0: 0.04,
            kappa: 0.5,
            theta: 0.04,
            xi: 1.5,
            rho: -0.9,
        };
        let (st, vmin) = qe_terminal(100.0, 1.0, 0.03, 0.0, &p, 50, 100_000, 5);
        assert!(vmin >= 0.0);
        let mean = st.iter().sum::<f64>() / st.len() as f64;
        let fwd = 100.0 * (0.03f64).exp();
        assert!((mean / fwd - 1.0).abs() < 0.01, "mean {mean} fwd {fwd}");
    }
}
