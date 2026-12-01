//! Heston COS pricer and implied-vol surface generator (training data for the P8 surrogate).
//!
//! Mirrors `volplatform.models.heston_cos` (same interval, same terms rule, same "little
//! Heston trap" characteristic function); the Python tests check the two agree.
//!
//! Key fact used by the surrogate: Heston implied vol as a function of k = ln(K/F) and T does
//! not depend on r or q (they only move the forward). So surfaces are generated with S = 1,
//! r = q = 0, and the result holds for any rates.

use num_complex::Complex64 as C;
use rayon::prelude::*;

use crate::heston::Params;
use crate::iv;

/// Characteristic function of ln(S_T / S) (little-trap form).
pub fn charfn(u: f64, t: f64, r: f64, q: f64, p: &Params) -> C {
    let i = C::new(0.0, 1.0);
    let iu = i * u;
    let b = C::new(p.kappa, 0.0) - p.rho * p.xi * iu;
    let d = (b * b + p.xi * p.xi * (iu + u * u)).sqrt();
    let g2 = (b - d) / (b + d);
    let e = (-d * t).exp();
    let xi2 = p.xi * p.xi;
    let cc = (r - q) * iu * t
        + p.kappa * p.theta / xi2 * ((b - d) * t - 2.0 * ((1.0 - g2 * e) / (1.0 - g2)).ln());
    let dd = (b - d) / xi2 * (1.0 - e) / (1.0 - g2 * e);
    (cc + dd * p.v0).exp()
}

/// (series terms, half-width in std devs) from the Feller ratio, as in Python.
pub fn settings(p: &Params) -> (usize, f64) {
    let ratio = p.xi * p.xi / (2.0 * p.kappa * p.theta);
    if ratio <= 10.0 {
        (2048, 16.0)
    } else {
        (8192, 20.0)
    }
}

/// European put prices for several strikes at one maturity.
pub fn put_prices(s: f64, ks: &[f64], t: f64, r: f64, q: f64, p: &Params) -> Vec<f64> {
    let (n, l) = settings(p);
    let ek = (-p.kappa * t).exp();
    let c1 = (r - q) * t + (1.0 - ek) * (p.theta - p.v0) / (2.0 * p.kappa) - 0.5 * p.theta * t;
    let vbar = p.theta + (p.v0 - p.theta) * (1.0 - ek) / (p.kappa * t);
    let w = l * (vbar.max(1e-4) * t).sqrt() * (1.0 + p.xi);
    let du = std::f64::consts::PI / (2.0 * w);
    // base_k = Re[phi(u_k) e^{i u_k (w - c1)}], shared by every strike.
    let base: Vec<f64> = (0..n)
        .map(|k| {
            let u = k as f64 * du;
            let z = charfn(u, t, r, q, p) * C::new(0.0, u * (w - c1)).exp();
            if k == 0 {
                0.5 * z.re
            } else {
                z.re
            }
        })
        .collect();
    let disc = (-r * t).exp();
    ks.iter()
        .map(|&kk| {
            let x = (s / kk).ln();
            let a = x + c1 - w;
            let b = x + c1 + w;
            let d = b.min(0.0);
            if a >= d {
                return 0.0;
            }
            let span = d - a;
            let (ea, ed) = (a.exp(), d.exp());
            // cos/sin(u_k * span) by rotation: z_k = e^{i k du span}
            let rot = C::new(0.0, du * span).exp();
            let mut z = C::new(1.0, 0.0);
            let mut acc = 0.0;
            for (k, bk) in base.iter().enumerate() {
                let u = k as f64 * du;
                let (cs, sn) = (z.re, z.im);
                let chi = (cs * ed - ea + u * sn * ed) / (1.0 + u * u);
                let psi = if k == 0 { span } else { sn / u };
                acc += bk * (psi - chi);
                z *= rot;
            }
            let put = disc * kk / w * acc;
            let lower = (kk * disc - s * (-q * t).exp()).max(0.0);
            put.max(0.0).max(lower)
        })
        .collect()
}

/// Implied-vol surface on a (T, k) grid for one parameter set. OTM side: puts for k < 0,
/// calls (via parity) for k >= 0. NaN where the price carries no vol information.
pub fn iv_surface(p: &Params, ts: &[f64], ks: &[f64]) -> Vec<f64> {
    let nk = ks.len() / ts.len();
    let mut out = Vec::with_capacity(ks.len());
    for (i, &t) in ts.iter().enumerate() {
        let row = &ks[i * nk..(i + 1) * nk];
        let strikes: Vec<f64> = row.iter().map(|k| k.exp()).collect();
        let puts = put_prices(1.0, &strikes, t, 0.0, 0.0, p);
        for (j, &kk) in strikes.iter().enumerate() {
            let is_call = row[j] >= 0.0;
            let price = if is_call { puts[j] + 1.0 - kk } else { puts[j] };
            out.push(iv::implied_vol(
                price, 1.0, kk, t, 0.0, 0.0, is_call, 1e-12, 100,
            ));
        }
    }
    out
}

/// Many surfaces in parallel. `params` is row-major (n, 5): v0, kappa, theta, xi, rho.
pub fn iv_surfaces(params: &[f64], ts: &[f64], ks: &[f64]) -> Vec<f64> {
    params
        .par_chunks(5)
        .flat_map_iter(|row| {
            let p = Params {
                v0: row[0],
                kappa: row[1],
                theta: row[2],
                xi: row[3],
                rho: row[4],
            };
            iv_surface(&p, ts, ks)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduces_to_black_scholes_when_vol_of_vol_vanishes() {
        let p = Params {
            v0: 0.04,
            kappa: 2.0,
            theta: 0.04,
            xi: 1e-4,
            rho: 0.0,
        };
        let ts = [0.25, 1.0];
        let ks = [-0.2, 0.0, 0.1, -0.3, 0.0, 0.2];
        for v in iv_surface(&p, &ts, &ks) {
            assert!((v - 0.2).abs() < 1e-5, "iv {v}");
        }
    }
}
