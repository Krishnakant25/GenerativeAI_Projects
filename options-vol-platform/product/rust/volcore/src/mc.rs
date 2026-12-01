//! Monte Carlo pricing of European options under GBM, in parallel with rayon.
//!
//! The terminal price is simulated exactly: S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z).
//! Methods:
//!   0 plain       mean of discounted payoffs
//!   1 antithetic  pairs (Z, -Z); the standard error uses the pair averages
//!   2 control     control variate X = e^{-rT} S_T with known mean S e^{-qT}; beta from the sample

use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

use crate::rng;

#[derive(Default, Clone, Copy)]
struct Sums {
    n: f64,
    y: f64,
    yy: f64,
    x: f64,
    xx: f64,
    xy: f64,
}

impl Sums {
    fn add(&mut self, y: f64, x: f64) {
        self.n += 1.0;
        self.y += y;
        self.yy += y * y;
        self.x += x;
        self.xx += x * x;
        self.xy += x * y;
    }
    fn merge(a: Sums, b: Sums) -> Sums {
        Sums {
            n: a.n + b.n,
            y: a.y + b.y,
            yy: a.yy + b.yy,
            x: a.x + b.x,
            xx: a.xx + b.xx,
            xy: a.xy + b.xy,
        }
    }
}

/// Returns (price, standard error, samples used).
#[allow(clippy::too_many_arguments)]
pub fn gbm_european(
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
) -> (f64, f64, usize) {
    let w = if is_call { 1.0 } else { -1.0 };
    let disc = (-r * t).exp();
    let drift = (r - q - 0.5 * sigma * sigma) * t;
    let vol = sigma * t.sqrt();
    let st = |z: f64| s * (drift + vol * z).exp();
    let payoff = |x: f64| disc * (w * (x - k)).max(0.0);

    // Antithetic consumes one normal per pair.
    let draws = if method == 1 { n_paths / 2 } else { n_paths };
    let sums = (0..rng::n_chunks(draws))
        .into_par_iter()
        .map(|c| {
            let mut g = rng::stream(seed, c);
            let start = c * rng::CHUNK;
            let end = (start + rng::CHUNK).min(draws);
            let mut acc = Sums::default();
            for _ in start..end {
                let z: f64 = StandardNormal.sample(&mut g);
                match method {
                    1 => acc.add(0.5 * (payoff(st(z)) + payoff(st(-z))), 0.0),
                    _ => {
                        let s_t = st(z);
                        acc.add(payoff(s_t), disc * s_t)
                    }
                }
            }
            acc
        })
        .reduce(Sums::default, Sums::merge);

    let n = sums.n;
    let mean_y = sums.y / n;
    let var_y = (sums.yy - n * mean_y * mean_y) / (n - 1.0);
    if method != 2 {
        return (mean_y, (var_y / n).sqrt(), n as usize);
    }
    let mean_x = sums.x / n;
    let var_x = (sums.xx - n * mean_x * mean_x) / (n - 1.0);
    let cov = (sums.xy - n * mean_x * mean_y) / (n - 1.0);
    let beta = if var_x > 0.0 { cov / var_x } else { 0.0 };
    let mu_x = s * (-q * t).exp();
    let est = mean_y - beta * (mean_x - mu_x);
    let var_c = (var_y - 2.0 * beta * cov + beta * beta * var_x).max(0.0);
    (est, (var_c / n).sqrt(), n as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bs;

    #[test]
    fn all_methods_within_three_se() {
        let exact = bs::price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, true);
        for m in 0..3u8 {
            let (p, se, _) = gbm_european(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, true, 200_000, 7, m);
            assert!(
                (p - exact).abs() < 3.0 * se,
                "method {m}: {p} vs {exact} se {se}"
            );
        }
    }

    #[test]
    fn deterministic_for_a_seed() {
        let a = gbm_european(100.0, 90.0, 0.5, 0.03, 0.01, 0.3, false, 100_000, 3, 0);
        let b = gbm_european(100.0, 90.0, 0.5, 0.03, 0.01, 0.3, false, 100_000, 3, 0);
        assert_eq!(a.0, b.0);
    }
}
