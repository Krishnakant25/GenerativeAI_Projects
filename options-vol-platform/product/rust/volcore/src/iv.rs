//! Implied volatility: safeguarded Newton with a bisection fallback.
//!
//! The price is strictly increasing in sigma, so on the bracket [LO, HI] the root is unique.
//! Every iteration keeps a valid bracket; a Newton step that leaves it, or a vega too small
//! to trust, is replaced by a bisection step. Unsolvable inputs return NaN, never a fake number.

use crate::bs;

pub const LO: f64 = 1e-6;
pub const HI: f64 = 5.0;
pub const MIN_TIME_VALUE: f64 = 1e-12;

/// No-arbitrage bounds (lower, upper) for a European option price.
pub fn bounds(s: f64, k: f64, t: f64, r: f64, q: f64, is_call: bool) -> (f64, f64) {
    let (fs, fk) = (s * (-q * t).exp(), k * (-r * t).exp());
    if is_call {
        ((fs - fk).max(0.0), fs)
    } else {
        ((fk - fs).max(0.0), fk)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn implied_vol(
    price: f64,
    s: f64,
    k: f64,
    t: f64,
    r: f64,
    q: f64,
    is_call: bool,
    tol: f64,
    max_iter: usize,
) -> f64 {
    if !(price.is_finite() && s > 0.0 && k > 0.0 && t > 0.0) {
        return f64::NAN;
    }
    let (lb, ub) = bounds(s, k, t, r, q, is_call);
    if price <= lb || price >= ub {
        return f64::NAN;
    }
    // Time value below double-precision resolution carries no vol information: with an
    // absolute tolerance the solver would "converge" at its starting guess.
    if price - lb < MIN_TIME_VALUE * s.max(k) {
        return f64::NAN;
    }
    let f = |sig: f64| bs::price(s, k, t, r, q, sig, is_call) - price;
    let (mut lo, mut hi) = (LO, HI);
    if f(hi) < 0.0 || f(lo) > 0.0 {
        return f64::NAN; // needs a vol outside the bracket
    }
    // Brenner-Subrahmanyam: ATM approximation price ~ 0.4 * S * sigma * sqrt(T).
    let mut sig = ((2.0 * std::f64::consts::PI / t).sqrt() * price / s).clamp(0.05, 2.0);
    for _ in 0..max_iter {
        let diff = f(sig);
        if diff.abs() < tol {
            return sig;
        }
        if diff > 0.0 {
            hi = sig;
        } else {
            lo = sig;
        }
        let v = bs::vega(s, k, t, r, q, sig);
        let newton = if v > 1e-8 { sig - diff / v } else { f64::NAN };
        sig = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
        if hi - lo < 1e-14 {
            return sig;
        }
    }
    if f(sig).abs() < tol.max(1e-8) {
        sig
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for &k in &[60.0, 100.0, 150.0] {
            for &sig in &[0.05, 0.3, 1.0] {
                let p = bs::price(100.0, k, 0.5, 0.02, 0.01, sig, true);
                // No time value left -> the price carries no information about sigma.
                let (lb, _) = bounds(100.0, k, 0.5, 0.02, 0.01, true);
                if p - lb < 1e-8 {
                    continue;
                }
                let iv = implied_vol(p, 100.0, k, 0.5, 0.02, 0.01, true, 1e-12, 200);
                assert!((iv - sig).abs() < 1e-6, "k={k} sig={sig} iv={iv}");
            }
        }
    }

    #[test]
    fn unresolvable_time_value_is_nan() {
        // A 2.5e-14 price used to "converge" at the starting guess.
        assert!(implied_vol(2.5e-14, 1.0, 1.07, 0.05, 0.0, 0.0, true, 1e-12, 100).is_nan());
    }

    #[test]
    fn out_of_bounds_is_nan() {
        assert!(implied_vol(4.0, 105.0, 100.0, 0.5, 0.0, 0.0, true, 1e-10, 100).is_nan());
        assert!(implied_vol(101.0, 100.0, 100.0, 0.5, 0.0, 0.0, true, 1e-10, 100).is_nan());
    }
}
