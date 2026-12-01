//! Black-Scholes-Merton price and vega for one option. Mirrors
//! `volplatform.pricing.black_scholes` exactly, including the degenerate cases.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

#[inline]
fn w(is_call: bool) -> f64 {
    if is_call {
        1.0
    } else {
        -1.0
    }
}

/// Price of a European option. `T <= 0` or `sigma == 0` gives the (discounted forward)
/// intrinsic value.
pub fn price(s: f64, k: f64, t: f64, r: f64, q: f64, sigma: f64, is_call: bool) -> f64 {
    let w = w(is_call);
    let tc = t.max(0.0);
    let (dq, dr) = ((-q * tc).exp(), (-r * tc).exp());
    if t <= 0.0 || sigma == 0.0 {
        return (w * (s * dq - k * dr)).max(0.0);
    }
    let sq = sigma * t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / sq;
    let d2 = d1 - sq;
    w * (s * dq * norm_cdf(w * d1) - k * dr * norm_cdf(w * d2))
}

/// Vega per 1.00 change in sigma. Zero at expiry.
pub fn vega(s: f64, k: f64, t: f64, r: f64, q: f64, sigma: f64) -> f64 {
    if t <= 0.0 || sigma <= 0.0 {
        return 0.0;
    }
    let sq = sigma * t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / sq;
    s * (-q * t).exp() * norm_pdf(d1) * t.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atm_reference() {
        assert!(
            (price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, true) - 10.450583572185565).abs() < 1e-12
        );
        assert!(
            (price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, false) - 5.573526022256971).abs() < 1e-12
        );
    }

    #[test]
    fn expiry_is_intrinsic() {
        assert_eq!(price(105.0, 100.0, 0.0, 0.05, 0.0, 0.2, true), 5.0);
        assert_eq!(price(95.0, 100.0, 0.0, 0.05, 0.0, 0.2, true), 0.0);
    }
}
