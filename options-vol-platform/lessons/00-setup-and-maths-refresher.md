# Lesson 0 — The Maths Toolkit for Option Pricing

> **Phase:** P0 · **Prerequisite for:** every later lesson
> **Time:** 2–3 hours, reading plus running the snippets
> **How to use this:** read a section, run its snippet, then try the exercises at the end
> before looking at the answers. Write questions in the margin as you go. The ready check at
> the bottom is what we'll go through together before any code is written.

All snippets run in any Python with `numpy` and `scipy`.

---

## 0. The map: why these ideas, and where they show up

An option's price is, roughly, **"the average payoff, discounted back to today."** Everything in
this lesson is a piece of that sentence.

| Idea | What it gives us | First used in |
|------|------------------|---------------|
| Expectation and variance | "the average payoff", and how uncertain it is | Lesson 1 (pricing), Lesson 3 (Monte Carlo error) |
| Jensen's inequality | why volatility makes options *valuable* | Lesson 1 |
| The normal distribution and its CDF `Φ` | the `N(d1)`, `N(d2)` inside Black-Scholes | Lesson 1 |
| Log-returns | the right way to model how prices move | Lessons 1, 3, 4 |
| Continuous compounding and discounting | "discounted back to today": `e^{-rT}` | everywhere |
| Forwards and dividend yield | where the stock is "expected" to be, given `r` and `q` | Lesson 1, Lesson 2b |
| The lognormal distribution and the `-σ²/2` term | the `d2` term, and "volatility drag" | Lessons 1, 3 |
| The square-root-of-time rule | how uncertainty grows with time to expiry | everywhere |
| Brownian motion | the randomness engine behind every model we'll build | Lessons 1, 3, 4 |

---

## 1. Random variables, expectation and variance

A **random variable** `X` is a number whose value depends on chance. Its **expectation**
`E[X]` is the probability-weighted average of its possible values. Its **variance**
`Var[X] = E[X²] − (E[X])²` measures spread; the **standard deviation** is `√Var[X]`.

**Worked example.** A bet pays **+10** with probability 0.6 and **−5** with probability 0.4.

- `E[X] = 0.6·10 + 0.4·(−5) = 6 − 2 = 4`
- `E[X²] = 0.6·100 + 0.4·25 = 60 + 10 = 70`
- `Var[X] = 70 − 4² = 54`, so the standard deviation is `√54 ≈ 7.35`

Two properties we use constantly:

1. **Linearity:** `E[aX + bY] = a·E[X] + b·E[Y]`, always, even when `X` and `Y` are dependent.
2. **Scaling of variance:** `Var[aX] = a²·Var[X]`. For **independent** `X` and `Y`,
   `Var[X + Y] = Var[X] + Var[Y]`. This one fact is behind the square-root-of-time rule (section 7)
   and the Monte Carlo error rule (Lesson 3).

### Jensen's inequality: the single most important idea for options

For a function `f`, in general **`E[f(X)] ≠ f(E[X])`**. If `f` is *convex* (curves upward, like
a hockey stick), then `E[f(X)] ≥ f(E[X])`.

A call option's payoff `max(S − K, 0)` is exactly such a hockey stick. Watch what that does:

- Let `X` be **+10 or −10** with equal probability. Then `E[X] = 0`.
- `f(E[X]) = max(0, 0) = 0`
- `E[f(X)] = 0.5·max(10, 0) + 0.5·max(−10, 0) = 0.5·10 + 0 = 5`

Now widen the spread to **±20**. `E[X]` is still 0, but `E[max(X, 0)] = 10`.

> **The average outcome didn't change, but the option's value doubled.** The option
> keeps the upside and throws away the downside, so *more uncertainty means more value.* This is
> why volatility is the central quantity in option pricing, and why "implied volatility" (Lesson 2)
> is how traders actually quote options.

```python
import numpy as np
rng = np.random.default_rng(0)
for spread in (10, 20, 40):
    X = rng.choice([-spread, spread], size=1_000_000)
    print(spread, X.mean().round(3), np.maximum(X, 0).mean().round(3))
# mean stays ~0; the option's value grows linearly with the spread
```

---

## 2. The normal distribution

The **standard normal** `Z ~ N(0, 1)` has density

```
φ(z) = (1 / √(2π)) · e^(−z²/2)
```

and **cumulative distribution function** (CDF) `Φ(z) = P(Z ≤ z)`, the area under `φ` to the left
of `z`. `Φ` has no closed form; we compute it numerically. In Black-Scholes, `Φ` is written `N(·)`.

**Facts to know cold:**

- `Φ(0) = 0.5`, by symmetry
- `Φ(−z) = 1 − Φ(z)`, also by symmetry. We use this in put formulas.
- `Φ(1) ≈ 0.8413`, `Φ(1.645) ≈ 0.95`, `Φ(1.96) ≈ 0.975`
- the 68–95–99.7 rule: within ±1, ±2 and ±3 standard deviations
- the general normal: `X = μ + σZ ~ N(μ, σ²)`. Any normal is a shifted, stretched standard normal,
  and that's how we simulate them.

**A preview of numbers you'll see in Lesson 1:** `Φ(0.35) ≈ 0.63683` and `φ(0.35) ≈ 0.37524`.
These turn out to be the delta and (scaled) the gamma and vega of an at-the-money option.

```python
from scipy.stats import norm
from scipy.special import ndtr          # a faster Φ; we'll use this in the codebase
print(norm.cdf(0.35), ndtr(0.35))       # 0.63683... both
print(norm.pdf(0.35))                   # 0.37524...
print(norm.cdf(1.96))                   # 0.97500...
print(norm.cdf(-1), 1 - norm.cdf(1))    # equal, by symmetry
```

---

## 3. Returns: simple versus log

From price `S₀` to `S₁`:

- **simple return** `R = (S₁ − S₀) / S₀`
- **log return** `ℓ = ln(S₁ / S₀)`

`S₀ = 100` to `S₁ = 110` gives `R = 10%` and `ℓ = ln(1.1) ≈ 0.09531`. Close for small moves, but
different.

**Why we model log returns.** Take a stock that goes 100 → 110 → 99:

| | Step 1 | Step 2 | Sum | Actual total |
|---|---|---|---|---|
| Simple | +10% | −10% | 0% | **−1%** |
| Log | +0.09531 | −0.10536 | **−0.01005** | `e^(−0.01005) = 0.99`, which is **−1%** ✓ |

Log returns **add up across time**. Simple returns don't. So if each day's log return is a random
draw, the total log return is just a **sum** of draws, and sums of many independent draws tend to be
normal (the Central Limit Theorem).

That gives the standard model: **log returns are normal, so prices are *lognormal*.** A bonus:
`S = S₀·e^ℓ` is always positive, so prices can never go negative. That's not true if you model the
price itself as normal.

---

## 4. Compounding and continuous compounding

`100` invested for 1 year at 5%, compounded `m` times a year, grows to `100·(1 + 0.05/m)^m`:

| Compounding | Value after 1 year |
|---|---|
| Annual (`m = 1`) | 105.000 |
| Monthly (`m = 12`) | 105.116 |
| Daily (`m = 365`) | 105.127 |
| **Continuous** (`m → ∞`) | **`100·e^0.05` = 105.127** |

As `m → ∞`, `(1 + r/m)^m → e^r`. In this project **every rate is continuously compounded**, so
growth over time `T` (in years) is `e^(rT)`. It's the cleanest version for calculus, because rates
over consecutive periods simply add in the exponent.

---

## 5. Present value and discounting

If money grows by `e^(rT)`, then a payment `X` at time `T` is worth **`X·e^(−rT)` today**. That's
**discounting**, and it's the "back to today" in "average payoff, discounted back to today."

**Worked example.** `100` received in 2 years at `r = 5%` is worth `100·e^(−0.10) ≈ 90.484` today.

### Forwards and dividend yield `q`

What's the fair price today to agree to buy a stock at time `T`, the **forward price** `F`? Use a
replication argument, which is the same style of argument as Black-Scholes:

- Borrow `S` at rate `r` and buy the stock. At `T` you owe `S·e^(rT)`.
- If the stock pays a continuous dividend yield `q`, you earn that along the way, which reduces
  what you need: `F = S·e^((r − q)T)`.

If a forward traded at any other price, you could lock in a riskless profit. That's **arbitrage**,
and "no arbitrage" is the founding principle of everything that follows.

**Worked example.** `S = 100`, `r = 5%`, `q = 1.5%`, `T = 1`. Then `F = 100·e^0.035 ≈ 103.562`.

> **Why `q` matters for us:** the S&P 500 (^SPX) and NIFTY pay dividends, so `q` appears in every
> formula we build. Ignoring it shifts every price.

---

## 6. The lognormal distribution and the mysterious `−σ²/2`

Suppose the log return over time `T` is normal: `ln(S_T / S₀) ~ N(m, s²)`. A useful fact:

```
E[S_T] = S₀ · e^(m + s²/2)
```

The `+s²/2` is Jensen's inequality again: `e^x` is convex, so `E[e^X] > e^(E[X])`.

Now suppose we want the stock to grow **on average** at rate `μ`, so `E[S_T] = S₀·e^(μT)`, with
volatility `σ`, so `s² = σ²T`. Solving gives:

```
m = (μ − σ²/2)·T
```

So the **typical** (median) log return is *lower* than `μ` by `σ²/2`. This is **volatility
drag**: a stock that goes +50% then −50% ends at 75, not 100. Volatility drags down the median
outcome even when the mean is unchanged.

**Worked example.** `σ = 20%`, so `σ²/2 = 0.02`. With `μ = 7%`, the median grows at only 5% a year.

> **Where this reappears:** the `(r − q − σ²/2)` term in **`d2`** of Black-Scholes (Lesson 1), and
> the drift in every simulation we write (Lessons 3 and 4). When you see `−σ²/2`, think "the
> correction that turns *median* growth into *mean* growth."

---

## 7. The square-root-of-time rule

If daily log returns are independent with variance `σ_d²`, then over `n` days the variance is
`n·σ_d²` (section 1: variances of independent variables add). So the standard deviation grows like
**`√n`**, not `n`.

Volatility is quoted **annualised**. To convert, assuming about 252 trading days a year:

- daily vol = `σ_annual / √252`. 20% annual vol is about **1.26%** a day.
- monthly vol = `σ_annual · √(1/12)`. 20% annual vol is about **5.77%** a month.

This is why `σ√T` appears everywhere in option formulas: it's the standard deviation of the log
return between now and expiry.

---

## 8. Brownian motion

We need a model for "continuous random wiggling." That's **Brownian motion** `W_t` (also called a
Wiener process), defined by four properties:

1. `W₀ = 0`
2. **Independent increments:** what happens over `[s, t]` doesn't depend on what happened before
3. **Normal increments:** `W_t − W_s ~ N(0, t − s)`. The variance equals the elapsed time.
4. **Continuous paths:** no jumps

**Build one from coin flips.** Take tiny time steps `Δt` and move `+√Δt` or `−√Δt` with equal
probability. Each step has variance `Δt`. After `n` steps, time `t = nΔt`, the variance is `t`.
As `Δt → 0`, this random walk becomes Brownian motion.

**Two surprising facts:**

- **Paths are nowhere differentiable.** Over `Δt` the move is about `√Δt`, so the "slope"
  `√Δt / Δt = 1/√Δt` blows up as `Δt → 0`. So ordinary calculus doesn't work, and we need
  **Itô calculus** (Lesson 4 covers what we need).
- **Quadratic variation:** add up the **squared** moves `Σ(ΔW)²` over `[0, t]` and you get exactly
  `t`, not zero. The squares don't vanish. Shorthand: **`(dW)² = dt`**. This one rule is what
  makes the `−σ²/2` appear when we apply Itô's lemma.

```python
import numpy as np
rng = np.random.default_rng(1)
T, n = 1.0, 1_000_000
dt = T / n
dW = rng.standard_normal(n) * np.sqrt(dt)       # increments ~ N(0, dt)
W = np.concatenate([[0.0], np.cumsum(dW)])
print("W_T          :", W[-1])                  # a single draw from ~N(0, 1)
print("sum of dW^2  :", np.sum(dW**2))          # ≈ 1.0 = T  (quadratic variation)
print("sum of |dW|  :", np.sum(np.abs(dW)))     # huge (≈ 798): the path is incredibly rough
```

### Geometric Brownian motion (GBM): the Black-Scholes stock model

```
dS = μ·S·dt + σ·S·dW
```

In words: in each tiny instant the stock's *percentage* change is a drift `μ·dt` plus a random
shock `σ·dW`. Solving it (with Itô, Lesson 4) gives:

```
S_T = S₀ · exp( (μ − σ²/2)·T + σ·W_T )
```

There's the `−σ²/2` from section 6 again, and `W_T ~ N(0, T)` means `σ·W_T` has standard
deviation `σ√T` (section 7). **Every idea in this lesson meets in this one line.**

---

## 9. Putting it together: a preview of pricing

Lesson 1 will show that the fair price of a European call is

```
C = e^(−rT) · E*[ max(S_T − K, 0) ]
```

That's the discounted (section 5) average (section 1) of a hockey-stick payoff (Jensen),
where `S_T` follows GBM (section 8). The `*` on `E*` means one strange thing: **we replace the real
growth rate `μ` with `r − q`.** That's called the *risk-neutral* measure, and *why* this is allowed
is the main idea of Lesson 1. For now, just watch it give the right answer:

```python
import numpy as np
rng = np.random.default_rng(42)
S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.0, 0.2
Z = rng.standard_normal(1_000_000)
ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
call = np.exp(-r * T) * np.maximum(ST - K, 0).mean()
print(call)   # ≈ 10.45. The exact Black-Scholes value is 10.4506 (you'll derive it in Lesson 1)
```

Seven lines, and you've priced an option by Monte Carlo. Lesson 1 derives the exact formula,
Lesson 3 makes this simulation fast and precise, and Lesson 4 swaps the constant `σ` for a random
one (Heston).

---

## 10. Python toolkit notes

- **Random numbers:** always `rng = np.random.default_rng(seed)`, never the global `np.random.*`
  functions. A seeded generator makes tests reproducible.
- **Vectorise:** operate on whole arrays (`np.maximum(ST - K, 0)`) instead of Python loops. It's
  roughly 100x faster, and our pricers will take arrays of strikes.
- **`Φ`:** `scipy.special.ndtr` in library code (fast), `scipy.stats.norm` while exploring.
- **Floating point:** compare floats with a tolerance (`pytest.approx`, `np.allclose`), never `==`.

---

## 11. Exercises

Try these before looking at the answers.

1. Compute `Φ(1)` and `P(−1 < Z < 1)` with SciPy.
2. A stock goes 100 → 120 → 90. Compute the simple returns and the log returns for each step.
   Show that the log returns sum to `ln(90/100)`.
3. What is 1,000 received in 6 months worth today at `r = 6%` (continuous)?
4. NIFTY is at 22,000, `r = 6.5%`, `q = 1.2%`. What is the 3-month (`T = 0.25`) forward?
5. A stock has 15% annual volatility. What is its weekly volatility (52 weeks)?
6. Bet `X` is +20 or −20 with equal probability. What is `E[max(X, 0)]`? And with ±40? What does
   this say about options and volatility?
7. `S₀ = 100`, `μ = 8%`, `σ = 25%`, `T = 1`. Find the **mean** and the **median** of `S_T`. Why do
   they differ?
8. *(Code)* Modify the section 8 snippet to simulate 1,000 Brownian paths with 252 steps each.
   Check that the variance of `W_T` across paths is about `T`.

<details>
<summary><b>Answers (click to expand)</b></summary>

1. `Φ(1) ≈ 0.8413`. `P(−1 < Z < 1) = Φ(1) − Φ(−1) = 2·0.8413 − 1 ≈ 0.6827`.
2. Simple: +20%, then −25%. Log: `ln 1.2 ≈ 0.18232` and `ln 0.75 ≈ −0.28768`. Sum ≈ `−0.10536`
   = `ln 0.9` ✓.
3. `1000·e^(−0.03) ≈ 970.45`.
4. `F = 22000·e^((0.065 − 0.012)·0.25) = 22000·e^0.01325 ≈ 22,293.4`.
5. `0.15 / √52 ≈ 0.0208`, about **2.08%** a week.
6. ±20 gives 10; ±40 gives 20. The mean of `X` is 0 in both cases, but the option value doubles
   with the spread. **Options are bets on volatility.**
7. Mean `= 100·e^0.08 ≈ 108.33`. Median `= 100·e^(0.08 − 0.03125) = 100·e^0.04875 ≈ 105.00`. The
   lognormal is right-skewed: a few big winners pull the mean above the median. That gap is
   volatility drag (`σ²/2 = 3.125%`).
8. Use `dW = rng.standard_normal((1000, 252)) * np.sqrt(1/252)` and `W_T = dW.sum(axis=1)`.
   `W_T.var()` should be about 1.0, give or take a few percent, since this is itself a random
   estimate.

</details>

---

## 12. Ready check (we'll do this together)

Answer in your own words. Short answers are fine; the point is to find gaps, not to grade.

1. Why do we model **log returns** as normal rather than prices themselves? Give two reasons.
2. What does `e^(−rT)` do, and why does it appear in an option price?
3. What does "the expected value of `X` under a distribution" mean? How would you estimate it with
   a computer?
4. Using Jensen's inequality, explain in one or two sentences why more volatility makes a call
   option more valuable.
5. Where does the `−σ²/2` come from, and what does it represent?
6. Why does uncertainty grow with `√T` rather than `T`?
7. Brownian paths are "nowhere differentiable." Why is that a problem for ordinary calculus, and
   what is the rule `(dW)² = dt` telling us?

## What you can now say

> "An option's price is its discounted expected payoff. Prices are modelled as lognormal, because
> log returns add up over time and are approximately normal by the CLT. The randomness comes from
> Brownian motion, whose variance grows linearly in time, so volatility scales with `√T`. Because
> the payoff is convex, volatility *adds* value: that's Jensen's inequality, and it's why options
> are really instruments for trading volatility."
