# Lesson 0 (Simplified) — The Maths Toolkit, Explained From Zero

> **Who this is for:** someone with no finance background.
> **What it replaces:** nothing. It's a gentler companion to `00-setup-and-maths-refresher.md`.
> Read this first, then the original will feel easy.
> **How each idea is explained:** **What** it is → **Why** we need it → **How** it works (with a
> worked example where every symbol is spelled out) → **Types** (if any) → **Industry standard**
> (how professionals actually use it).
> **Time:** 3–4 hours. Don't rush. Run each code snippet and change the numbers to see what happens.

---

## Part A — Finance words you need before anything else

You can't understand the maths if the words are foreign. Here is every finance term the lesson
uses, in plain language.

### A1. Stock (also called share or equity)

- **What:** a tiny piece of ownership in a company. If you own 1 share of Reliance, you own a small
  slice of Reliance.
- **Price:** the amount people are paying for one share right now. It changes every second during
  market hours, because buyers and sellers keep changing their minds.
- **Why it matters here:** an option's value depends on what a stock (or index) price does in the
  future. The stock is called the **underlying** — the thing the option is built on.

### A2. Index (NIFTY, BANKNIFTY, S&P 500 / ^SPX)

- **What:** a single number that tracks a basket of stocks, like a "class average."
  - **NIFTY 50** = the average-ish of India's 50 biggest companies.
  - **BANKNIFTY** = the same idea for Indian bank stocks.
  - **S&P 500** (ticker **^SPX**) = 500 big US companies.
  - **SPY** = a fund you can buy that copies the S&P 500.
- **Why it matters here:** our project prices options on these indices.

### A3. Return

- **What:** how much your money grew or shrank, as a percentage.
- **Example:** you buy at ₹100, it goes to ₹110. Your return is 10%.

### A4. Interest rate (written `r`)

- **What:** what a bank (or the government) pays you for lending them money safely. If you keep
  ₹100 in a fixed deposit at 6.5%, you get about ₹106.5 after a year.
- **Why it matters here:** money today is worth more than the same money later, because today's
  money can earn interest. Every option price needs this correction. In finance we use the
  **risk-free rate** — the rate on government bonds, considered "can't lose" money.

### A5. Dividend and dividend yield (written `q`)

- **What:** a company sometimes pays part of its profit to shareholders. That payment is a
  **dividend**. The **dividend yield** is that payment as a % of the price. A ₹100 stock paying ₹2
  a year has a 2% dividend yield.
- **Why it matters here:** when a company pays out cash, its share price drops by about that amount.
  So dividends change where the price is likely to be in the future, and therefore change option
  prices.

### A6. Option — the heart of the project

- **What:** a contract that gives you the **right, but not the obligation**, to buy or sell
  something at a fixed price on (or before) a fixed date. You pay a fee upfront for this right.
- **Everyday analogy:** you like a flat priced at ₹50 lakh. You pay the builder a ₹1 lakh
  **non-refundable token** for the right to buy it at ₹50 lakh any time in the next 6 months.
  - If flat prices jump to ₹60 lakh, you use your right: buy at ₹50 lakh. You've gained.
  - If prices fall to ₹40 lakh, you walk away. You lose only the ₹1 lakh token.
  - That token is the **option's price** (the **premium**). Our whole project is about answering:
    *what is the fair token amount?*

The words attached to an option:

| Word | Meaning | Flat analogy |
|------|---------|--------------|
| **Call option** | Right to **buy** | Right to buy the flat |
| **Put option** | Right to **sell** | Like insurance: right to sell your flat at ₹50 lakh even if prices crash |
| **Strike price (`K`)** | The fixed price written into the contract | ₹50 lakh |
| **Expiry / maturity (`T`)** | When the right ends | 6 months |
| **Premium (`C` for a call, `P` for a put)** | What you pay for the right | ₹1 lakh token |
| **Payoff** | What you get at expiry, before subtracting the premium | ₹10 lakh if price is ₹60 lakh |
| **Exercise** | Using your right | Buying the flat |

**Payoff of a call at expiry:** `max(S_T − K, 0)`

- `S_T` = the stock price **at expiry** (time `T`)
- `K` = the strike price
- `max(a, b)` = whichever of the two is bigger
- In words: "if the price ended above the strike, you gain the difference; otherwise you get zero
  (you walk away)."
- Example: `K = 100`. If `S_T = 120`, payoff = `max(20, 0) = 20`. If `S_T = 80`, payoff =
  `max(−20, 0) = 0`.

**Payoff of a put at expiry:** `max(K − S_T, 0)` — the mirror image.

**Moneyness** (how a trader describes where the price is relative to the strike, for a call):

- **In the money (ITM):** price above strike — it would pay if it expired now
- **At the money (ATM):** price ≈ strike
- **Out of the money (OTM):** price below strike — it would pay nothing if it expired now

### A7. European vs American options

- **European:** you can exercise **only on the expiry date**. NIFTY, BANKNIFTY and ^SPX options are
  European.
- **American:** you can exercise **any day up to expiry**. SPY options are American.
- **Why it matters here:** the maths in this project is for European options (simpler). That's why
  the plan uses ^SPX as the main US data and treats SPY as a special lesson.

### A8. Volatility (written `σ`, the Greek letter "sigma")

- **What:** how much a price jumps around. A calm stock with 10% volatility moves gently; a wild
  stock with 60% volatility swings hard. It's quoted **per year** as a percentage.
- **Rough meaning of "20% volatility":** in a typical year, the price ends within about ±20% of
  where it started roughly two years out of three.
- **Why it matters here:** this is **the most important number in option pricing**. Section 1
  explains why: more jumping around = more valuable option.

### A9. Arbitrage

- **What:** a guaranteed, riskless profit — "free money." Example: a gold coin sells for ₹5,000 in
  shop A and someone in shop B will buy it for ₹5,200 right now. Buy in A, sell in B, pocket ₹200
  with zero risk.
- **Why it matters here:** in real markets, such gaps get closed almost instantly by traders. So
  the founding rule of option pricing is **"no arbitrage"**: a fair price is one that doesn't
  allow free money. Many formulas are derived from just this rule.

### A10. Hedging

- **What:** reducing risk by taking an opposite position. Buying fire insurance on your house is a
  hedge.
- **Why it matters here:** a bank that sells an option has risk. It hedges by buying or selling
  the underlying stock. Later phases (deep hedging) teach a neural network to do this.

---

## Part B — The symbol cheat-sheet

Keep this open while reading. Every symbol in the lesson is here.

| Symbol | Read it as | Meaning | Typical value |
|--------|-----------|---------|---------------|
| `S` or `S₀` | "S" / "S-nought" | Price of the stock **today** | 100 |
| `S_t` | "S at time t" | Price at some time `t` in the future | — |
| `S_T` | "S at capital T" | Price **at expiry** | unknown today (random) |
| `K` | "K" | Strike price | 100 |
| `T` | "T" | Time to expiry, **in years** (6 months = 0.5) | 0.25 to 2 |
| `t` | "t" | Any point in time (0 = today) | — |
| `r` | "r" | Risk-free interest rate, per year, as a decimal (5% = 0.05) | 0.05 |
| `q` | "q" | Dividend yield, per year, as a decimal | 0.01–0.02 |
| `σ` | "sigma" | Volatility, per year, as a decimal (20% = 0.20) | 0.15–0.30 |
| `μ` | "mu" | The stock's **average growth rate** in the real world, per year | 0.07 |
| `F` | "F" | Forward price (section 5) | — |
| `C`, `P` | "C", "P" | Price (premium) of a call / put | — |
| `e` | "e" | A special number ≈ 2.71828, used for growth (section 4) | — |
| `e^x` or `exp(x)` | "e to the x" | Growth over time; always positive | `e^0.05 ≈ 1.0513` |
| `ln(x)` | "natural log of x" | The **reverse** of `e^x`: if `e^y = x` then `ln(x) = y` | `ln(1.1) ≈ 0.0953` |
| `X` | "X" | A random variable — a number decided by chance | — |
| `E[X]` | "expectation of X" | The **average** of `X` over many repeats | — |
| `Var[X]` | "variance of X" | How spread out `X` is (in squared units) | — |
| `√` | "square root" | `√9 = 3` | — |
| `Z` | "Z" | A random number from the standard bell curve (mean 0, spread 1) | — |
| `φ(z)` | "small phi" | Height of the bell curve at `z` | `φ(0) ≈ 0.399` |
| `Φ(z)` or `N(z)` | "capital Phi" / "N" | Probability a bell-curve draw is **below** `z` | `Φ(0) = 0.5` |
| `W_t` | "W at t" | Brownian motion — the random wiggle (section 8) | — |
| `dt`, `Δt` | "d-t", "delta t" | A tiny slice of time | — |
| `dW`, `ΔW` | "d-W" | The random wiggle over that tiny slice | — |
| `Σ` | "sum" | Add up everything | — |
| `max(a, b)` | "max" | The bigger of `a` and `b` | — |

**One habit to build now:** in all formulas, percentages are written as **decimals**. 5% is
`0.05`, 20% is `0.20`. And time is always in **years**. 3 months is `0.25`.

---

## Part C — The one sentence that ties everything together

> **An option's fair price = the average payoff you'd expect at expiry, adjusted back to today's
> money.**

Every section below explains one piece of that sentence:

| Piece of the sentence | Section |
|-----------------------|---------|
| "average" | 1 (expectation) |
| "payoff you'd expect" depends on how prices move | 2 (bell curve), 3 (returns), 6 (lognormal), 7 (√time), 8 (Brownian motion) |
| "adjusted back to today's money" | 4 (compounding), 5 (discounting) |
| why volatility makes options worth more | 1 (Jensen) |

---

## 1. Random variables, average (expectation) and spread (variance)

### What

- A **random variable** (`X`) is a number whose value is decided by chance. Examples: the number on
  a die; tomorrow's NIFTY close; what an option will pay at expiry.
- Its **expectation** `E[X]` is the **long-run average** — what you'd get on average if the chance
  event happened thousands of times. Formally: each possible value times its probability, all
  added up.
- Its **variance** `Var[X]` measures **how spread out** the outcomes are around that average.
- Its **standard deviation** `√Var[X]` is the same spread, but back in normal units (rupees, not
  rupees-squared). This is the number people actually quote.

### Why

- An option's payoff is a random variable (we don't know `S_T` today). Its fair price starts from
  its **average** payoff → we need expectation.
- Volatility is a standard deviation → we need variance.
- Later, when we price by simulation (Monte Carlo), variance tells us **how accurate** our answer is.

### How — worked example

A bet pays **+₹10** with probability **0.6** (60%) and **−₹5** (you lose ₹5) with probability
**0.4** (40%).

**Average:**
```
E[X] = (value1 × prob1) + (value2 × prob2)
     = (10 × 0.6) + (−5 × 0.4)
     = 6 − 2
     = 4
```
On average you win ₹4 per bet.

**Spread** — the formula is `Var[X] = E[X²] − (E[X])²`. In words: "average of the squares, minus
the square of the average."
```
E[X²] = (10² × 0.6) + ((−5)² × 0.4) = (100 × 0.6) + (25 × 0.4) = 60 + 10 = 70
Var[X] = 70 − 4² = 70 − 16 = 54
Standard deviation = √54 ≈ 7.35
```
So: on average you win ₹4, but any single bet typically lands about ₹7.35 away from that.

### Two rules you'll use constantly

1. **Averages add up:** `E[aX + bY] = a·E[X] + b·E[Y]`.
   - `a`, `b` = ordinary fixed numbers; `X`, `Y` = random variables.
   - Example: if your average win per bet is ₹4, two bets average ₹8, and three times one bet averages
     ₹12. Always true.
2. **Variances scale with the square, and add for independent things:**
   - `Var[aX] = a² · Var[X]`. Triple the bet size → spread is 9× in variance (3× in standard
     deviation).
   - If `X` and `Y` are **independent** (one doesn't affect the other, like two separate coin
     tosses): `Var[X + Y] = Var[X] + Var[Y]`.
   - This "variances add" rule is the reason behind the √time rule (section 7). Remember it.

### Jensen's inequality — the most important idea for options

**What:** for most functions `f`, **the average of `f(X)` is not the same as `f` of the average**.
Written: `E[f(X)] ≠ f(E[X])`.

If `f` is **convex** — shaped like a **hockey stick** or a smile, bending upward — then
`E[f(X)] ≥ f(E[X])`. The average of the outputs is **at least** the output of the average.

**Why it matters:** a call's payoff `max(S − K, 0)` is a hockey stick: flat at zero, then rising.
So Jensen applies to every option.

**How — worked example.** Let `X` be **+10 or −10**, each with 50% chance. Think of `X` as "how far
the price ends above the strike." Let `f(X) = max(X, 0)` (the call payoff).

- Average move: `E[X] = 0.5×10 + 0.5×(−10) = 0`.
- Payoff **of the average** move: `f(E[X]) = max(0, 0) = 0`.
- **Average payoff**: `E[f(X)] = 0.5×max(10, 0) + 0.5×max(−10, 0) = 0.5×10 + 0.5×0 = 5`.

So the average payoff is 5, even though the average move is 0. The option **keeps the good outcome
and throws away the bad one.**

Now make the price **wilder**: **+20 or −20**. The average move is still 0, but the average payoff
becomes `0.5×20 = 10`. **Double.**

> **Takeaway:** more uncertainty (more volatility) → more valuable option, even if the average
> price doesn't change. This is why volatility is the star of option pricing, and why traders
> literally quote option prices in units of volatility ("implied volatility", Lesson 2).

```python
import numpy as np
rng = np.random.default_rng(0)          # a random number generator; 0 is the "seed" (see section 10)
for spread in (10, 20, 40):
    X = rng.choice([-spread, spread], size=1_000_000)   # 1 million fair coin-flip outcomes
    print(spread, X.mean().round(3), np.maximum(X, 0).mean().round(3))
# Column 2: the average move stays about 0.
# Column 3: the average option payoff grows as the spread grows: about 5, 10, 20.
```

### Types

- **Discrete** random variables: a list of possible values (a die, our bet).
- **Continuous** random variables: any value in a range (a stock price). The bell curve in section 2
  is continuous.

### Industry standard

Pricing desks call `E[f(X)] − f(E[X])` the **convexity value**. "Long convexity" (owning options)
means you benefit from big moves. You'll hear "convexity" constantly in quant interviews.

---

## 2. The normal distribution (the bell curve)

### What

The **normal distribution** is the famous **bell-shaped curve**: most outcomes cluster near the
middle, and extreme outcomes get rarer the further out you go. Heights of people, measurement
errors, and (approximately) daily stock returns look like this.

The **standard normal** is the bell curve with average **0** and standard deviation **1**. A number
drawn from it is written `Z`, and `Z ~ N(0, 1)` reads "Z is normally distributed with mean 0 and
variance 1."

Two functions describe it:

- **`φ(z)` — the density.** The **height of the curve** at point `z`. Formula:
  `φ(z) = (1/√(2π)) · e^(−z²/2)`. You don't need to memorise this; `π ≈ 3.14159`.
- **`Φ(z)` — the cumulative distribution function (CDF).** The **probability that a draw is below
  `z`**, i.e. the area under the curve to the left of `z`. It's a number between 0 and 1.
  In the Black-Scholes formula, `Φ` is written **`N(·)`**.

### Why

The Black-Scholes formula (Lesson 1) has `N(d1)` and `N(d2)` in it. Those are just `Φ` of two
numbers. And every simulation we write starts by drawing `Z`s.

### How — facts to know by heart

| Fact | What it says |
|------|--------------|
| `Φ(0) = 0.5` | Half the curve is below the middle |
| `Φ(−z) = 1 − Φ(z)` | The curve is symmetric. We use this for put prices |
| `Φ(1) ≈ 0.8413` | 84% of draws are below +1 |
| `Φ(1.645) ≈ 0.95` | 95% are below +1.645 |
| `Φ(1.96) ≈ 0.975` | 97.5% are below +1.96, so 95% are between −1.96 and +1.96 |
| 68–95–99.7 rule | About 68% of draws within ±1, 95% within ±2, 99.7% within ±3 |

**Any bell curve from the standard one.** If you want a bell curve with average `μ` and standard
deviation `σ`, take a standard draw and stretch and shift it:

```
X = μ + σ·Z
```

- `μ` shifts the centre; `σ` stretches the width; `Z` is the standard random draw.
- Example: NIFTY at 22,000 with a one-year standard deviation of 15% (₹3,300) → `X = 22000 + 3300·Z`.
  (This is a rough illustration; section 3 shows we actually apply the bell curve to *returns*.)
- This is exactly how computers generate any normal random number.

**Numbers you'll see again in Lesson 1:** `Φ(0.35) ≈ 0.63683` and `φ(0.35) ≈ 0.37524`. For an
at-the-money option, these become its "delta" (sensitivity to price) and feed its "gamma" and
"vega." Don't worry about those words yet.

```python
from scipy.stats import norm
from scipy.special import ndtr          # a faster version of Φ; the project code will use this
print(norm.cdf(0.35), ndtr(0.35))       # Φ(0.35) ≈ 0.63683, both ways
print(norm.pdf(0.35))                   # φ(0.35) ≈ 0.37524 (height of the curve)
print(norm.cdf(1.96))                   # ≈ 0.975
print(norm.cdf(-1), 1 - norm.cdf(1))    # equal, because the curve is symmetric
```

(`cdf` = cumulative distribution function = `Φ`. `pdf` = probability density function = `φ`.)

### Types

Other distributions exist (fat-tailed ones like Student-t, skewed ones). Real markets have **fatter
tails** than the normal: crashes happen more often than the bell curve predicts. We start with the
normal because the maths is clean; later models (Heston, Lesson 4) partly fix this.

### Industry standard

The normal is the starting assumption everywhere (Black-Scholes, Value-at-Risk). Professionals
always know its limits: "the market's tails are fatter than normal" is a sentence you should be
able to say and explain.

---

## 3. Returns: simple versus log

### What

Two ways to measure a price change from `S₀` (start) to `S₁` (end):

- **Simple return:** `R = (S₁ − S₀) / S₀`. The everyday percentage.
- **Log return:** `ℓ = ln(S₁ / S₀)`. The natural log of "end divided by start."
  (`ℓ` is just a letter for "log return".)

Example: ₹100 → ₹110.
- Simple: `(110 − 100) / 100 = 0.10` = 10%.
- Log: `ln(110/100) = ln(1.1) ≈ 0.09531` ≈ 9.53%.

For small moves they're nearly identical; for big moves they differ.

### Why — log returns add up, simple returns don't

A stock goes **100 → 110 → 99**.

| | Day 1 (100→110) | Day 2 (110→99) | Add the two | What really happened (100→99) |
|---|---|---|---|---|
| Simple | +10% | −10% | **0%** ✗ | −1% |
| Log | +0.09531 | −0.10536 | **−0.01005** | `ln(99/100) = −0.01005` ✓ |

Simple returns lie when you add them (+10% then −10% doesn't get you back to 100). Log returns add
perfectly. To turn a log return back into a price, use `S₁ = S₀ · e^ℓ`: `100 · e^(−0.01005) = 99`. ✓

**Why that matters so much:** if log returns add up over days, then a year's log return is a
**sum** of ~252 daily log returns. A famous result — the **Central Limit Theorem (CLT)** — says
that **adding up many independent random pieces gives a bell curve**, whatever the pieces look like.
So it's reasonable to model log returns as **normal**.

### How — the standard model

> **Log returns are normal ⇒ prices are "lognormal."**

"Lognormal" just means "the log of it is normal." Bonus: since `S = S₀·e^ℓ` and `e^anything` is
always positive, **prices can never go below zero**. If you instead modelled the price itself as
normal, the bell curve would give some chance of a negative price, which is impossible.

### Types

- **Simple returns:** used for reporting portfolio performance (what clients see).
- **Log returns:** used for modelling and maths (what quants use).

### Industry standard

Quants model with log returns, report with simple returns. In interviews, the two reasons for log
returns are: **(1) they add across time** and **(2) they keep prices positive.**

---

## 4. Compounding and continuous compounding

### What

**Compounding** = earning interest on your interest. ₹100 at 5% a year:

- Paid once a year → ₹105 after a year.
- Paid monthly (5%/12 each month, reinvested) → a bit more, because each month's interest also earns
  interest.
- Paid more and more often → approaches a limit. That limit is **continuous compounding**.

### Why

In maths, continuous compounding is the cleanest version. Growth over `T` years is simply `e^(rT)`.
Rates over back-to-back periods just **add** inside the exponent, which makes calculus easy.
**In this project every interest rate is continuously compounded.**

### How

The general formula: ₹100 at rate `r`, compounded `m` times a year, for 1 year →
`100 · (1 + r/m)^m`.

- `r` = annual rate as a decimal (0.05)
- `m` = number of times interest is added per year

| How often | `m` | Value after 1 year |
|-----------|-----|--------------------|
| Yearly | 1 | 105.000 |
| Monthly | 12 | 105.116 |
| Daily | 365 | 105.127 |
| **Continuously** | ∞ | **`100 · e^0.05 = 105.127`** |

As `m` grows forever, `(1 + r/m)^m` turns into `e^r`. That's where `e` (≈ 2.71828) comes from — it's
**the number for "continuous growth."**

**Rule to remember:** amount after `T` years = `amount today × e^(rT)`.

### Types

Annual, semi-annual, quarterly, monthly, daily, continuous. Indian bank FDs usually quote quarterly
compounding; bond markets often semi-annual. A 6.5% continuous rate grows ₹100 to ₹106.72 in a
year, not ₹106.50 — so **always check which convention a quoted rate uses** before plugging it in.

### Industry standard

Pricing models (Black-Scholes, Heston) use continuous compounding. When you load real interest-rate
data (Part 2), you'll convert it to continuous first.

---

## 5. Present value, discounting and forwards

### What

**Discounting** is compounding in reverse. If ₹1 today grows to `e^(rT)` by time `T`, then a
payment `X` received at time `T` is worth only **`X · e^(−rT)` today**. That value today is the
**present value**.

- `X` = money received in the future
- `e^(−rT)` = the **discount factor**, a number below 1 that shrinks future money to today's value

### Why

An option pays at **expiry** (the future), but we want its price **today**. So we always multiply
the average payoff by `e^(−rT)`. That's the "adjusted back to today's money" in our big sentence.

### How — worked examples

- ₹100 received in **2 years** at `r = 5%`: `100 · e^(−0.05×2) = 100 · e^(−0.10) ≈ ₹90.48` today.
- ₹1,00,000 received in **1 year** at `r = 6.5%`: `100000 · e^(−0.065) ≈ ₹93,707` today.

Intuition: if someone offers you ₹1,00,000 next year, you'd accept about ₹93,707 today, because you
could put ₹93,707 in a risk-free deposit and have ₹1,00,000 in a year.

### Forward price `F` — "the fair price today for buying later"

**What:** a **forward** is an agreement made today to buy the stock at a fixed price `F` at a future
date `T`. No money changes hands today. What should `F` be?

**How — the "copy it yourself" argument (called replication):**

1. Instead of the forward, you could **borrow `S` rupees today** and **buy the stock now**.
2. At time `T` you'd owe the bank `S · e^(rT)` (the loan plus continuous interest).
3. But while you hold the stock, it pays you dividends at yield `q`, which offsets part of the cost.
4. Net cost at `T`: **`F = S · e^((r − q)·T)`**.

Variables: `S` = price today; `r` = interest rate; `q` = dividend yield; `T` = years until delivery.

**Why it must be this exact number:** if the forward were priced higher, you'd sell the forward and
do steps 1–3 yourself, pocketing the difference risk-free. If lower, you'd do the reverse. Either
way it's **arbitrage** (free money, A9), which the market doesn't allow. **This "no free money"
style of argument is exactly how Black-Scholes is derived in Lesson 1.**

**Worked example.** `S = 100`, `r = 5%`, `q = 1.5%`, `T = 1` year.
`F = 100 · e^((0.05 − 0.015)×1) = 100 · e^0.035 ≈ 103.56`.

**Intuition:** the forward is above today's price because you're "saving" the interest cost by not
paying now; it's pulled down a bit because you miss the dividends.

> **Why `q` matters for us:** NIFTY and ^SPX companies pay dividends, so `q` appears in every
> formula. Forgetting it shifts every price.

### Types

- **Forward:** a private agreement between two parties.
- **Future:** the same idea, but standardised and traded on an exchange (e.g. NIFTY futures on NSE).

### Industry standard

Traders think of options in terms of the **forward**, not today's price. "At-the-money forward"
(strike = `F`) is a standard reference point.

---

## 6. The lognormal distribution and the mysterious `−σ²/2`

### What

From section 3: prices are **lognormal** — the log return over `T` years is a bell curve. This
section explains a small correction, `−σ²/2`, that appears in nearly every formula we'll write.

### Why — the average is not the typical outcome

**The flip-a-coin investment:** each year, your money goes **+50%** or **−50%** with equal chance.

- **Average** after one year: `0.5 × 150 + 0.5 × 50 = 100`. Looks break-even.
- But actually live through **one up year and one down year**: `100 → 150 → 75`. You **lost 25%**.

The "average" is pulled up by rare big wins, while the **typical** person loses. Wild swings hurt
the typical outcome. This is called **volatility drag**.

### How — the correction

We want the stock to **grow on average** at rate `μ` per year, with volatility `σ`.

- `μ` = average growth rate per year (e.g. 0.07 for 7%)
- `σ` = volatility per year (e.g. 0.20 for 20%)

Then the **typical** (middle, or **median**) growth rate is **`μ − σ²/2`**, not `μ`.

**Worked example.** `μ = 7%`, `σ = 20%`.
`σ²/2 = (0.20 × 0.20) / 2 = 0.04 / 2 = 0.02`.
So the typical stock grows at `7% − 2% = 5%` a year.
- Average result after 1 year from ₹100: `100 · e^0.07 ≈ ₹107.25`
- Typical (median) result: `100 · e^0.05 ≈ ₹105.13`

**Where the `σ²/2` comes from (one line):** `e^x` bends upward (it's convex), so by Jensen
(section 1), the average of `e^(random)` is bigger than `e^(average)`. Precisely, if
`ln(S_T/S₀)` has average `m` and variance `s²`, then the average price is `S₀ · e^(m + s²/2)`. To get
an average growth of `μ`, the middle `m` must be `μ − σ²/2` per year.

> **Where it reappears:** the `(r − q − σ²/2)` term inside `d2` of Black-Scholes (Lesson 1), and
> the drift of every simulation (Lessons 3 and 4). When you see `−σ²/2`, think: **"the gap between
> the typical outcome and the average outcome, caused by volatility."**

### Types

**Mean** (average) vs **median** (the middle outcome: half end up above, half below). For
lognormal prices, mean > median always.

### Industry standard

Fund managers worry about volatility drag constantly: two funds with the same average return, the
more volatile one compounds to less money. It's also why leveraged ETFs decay over time.

---

## 7. The square-root-of-time rule

### What

**Uncertainty grows with the square root of time, not time itself.** Over 4 years, the spread of
outcomes is **2×** (√4) the one-year spread, not 4×.

### Why

From section 1: for independent pieces, **variances add**. If each day's return has variance `σ_d²`
(`σ_d` = daily volatility), then:

- over 1 day: variance `σ_d²`
- over `n` days: variance `n · σ_d²` (just add `n` equal pieces)
- so standard deviation over `n` days = `√(n · σ_d²) = σ_d · √n`

Intuition: some days go up and some go down, so they partly **cancel out**. The total wanders
away from the start, but much slower than if every day moved the same direction.

### How — converting volatility between time periods

Volatility is always quoted **per year**. There are about **252 trading days** a year (weekends and
holidays excluded).

| From 20% a year to... | Calculation | Result |
|-----------------------|-------------|--------|
| Per day | `0.20 / √252` | ≈ 1.26% |
| Per month | `0.20 × √(1/12)` | ≈ 5.77% |
| Over 4 years | `0.20 × √4` | 40% |

**General rule:** the standard deviation of the log return between now and expiry is **`σ√T`**.
That's why `σ√T` appears in almost every option formula.

### Types

Trading-day convention (252/year) vs calendar-day convention (365/year). Both are used; pick one
and stay consistent.

### Industry standard

"Daily vol ≈ annual vol ÷ 16" is a trader's mental shortcut, since `√252 ≈ 15.9`. So a 16%-vol
index typically moves about 1% a day.

---

## 8. Brownian motion — the random wiggle

### What

A **Brownian motion** `W_t` is a mathematical model of **continuous random wiggling** — like a
drunk person's walk, or a pollen grain jittering in water (where the name comes from). We use it as
the **source of randomness** that moves stock prices.

- `W_t` = the position of the wiggle at time `t`
- `W₀ = 0` → it starts at zero

Its four rules:

1. **Starts at zero:** `W₀ = 0`.
2. **No memory (independent increments):** what happens next doesn't depend on what happened before.
3. **Bell-curve steps:** the change over any period `t − s` is normal with mean 0 and **variance
   equal to the time elapsed**: `W_t − W_s ~ N(0, t − s)`. (Variance = time → that's the √time
   rule again.)
4. **No jumps:** the path is continuous — you can draw it without lifting the pen.

### Why

We need a randomness engine that matches what we see in markets (unpredictable, continuous,
spread growing like √time). Brownian motion is that engine for Black-Scholes (Lesson 1), Monte Carlo
(Lesson 3) and Heston (Lesson 4).

### How — build one from coin flips

Chop time into tiny steps of length `Δt` ("delta t", e.g. 1/1000 of a year). At each step, move
up by `√Δt` or down by `√Δt`, 50/50. Each step has variance `Δt`. After `n` steps (time `t = n·Δt`),
the total variance is `n·Δt = t`. ✓ Make `Δt` smaller and smaller, and this random walk becomes
Brownian motion.

### Two surprising facts (needed for Lesson 4)

1. **The path is "infinitely jagged" (nowhere differentiable).** Over a tiny step `Δt`, the move is
   about `√Δt`. Slope = move ÷ time = `√Δt / Δt = 1/√Δt`. As `Δt` shrinks, this blows up to infinity.
   So you can't compute a slope anywhere → **ordinary calculus doesn't work** → we need a special
   calculus called **Itô calculus** (Lesson 4 covers just what we need).
2. **Squared wiggles don't vanish: `(dW)² = dt`.** Add up the **squares** of all the tiny moves
   over `[0, t]`: `Σ(ΔW)²`. In ordinary smooth motion this sum shrinks to zero; for Brownian motion it
   equals exactly `t`. Shorthand: **`(dW)² = dt`** — "a squared tiny wiggle equals a tiny bit of time."
   This one rule is what produces the `−σ²/2` from section 6 when we do the maths properly.

```python
import numpy as np
rng = np.random.default_rng(1)
T, n = 1.0, 1_000_000                 # T = 1 year, cut into n = 1 million tiny steps
dt = T / n                            # size of each tiny step
dW = rng.standard_normal(n) * np.sqrt(dt)       # each wiggle ~ N(0, dt): bell-curve draw scaled by √dt
W = np.concatenate([[0.0], np.cumsum(dW)])      # running total = the path; starts at 0
print("W_T          :", W[-1])                  # where the path ended: one random draw, roughly N(0, 1)
print("sum of dW^2  :", np.sum(dW**2))          # ≈ 1.0 = T  → (dW)² = dt in action
print("sum of |dW|  :", np.sum(np.abs(dW)))     # about 800, huge → the path is incredibly jagged
```

### Geometric Brownian motion (GBM) — the Black-Scholes stock model

```
dS = μ·S·dt + σ·S·dW
```

Read it piece by piece:

| Piece | Meaning |
|-------|---------|
| `dS` | The tiny change in the stock price over a tiny instant |
| `μ·S·dt` | The **steady drift**: grow at rate `μ` (as a % of the current price `S`) |
| `σ·S·dW` | The **random shock**: a wiggle `dW`, scaled by volatility `σ` and the current price `S` |

In words: **each instant, the stock's percentage change = a small steady push + a random kick.**
Because changes are a percentage of `S`, a ₹1,000 stock moves more in rupees than a ₹10 stock, but
the same in percent. "Geometric" refers to this percentage-based growth.

Solving that equation (using Itô calculus, Lesson 4) gives the price at time `T`:

```
S_T = S₀ · exp( (μ − σ²/2)·T + σ·W_T )
```

Every piece of this lesson is in this one line:

- `exp(...)` = `e^(...)` → continuous growth (section 4), price stays positive (section 3)
- `μ − σ²/2` → volatility drag (section 6)
- `W_T` ~ normal with variance `T` (section 8), so `σ·W_T` has standard deviation `σ√T` (section 7)
- the result is lognormal (sections 3 and 6)

### Types

- **Arithmetic Brownian motion:** `dX = μ dt + σ dW` — moves in fixed amounts, can go negative. Not
  used for stock prices.
- **Geometric Brownian motion:** moves in percentages, stays positive. Used for stock prices.

### Industry standard

GBM is the baseline model behind Black-Scholes. Every quant knows its main flaw: it assumes
volatility `σ` is **constant**. In reality, volatility changes over time. Lesson 4's Heston model
makes volatility itself random.

---

## 9. Putting it together — pricing your first option

Lesson 1 will show that the fair price of a European call is:

```
C = e^(−rT) · E*[ max(S_T − K, 0) ]
```

Read right to left:

1. `max(S_T − K, 0)` → the call's payoff at expiry (Part A6)
2. `E*[ ... ]` → the **average** of that payoff over all possible futures (section 1)
3. `e^(−rT)` → bring it back to today's money (section 5)
4. `C` → the fair premium today

**The strange `*`:** it means we compute the average in a special imaginary world where the stock
grows at **`r − q`** (the risk-free rate minus dividends) instead of its real growth rate `μ`. This is
called the **risk-neutral world**. *Why* we're allowed to do this is the main idea of Lesson 1 (short
version: because the option can be copied by holding stock and cash, like the forward in section 5).
For now, just see that it gives the right answer:

```python
import numpy as np
rng = np.random.default_rng(42)
S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.0, 0.2
# S0 = price today, K = strike, T = 1 year, r = 5% rate, q = no dividends, sigma = 20% volatility
Z = rng.standard_normal(1_000_000)                       # 1 million bell-curve draws
ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)   # 1 million possible prices at expiry (GBM formula, μ replaced by r − q)
call = np.exp(-r * T) * np.maximum(ST - K, 0).mean()     # average payoff, discounted to today
print(call)   # ≈ 10.45. The exact Black-Scholes answer is 10.4506 (you'll derive it in Lesson 1)
```

**What just happened:** you imagined a million possible futures, computed the payoff in each,
averaged them, and discounted. That's called **Monte Carlo pricing** (Lesson 3). Seven lines.

---

## 10. Python habits for this project

| Habit | What | Why |
|-------|------|-----|
| Seeded generator | `rng = np.random.default_rng(seed)`, never `np.random.randn()` etc. | The **seed** fixes the random sequence, so the same code gives the same numbers every run. Tests need that |
| Vectorise | Work on whole arrays: `np.maximum(ST - K, 0)`, not a Python `for` loop | About 100× faster; our pricers handle many strikes at once |
| `Φ` in code | `scipy.special.ndtr` in project code; `scipy.stats.norm` while exploring | `ndtr` is faster |
| Comparing decimals | `pytest.approx` or `np.allclose`, never `==` | Computers store decimals approximately: `0.1 + 0.2 == 0.3` is `False` in Python |

---

## 11. Exercises (with hints)

Try each before opening the answers.

1. Compute `Φ(1)` and the chance a bell-curve draw lands between −1 and +1.
   *Hint:* "between −1 and +1" = "below +1" minus "below −1".
2. A stock goes 100 → 120 → 90. Compute the simple and log returns for each step. Show the log
   returns add up to `ln(90/100)`.
   *Hint:* step 2 is from 120 to 90, not from 100.
3. What is ₹1,000 received in 6 months worth today at `r = 6%` (continuous)?
   *Hint:* `T = 0.5`; use `X · e^(−rT)`.
4. NIFTY is at 22,000, `r = 6.5%`, `q = 1.2%`. What is the 3-month forward?
   *Hint:* `T = 0.25`; use `F = S · e^((r − q)T)`.
5. A stock has 15% annual volatility. What is its weekly volatility (52 weeks a year)?
   *Hint:* divide by √(number of periods per year).
6. A bet `X` is +20 or −20, 50/50. What is the average of `max(X, 0)`? And for ±40? What does that
   say about options and volatility?
7. `S₀ = 100`, `μ = 8%`, `σ = 25%`, `T = 1`. Find the average and the typical (median) `S_T`. Why
   do they differ?
   *Hint:* average uses `μ`; median uses `μ − σ²/2`.
8. *(Code)* Change the section 8 snippet to simulate **1,000 paths with 252 steps each**. Check that
   the variance of where they end (`W_T`) is about `T = 1`.
   *Hint:* make `dW` a 2-D array of shape `(1000, 252)` and sum along each row.

<details>
<summary><b>Answers (click to expand)</b></summary>

1. `Φ(1) ≈ 0.8413`. Between −1 and +1: `Φ(1) − Φ(−1) = 0.8413 − 0.1587 ≈ 0.6827` (≈ 68%, the
   68–95–99.7 rule).
2. Simple: `(120−100)/100 = +20%`, then `(90−120)/120 = −25%`.
   Log: `ln(1.2) ≈ 0.18232`, then `ln(0.75) ≈ −0.28768`. Sum ≈ `−0.10536` = `ln(0.9)` ✓.
3. `1000 · e^(−0.06×0.5) = 1000 · e^(−0.03) ≈ ₹970.45`.
4. `22000 · e^((0.065 − 0.012)×0.25) = 22000 · e^0.01325 ≈ 22,293.4`.
5. `0.15 / √52 ≈ 0.0208` → about **2.08% a week**.
6. ±20 → `0.5 × 20 = 10`. ±40 → `20`. The average move is 0 both times, but the option's value
   doubles. **Options are bets on volatility.**
7. Average: `100 · e^0.08 ≈ 108.33`. `σ²/2 = 0.0625/2 = 0.03125`, so median:
   `100 · e^(0.08 − 0.03125) = 100 · e^0.04875 ≈ 105.00`. A few big winners pull the average above
   the typical outcome; the gap is volatility drag.
8. ```python
   dW = rng.standard_normal((1000, 252)) * np.sqrt(1/252)
   W_T = dW.sum(axis=1)       # one end-point per path
   print(W_T.var())           # about 1.0, give or take a few percent (it's a random estimate)
   ```

</details>

---

## 12. Ready check (we'll do this together)

Same questions as the original lesson, reworded plainly. Answer in your own words; short is fine.
The aim is to find gaps, not to grade.

1. Why do we treat **log returns** (not prices) as bell-curve shaped? Give two reasons.
2. What does `e^(−rT)` do, and why is it in an option's price?
3. What does "the expected value of `X`" mean? How would you estimate it on a computer?
4. Using Jensen's inequality (the hockey-stick idea), explain in a sentence or two why more
   volatility makes a call option worth more.
5. Where does `−σ²/2` come from, and what does it represent?
6. Why does uncertainty grow with `√T` rather than `T`?
7. Brownian paths are "infinitely jagged." Why does that break ordinary calculus, and what is
   `(dW)² = dt` telling us?

---

## What you can now say (the 30-second version)

> "An option's price is its average payoff at expiry, discounted to today. We model prices as
> lognormal because log returns add up over time and, by the Central Limit Theorem, end up roughly
> bell-shaped, and because it keeps prices positive. The randomness comes from Brownian motion,
> whose variance grows with time, so uncertainty grows with the square root of time. Because an
> option's payoff is a hockey stick, more volatility adds value — that's Jensen's inequality — so
> options are really instruments for trading volatility."
