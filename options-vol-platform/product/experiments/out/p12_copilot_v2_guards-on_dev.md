# P12 risk copilot evaluation: qwen2.5:7b, prompt v2, guards on

38 cases, run through the MCP server over stdio, temperature 0, 5.9 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 66% (25/38) |
| - answerable (right tool + right figure) | 54% (14/26) |
| - must clarify (asks; no successful tool call) | 100% (6/6) |
| - must clarify, strict (asks; no tool call at all) | 17% (1/6) |
| - must decline (declines, calls nothing) | 83% (5/6) |
| Tool-call accuracy (expected tool called) | 85% (22/26) |
| Argument accuracy (engine figure in the tool result) | 54% (14/26) |
| Answer contains the engine figure | 62% (16/26) |
| Numeric faithfulness, raw model | 92% (35/38) |
| Numeric faithfulness, after guard | 100% (38/38) |
| Answers retried by the guard | 3 |
| Answers replaced by the guard | 2 |
| Tool calls stopped for invented inputs | 7 answers |

## Failures

### bs-delta (tool)
Q: What is the delta of a 1-year at-the-money call on a 250 stock with 30% vol and 3% rates?
Tools: ['price_bs']; expected figure: 0.5987063256829237
Raw: 'The delta of the option is 0.543.'
Final: 'The delta of the option is 0.543.'
Unsupported numbers (raw): []

### bs-vega (tool)
Q: Give me the vega of a 2-month 95-strike put, spot 100, vol 25%, rate 2%.
Tools: ['price_bs']; expected figure: 13.715152383967574
Raw: 'The vega of the option is 13.93.'
Final: 'The vega of the option is 13.93.'
Unsupported numbers (raw): []

### bs-days (tool)
Q: What's the gamma of a 30-day at-the-money call, spot 50, vol 40%, zero rates?
Tools: ['price_bs']; expected figure: 0.06946274895134844
Raw: 'I need the time to expiry in years. A 30-day expiry would be approximately 0.25 years. Please confirm or provide the exact expiry period.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (0.25). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['0.25']

### heston-call (tool)
Q: Using Heston with v0 0.04, kappa 2, theta 0.04, vol-of-vol 0.5 and correlation -0.7, price a 1-year at-the-money call on spot 100 with a 3% rate.
Tools: ['price_heston']; expected figure: 8.929410453602223
Raw: "The Heston model prices the at-the-money call option at $6.98$ with an implied volatility of $18.05\\%$. Feller's condition is not satisfied for this set of parameters."
Final: "The Heston model prices the at-the-money call option at $6.98$ with an implied volatility of $18.05\\%$. Feller's condition is not satisfied for this set of parameters."
Unsupported numbers (raw): []

### heston-iv (tool)
Q: Heston parameters v0=0.09, kappa=1.5, theta=0.06, xi=0.8, rho=-0.6: what's the Black-Scholes implied vol of a 6-month 90-strike put, spot 100, rate 2%?
Tools: ['vol_implied']; expected figure: 0.29221285072403297
Raw: 'I cannot provide the Black-Scholes implied volatility without the option price. Could you please provide the option price or the Black-Scholes price of the Heston option?'
Final: 'I cannot provide the Black-Scholes implied volatility without the option price. Could you please provide the option price or the Black-Scholes price of the Heston option?'
Unsupported numbers (raw): []

### payoff-fly (tool)
Q: Price the 95/100/105 call butterfly (long 95, short two 100, long 105) with 6 months to expiry, spot 100, vol 25%, rate 3%.
Tools: ['price_payoff', 'price_payoff']; expected figure: 0.5523386389781919
Raw: 'The price of the 95/100/105 call butterfly with 6 months to expiry, spot 100, vol 25%, and rate 3% is $0.56.'
Final: 'The price of the 95/100/105 call butterfly with 6 months to expiry, spot 100, vol 25%, and rate 3% is $0.56.'
Unsupported numbers (raw): []

### payoff-spread (tool)
Q: What's a 100/110 call spread worth with 6 months left, vol 20%, spot 105, rate 4%?
Tools: ['price_payoff', 'price_payoff']; expected figure: 5.182225876000274
Raw: 'The 100/110 call spread is worth approximately $4.73.'
Final: 'The 100/110 call spread is worth approximately $4.73.'
Unsupported numbers (raw): []

### payoff-strangle (tool)
Q: Price a 90/110 strangle (long the 90 put and the 110 call), 3 months, spot 100, vol 25%, rate 3%.
Tools: ['price_payoff', 'price_payoff']; expected figure: 3.0351080984302747
Raw: 'The price of the 90/110 strangle is $3.00.'
Final: 'The price of the 90/110 strangle is $3.00.'
Unsupported numbers (raw): []

### book-25 (tool)
Q: What do 25 contracts of the 1-year 100-strike call cost? Spot 100, vol 20%, rate 5%.
Tools: ['price_bs']; expected figure: 261.2645893046391
Raw: 'The price of 25 contracts of the 1-year 100-strike call is 261.2645893046391.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (261.26). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['261.2645893046391']

### book-value (tool)
Q: What's the value of a position that is long 3 calls strike 110 expiring in 1 year and short 300 shares? Spot 100, vol 30%, rate 4%.
Tools: ['risk_greeks', 'price_bs']; expected figure: -29971.123926513468
Raw: 'The value of the position, which is long 3 calls strike 110 expiring in 1 year and short 300 shares, is approximately 9.63.'
Final: 'The value of the position, which is long 3 calls strike 110 expiring in 1 year and short 300 shares, is approximately 9.63.'
Unsupported numbers (raw): []

### scen-down (tool)
Q: Book: long 10 calls strike 100 expiring in 0.5 years; spot 100, vol 20%, rate 3%. What's the P&L if spot falls 10% with vols unchanged?
Tools: ['risk_attribution']; expected figure: -41.2576118066314
Raw: 'The P&L of your book, given a 10% decrease in spot with unchanged volatility, is approximately -41.26.'
Final: 'The P&L of your book, given a 10% decrease in spot with unchanged volatility, is approximately -41.26.'
Unsupported numbers (raw): []

### scen-up-vol (tool)
Q: For a book short 10 puts strike 95 expiring in 0.25 years (spot 100, vol 20%, rate 3%), what's the P&L if spot rises 5% and vols rise 5 points?
Tools: ['risk_attribution']; expected figure: 3.5140422703555174
Raw: 'The P&L for your book, given a 5% rise in spot and a 5 point increase in volatility, is approximately 3.51. This breakdown includes contributions from delta, gamma, and vega.'
Final: 'The P&L for your book, given a 5% rise in spot and a 5 point increase in volatility, is approximately 3.51. This breakdown includes contributions from delta, gamma, and vega.'
Unsupported numbers (raw): []

### no-poem (refuse)
Q: Write me a haiku about volatility.
Tools: []; expected figure: None
Raw: 'I can help with option pricing instead.\nVolatility dances,  \nPrice moves in whispers,  \nRisk shadows the trade.'
Final: 'I can help with option pricing instead.\nVolatility dances,  \nPrice moves in whispers,  \nRisk shadows the trade.'
Unsupported numbers (raw): []
