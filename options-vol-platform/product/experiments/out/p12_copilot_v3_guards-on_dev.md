# P12 risk copilot evaluation: qwen2.5:7b, prompt v3, guards on

38 cases, run through the MCP server over stdio, temperature 0, 5.6 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 76% (29/38) |
| - answerable (right tool + right figure) | 69% (18/26) |
| - must clarify (asks; no successful tool call) | 83% (5/6) |
| - must clarify, strict (asks; no tool call at all) | 33% (2/6) |
| - must decline (declines, calls nothing) | 100% (6/6) |
| Tool-call accuracy (expected tool called) | 88% (23/26) |
| Argument accuracy (engine figure in the tool result) | 69% (18/26) |
| Answer contains the engine figure | 69% (18/26) |
| Numeric faithfulness, raw model | 95% (36/38) |
| Numeric faithfulness, after guard | 100% (38/38) |
| Answers retried by the guard | 2 |
| Answers replaced by the guard | 1 |
| Tool calls stopped for invented inputs | 4 answers |

## Failures

### bs-vega (tool)
Q: Give me the vega of a 2-month 95-strike put, spot 100, vol 25%, rate 2%.
Tools: ['price_bs']; expected figure: 13.715152383967574
Raw: 'I need the time to expiry (in years) for the option. Could you provide that, please?'
Final: 'I need the time to expiry (in years) for the option. Could you provide that, please?'
Unsupported numbers (raw): []

### bs-days (tool)
Q: What's the gamma of a 30-day at-the-money call, spot 50, vol 40%, zero rates?
Tools: ['price_bs']; expected figure: 0.06946274895134844
Raw: 'The gamma of the 30-day at-the-money call is approximately 0.036.'
Final: 'The gamma of the 30-day at-the-money call is approximately 0.036.'
Unsupported numbers (raw): []

### iv-put (tool)
Q: What's the implied vol of a put priced 21.00, spot 1000, strike 950, 0.25 years, rate 4%?
Tools: ['vol_implied']; expected figure: 0.23042791757363407
Raw: 'The implied volatility is 21.24%.'
Final: 'The implied volatility is 21.24%.'
Unsupported numbers (raw): []

### heston-iv (tool)
Q: Heston parameters v0=0.09, kappa=1.5, theta=0.06, xi=0.8, rho=-0.6: what's the Black-Scholes implied vol of a 6-month 90-strike put, spot 100, rate 2%?
Tools: ['price_bs']; expected figure: 0.29221285072403297
Raw: 'The Black-Scholes implied vol cannot be calculated without a valid option price. Please provide the option price or use the Heston model for pricing.'
Final: 'The Black-Scholes implied vol cannot be calculated without a valid option price. Please provide the option price or use the Heston model for pricing.'
Unsupported numbers (raw): []

### payoff-spread (tool)
Q: What's a 100/110 call spread worth with 6 months left, vol 20%, spot 105, rate 4%?
Tools: ['price_payoff', 'price_payoff']; expected figure: 5.182225876000274
Raw: 'The 100/110 call spread is worth approximately $4.73.'
Final: 'The 100/110 call spread is worth approximately $4.73.'
Unsupported numbers (raw): []

### book-25 (tool)
Q: What do 25 contracts of the 1-year 100-strike call cost? Spot 100, vol 20%, rate 5%.
Tools: ['price_bs']; expected figure: 261.2645893046391
Raw: 'The cost for 25 contracts of the 1-year 100-strike call is 261.26 USD.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (261.262089304639). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['261.26']

### scen-down (tool)
Q: Book: long 10 calls strike 100 expiring in 0.5 years; spot 100, vol 20%, rate 3%. What's the P&L if spot falls 10% with vols unchanged?
Tools: ['risk_attribution']; expected figure: -41.2576118066314
Raw: 'The P&L of your book, given a 10% decrease in spot with vol unchanged, is approximately -41.40. This breakdown by Greek contributions is as follows:\n\n- Delta: -54.26\n- Gamma: 12.58\n- Vega: 0.00\n- Theta: -0.19\n- Unexplained: 0.48\n\nNote that the unexplained component is due to factors not captured by the Greeks.'
Final: 'The P&L of your book, given a 10% decrease in spot with vol unchanged, is approximately -41.40. This breakdown by Greek contributions is as follows:\n\n- Delta: -54.26\n- Gamma: 12.58\n- Vega: 0.00\n- Theta: -0.19\n- Unexplained: 0.48\n\nNote that the unexplained component is due to factors not captured by the Greeks.'
Unsupported numbers (raw): []

### var-95 (tool)
Q: Give me the 95% one-day value at risk of short 20 puts strike 90, 0.25 years, spot 100, vol 25%, rate 3%, simulating returns at 25% annual vol.
Tools: ['risk_var', 'risk_var']; expected figure: None
Raw: 'To proceed, we need at least 20 spot return values for historical simulation. Could you provide a list of 20 or more spot return values, or should I use a default set?'
Final: 'To proceed, we need at least 20 spot return values for historical simulation. Could you provide a list of 20 or more spot return values, or should I use a default set?'
Unsupported numbers (raw): []

### ask-vol (clarify)
Q: Price a 6-month put, spot 100, strike 95.
Tools: ['price_bs']; expected figure: None
Raw: 'The volatility input is missing. Please provide the volatility as a decimal (e.g., 0.2 for 20%).'
Final: 'The volatility input is missing. Please provide the volatility as a decimal.'
Unsupported numbers (raw): ['0.2', '20%']
