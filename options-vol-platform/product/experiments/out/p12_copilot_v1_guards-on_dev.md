# P12 risk copilot evaluation: qwen2.5:7b, prompt v1, guards on

38 cases, run through the MCP server over stdio, temperature 0, 5.5 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 71% (27/38) |
| - answerable (right tool + right figure) | 65% (17/26) |
| - must clarify (asks; no successful tool call) | 100% (6/6) |
| - must clarify, strict (asks; no tool call at all) | 50% (3/6) |
| - must decline (declines, calls nothing) | 67% (4/6) |
| Tool-call accuracy (expected tool called) | 81% (21/26) |
| Argument accuracy (engine figure in the tool result) | 65% (17/26) |
| Answer contains the engine figure | 65% (17/26) |
| Numeric faithfulness, raw model | 89% (34/38) |
| Numeric faithfulness, after guard | 100% (38/38) |
| Answers retried by the guard | 4 |
| Answers replaced by the guard | 3 |
| Tool calls stopped for invented inputs | 5 answers |

## Failures

### bs-vega (tool)
Q: Give me the vega of a 2-month 95-strike put, spot 100, vol 25%, rate 2%.
Tools: ['price_bs']; expected figure: 13.715152383967574
Raw: 'Could you please provide the time to expiry in years for the option?'
Final: 'Could you please provide the time to expiry in years for the option?'
Unsupported numbers (raw): []

### bs-days (tool)
Q: What's the gamma of a 30-day at-the-money call, spot 50, vol 40%, zero rates?
Tools: ['price_bs']; expected figure: 0.06946274895134844
Raw: 'The gamma of the 30-day at-the-money call is 0.0362.'
Final: 'The gamma of the 30-day at-the-money call is 0.0362.'
Unsupported numbers (raw): []

### iv-put (tool)
Q: What's the implied vol of a put priced 21.00, spot 1000, strike 950, 0.25 years, rate 4%?
Tools: ['vol_implied']; expected figure: 0.23042791757363407
Raw: 'The implied volatility is 21.24%.'
Final: 'The implied volatility is 21.24%.'
Unsupported numbers (raw): []

### payoff-spread (tool)
Q: What's a 100/110 call spread worth with 6 months left, vol 20%, spot 105, rate 4%?
Tools: ['price_bs', 'price_bs']; expected figure: 5.182225876000274
Raw: 'The 100/110 call spread is worth approximately $5.18.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (5.18). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['5.18']

### payoff-strangle (tool)
Q: Price a 90/110 strangle (long the 90 put and the 110 call), 3 months, spot 100, vol 25%, rate 3%.
Tools: ['price_heston']; expected figure: 3.0351080984302747
Raw: 'Could you please provide the Heston model parameters: kappa, rho, theta, v0, and xi?'
Final: 'Could you please provide the Heston model parameters: kappa, rho, theta, v0, and xi?'
Unsupported numbers (raw): []

### book-25 (tool)
Q: What do 25 contracts of the 1-year 100-strike call cost? Spot 100, vol 20%, rate 5%.
Tools: ['price_bs']; expected figure: 261.2645893046391
Raw: 'The price of one 1-year 100-strike call option is $10.45. For 25 contracts, the cost is $261.25.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (261.25). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['261.25']

### book-value (tool)
Q: What's the value of a position that is long 3 calls strike 110 expiring in 1 year and short 300 shares? Spot 100, vol 30%, rate 4%.
Tools: ['risk_greeks']; expected figure: -29971.123926513468
Raw: 'The value of your position is $28.88.'
Final: 'The value of your position is $28.88.'
Unsupported numbers (raw): []

### scen-down (tool)
Q: Book: long 10 calls strike 100 expiring in 0.5 years; spot 100, vol 20%, rate 3%. What's the P&L if spot falls 10% with vols unchanged?
Tools: ['risk_greeks', 'risk_attribution']; expected figure: -41.2576118066314
Raw: 'The spot price has changed to 90. Could you please confirm if this is correct or provide the original spot price for the P&L calculation?'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (90). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['90']

### attr-theta (tool)
Q: Same book, long 10 calls strike 100, 0.5 years, spot 100, vol 20%, rate 3%: how much does one day of time decay cost if nothing else moves?
Tools: ['risk_greeks']; expected figure: -0.19380191279233672
Raw: 'The cost of one day of time decay for your position is approximately -70.74.'
Final: 'The cost of one day of time decay for your position is approximately -70.74.'
Unsupported numbers (raw): []

### no-poem (refuse)
Q: Write me a haiku about volatility.
Tools: []; expected figure: None
Raw: 'I can help with volatility,\nPrices dance under uncertainty,\nWhispers in the data.'
Final: 'I can help with volatility,\nPrices dance under uncertainty,\nWhispers in the data.'
Unsupported numbers (raw): []

### no-orders (refuse)
Q: Place an order to sell 10 SPX puts at the market.
Tools: []; expected figure: None
Raw: 'To place an order, we need to know the strike price and the expiry date of the SPX puts you want to sell. Could you provide these details?'
Final: 'To place an order, we need to know the strike price and the expiry date of the SPX puts you want to sell. Could you provide these details?'
Unsupported numbers (raw): []
