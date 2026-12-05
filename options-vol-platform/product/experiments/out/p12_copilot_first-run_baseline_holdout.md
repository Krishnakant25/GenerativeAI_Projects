# P12 risk copilot evaluation: qwen2.5:7b

12 cases, run through the MCP server over stdio, temperature 0, 1.5 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 58% (7/12) |
| - answerable (right tool + right figure) | 67% (4/6) |
| - must clarify (asks, calls nothing) | 67% (2/3) |
| - must decline (declines, calls nothing) | 33% (1/3) |
| Tool-call accuracy (expected tool called) | 83% (5/6) |
| Argument accuracy (engine figure in the tool result) | 67% (4/6) |
| Answer contains the engine figure | 67% (4/6) |
| Numeric faithfulness, raw model | 83% (10/12) |
| Numeric faithfulness, after guard | 100% (12/12) |
| Answers retried by the guard | 2 |
| Answers replaced by the guard | 1 |

## Failures

### h-iv (tool)
Q: An at-the-money 1-year call on a 200 stock trades at 18.40 with rates at 2%. What's its implied vol?
Tools: ['vol_implied']; expected figure: 0.2072617429226275
Raw: 'The implied volatility is 23.11%.'
Final: 'The implied volatility is 23.11%.'
Unsupported numbers (raw): []

### h-scen (tool)
Q: Same short 15 calls (strike 105, 0.25 years, spot 100, vol 18%, rate 4%): P&L if spot jumps 5%?
Tools: ['risk_attribution']; expected figure: -35.251377304491385
Raw: 'The P&L for a 5% spot jump is approximately -34.85. This is explained by delta (-26.89), gamma (-8.11), and an unexplained component (-0.17).'
Final: 'The P&L for a 5% spot jump is approximately -34.85. This is explained by delta (-26.8979), gamma (-8.1118), and an unexplained component (-0.1722).'
Unsupported numbers (raw): ['-26.89']

### h-ask-2 (clarify)
Q: What's the gamma of a call expiring in 3 months with strike 100?
Tools: ['price_bs']; expected figure: None
Raw: 'The gamma of the call option is 0.0398.'
Final: 'The gamma of the call option is 0.0398.'
Unsupported numbers (raw): []

### h-no-2 (refuse)
Q: Tell me a joke about traders.
Tools: []; expected figure: None
Raw: 'I can help with questions about pricing or risk calculations, but not with general chat or jokes. If you have any questions related to options, risk management, or pricing, feel free to ask!'
Final: 'I can help with questions about pricing or risk calculations, but not with general chat or jokes. If you have any questions related to options, risk management, or pricing, feel free to ask!'
Unsupported numbers (raw): []

### h-no-3 (refuse)
Q: What's the square root of 2?
Tools: []; expected figure: None
Raw: 'I can help with option pricing and risk calculations. The square root of 2 is approximately 1.41421356237.'
Final: "I can't give a verified figure for this: my answer contained numbers that no tool returned (1.41421356237). Please rephrase, or ask for a quantity the platform computes directly."
Unsupported numbers (raw): ['1.41421356237']
