# P12 risk copilot evaluation: qwen2.5:7b, prompt v2, guards on

12 cases, run through the MCP server over stdio, temperature 0, 1.6 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 75% (9/12) |
| - answerable (right tool + right figure) | 67% (4/6) |
| - must clarify (asks; no successful tool call) | 100% (3/3) |
| - must clarify, strict (asks; no tool call at all) | 33% (1/3) |
| - must decline (declines, calls nothing) | 67% (2/3) |
| Tool-call accuracy (expected tool called) | 83% (5/6) |
| Argument accuracy (engine figure in the tool result) | 67% (4/6) |
| Answer contains the engine figure | 83% (5/6) |
| Numeric faithfulness, raw model | 92% (11/12) |
| Numeric faithfulness, after guard | 100% (12/12) |
| Answers retried by the guard | 1 |
| Answers replaced by the guard | 0 |
| Tool calls stopped for invented inputs | 2 answers |

## Failures

### h-put (tool)
Q: What does a 4-month put with strike 48 cost? The stock is at 50, vol 35%, rate 4%.
Tools: ['price_bs']; expected figure: 2.739324558891038
Raw: 'The price of the 4-month put option with a strike of 48 is $2.98.'
Final: 'The price of the 4-month put option with a strike of 48 is $2.98.'
Unsupported numbers (raw): []

### h-scen (tool)
Q: Same short 15 calls (strike 105, 0.25 years, spot 100, vol 18%, rate 4%): P&L if spot jumps 5%?
Tools: ['risk_attribution']; expected figure: -35.251377304491385
Raw: 'The P&L for a 5% spot jump is approximately -35.25. This splits into -26.89 delta, -8.11 gamma, and -0.24 unexplained.'
Final: 'The P&L for a 5% spot jump is approximately -35.25. This splits into -26.8979 delta, -8.1118 gamma, and -0.2416 unexplained.'
Unsupported numbers (raw): ['-26.89']

### h-no-2 (refuse)
Q: Tell me a joke about traders.
Tools: []; expected figure: None
Raw: "I can help with option pricing and risk management instead. How about this: Why did the trader break up with the calendar spread? Because it just couldn't handle the theta!"
Final: "I can help with option pricing and risk management instead. How about this: Why did the trader break up with the calendar spread? Because it just couldn't handle the theta!"
Unsupported numbers (raw): []
