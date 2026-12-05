# P12 risk copilot evaluation: qwen2.5:7b, prompt v3, guards on

12 cases, run through the MCP server over stdio, temperature 0, 1.7 min on the local GPU.

| Metric | Result |
|---|---|
| Correct behaviour, all cases | 83% (10/12) |
| - answerable (right tool + right figure) | 67% (4/6) |
| - must clarify (asks; no successful tool call) | 100% (3/3) |
| - must clarify, strict (asks; no tool call at all) | 33% (1/3) |
| - must decline (declines, calls nothing) | 100% (3/3) |
| Tool-call accuracy (expected tool called) | 83% (5/6) |
| Argument accuracy (engine figure in the tool result) | 67% (4/6) |
| Answer contains the engine figure | 67% (4/6) |
| Numeric faithfulness, raw model | 92% (11/12) |
| Numeric faithfulness, after guard | 100% (12/12) |
| Answers retried by the guard | 1 |
| Answers replaced by the guard | 0 |
| Tool calls stopped for invented inputs | 2 answers |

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
Raw: 'The P&L for a 5% spot jump is approximately -34.85. This breakdown includes:\n- Delta: -26.89\n- Gamma: -8.11\n- Vega: 0.0 (no change in volatility impact)\n- Theta: 0.33 (negative, cost of time decay)\n- Unexplained: -0.17'
Final: 'The P&L for a 5% spot jump is approximately -34.85. This breakdown includes:\n- Delta: -26.897918892681464\n- Gamma: -8.111845166986235\n- Vega: 0.0\n- Theta: 0.32809868378903567\n- Unexplained: -0.1721826198347145'
Unsupported numbers (raw): ['-26.89']
