# P9 deep hedging vs delta hedging

Short 30-day ATM call, Heston HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.7), 30 daily rebalances, r = q = 0.
All strategies evaluated on the same 200,000 held-out paths per cost level.
Loss = payoff - hedge gains + costs. Lower CVaR95 = less premium needed.

|   cost | strategy               |   mean |    std |   cvar95 |     p99 |   turnover |
|-------:|:-----------------------|-------:|-------:|---------:|--------:|-----------:|
| 0.0000 | no hedge               | 2.2277 | 2.8699 |   9.7441 | 10.8183 |     0.0000 |
| 0.0000 | BS delta @ implied vol | 2.2203 | 0.5833 |   3.6926 |  3.9735 |     2.1732 |
| 0.0000 | BS delta @ sqrt(v_t)   | 2.2206 | 0.5879 |   3.5843 |  3.7747 |     2.1922 |
| 0.0000 | deep hedge (CVaR95)    | 2.2217 | 0.6496 |   3.5079 |  3.7037 |     1.7954 |
| 0.0005 | no hedge               | 2.2277 | 2.8699 |   9.7441 | 10.8183 |     0.0000 |
| 0.0005 | BS delta @ implied vol | 2.3573 | 0.5918 |   3.8788 |  4.1671 |     2.1732 |
| 0.0005 | BS delta @ sqrt(v_t)   | 2.3588 | 0.5846 |   3.7244 |  3.9267 |     2.1922 |
| 0.0005 | deep hedge (CVaR95)    | 2.3318 | 0.6653 |   3.6492 |  3.8443 |     1.6689 |
| 0.0020 | no hedge               | 2.2277 | 2.8699 |   9.7441 | 10.8183 |     0.0000 |
| 0.0020 | BS delta @ implied vol | 2.7681 | 0.6306 |   4.4535 |  4.7778 |     2.1732 |
| 0.0020 | BS delta @ sqrt(v_t)   | 2.7735 | 0.5903 |   4.1864 |  4.4134 |     2.1922 |
| 0.0020 | deep hedge (CVaR95)    | 2.6152 | 0.7093 |   4.0343 |  4.2451 |     1.4493 |

- cost 0.0: model price 2.2199, implied vol 0.1941, training 218s
- cost 0.0005: model price 2.2199, implied vol 0.1941, training 221s
- cost 0.002: model price 2.2199, implied vol 0.1941, training 236s
