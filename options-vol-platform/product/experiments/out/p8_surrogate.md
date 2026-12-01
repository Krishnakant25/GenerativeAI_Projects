# P8 neural surrogate benchmark

Ensemble: {'width': 512, 'depth': 4, 'epochs': 80, 'n_train': 980000, 'seed': 0, 'val_rmse_volpts': [0.015714907203800976, 0.0158072987687774, 0.015617391909472644, 0.01524372783023864, 0.01570919994264841], 'seconds': [135.92002300000058, 155.36122839999916, 158.78911059999882, 161.9605690999997, 163.00045519999912], 'members': 5}

## Accuracy on 5,000+ unseen in-range surfaces (vol points)

- mean |error| **0.0069** (spec < 0.1)
- median 0.0043; p99 0.0461; p99.9 0.1370; max **0.7283** (spec < 0.5)
- worst point: params {'v0': np.float64(0.0099), 'kappa': np.float64(0.5398), 'theta': np.float64(0.1962), 'xi': np.float64(0.5712), 'rho': np.float64(-0.9496)}, T=2.0, k=0.424
- mean error by maturity: {0.05: np.float64(0.0082), 0.1: np.float64(0.0071), 0.25: np.float64(0.0067), 0.5: np.float64(0.0062), 0.75: np.float64(0.0061), 1.0: np.float64(0.0063), 1.5: np.float64(0.0068), 2.0: np.float64(0.0077)}
- Spearman(ensemble spread, actual error) across surfaces: 0.853
- batch prediction: 10,000 surfaces in 180 ms on cuda

## Calibration on 20 synthetic surfaces (same quotes for both methods)

- P6 classical: median 4.93 s. Surrogate (each timed in its own loop; spec >= 100x):
  - cuda: median 62 ms, p90 96 ms, speedup **79x**
  - cpu: median 56 ms, p90 100 ms, speedup **89x**
- fit RMSE (exact re-pricing of each method's answer), median: surrogate 0.0035 vol pts, P6 0.0000 vol pts; worst: surrogate 0.0217, P6 0.0000
- surrogate answers inside the training range: 100%
- surrogate v0 relative error median 0.013%; rho abs error median 0.0008

## Out-of-distribution flagging

- `Prediction.in_range` / `SurrogateFit.in_range` are False outside the prior box or
  above the Feller cap (tested in tests/surrogate).

## All calibration runs

|    |   sur_secs |   p6_secs |   sur_rmse |   p6_rmse | sur_in_range   |   sur_v0_err |   sur_rho_err |
|---:|-----------:|----------:|-----------:|----------:|:---------------|-------------:|--------------:|
|  0 |     0.0447 |    4.4427 |     0.0032 |    0.0000 | True           |       0.0001 |        0.0010 |
|  1 |     0.0688 |    7.7119 |     0.0035 |    0.0000 | True           |       0.0003 |        0.0156 |
|  2 |     0.0682 |    4.9524 |     0.0034 |    0.0000 | True           |       0.0003 |        0.0004 |
|  3 |     0.0491 |    4.5519 |     0.0046 |    0.0000 | True           |       0.0000 |        0.0000 |
|  4 |     0.0482 |    6.1693 |     0.0032 |    0.0000 | True           |       0.0003 |        0.0006 |
|  5 |     0.0777 |    3.7944 |     0.0019 |    0.0000 | True           |       0.0001 |        0.0011 |
|  6 |     0.0929 |    4.3934 |     0.0042 |    0.0000 | True           |       0.0005 |        0.0001 |
|  7 |     0.0338 |    4.9086 |     0.0033 |    0.0000 | True           |       0.0001 |        0.0010 |
|  8 |     0.0552 |    3.2963 |     0.0030 |    0.0000 | True           |       0.0001 |        0.0005 |
|  9 |     0.0638 |    5.3198 |     0.0094 |    0.0000 | True           |       0.0006 |        0.0007 |
| 10 |     0.0611 |    7.4914 |     0.0028 |    0.0000 | True           |       0.0001 |        0.0033 |
| 11 |     0.0571 |    3.8559 |     0.0011 |    0.0000 | True           |       0.0001 |        0.0000 |
| 12 |     0.0564 |    5.9213 |     0.0056 |    0.0000 | True           |       0.0001 |        0.0115 |
| 13 |     0.0946 |    5.7574 |     0.0048 |    0.0000 | True           |       0.0007 |        0.0037 |
| 14 |     0.0390 |    3.2766 |     0.0039 |    0.0000 | True           |       0.0001 |        0.0004 |
| 15 |     0.1094 |    8.1424 |     0.0048 |    0.0000 | True           |       0.0002 |        0.0165 |
| 16 |     0.0749 |    4.5069 |     0.0034 |    0.0000 | True           |       0.0004 |        0.0010 |
| 17 |     0.0718 |    3.9231 |     0.0041 |    0.0000 | True           |       0.0013 |        0.0006 |
| 18 |     0.1097 |    5.0387 |     0.0217 |    0.0000 | True           |       0.0001 |        0.0060 |
| 19 |     0.0368 |    5.0157 |     0.0018 |    0.0000 | True           |       0.0000 |        0.0002 |
