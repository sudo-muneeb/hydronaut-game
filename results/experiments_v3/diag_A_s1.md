
### A_baseline_s1
batch share L1/L2/L3: 18.3% / 60.2% / 21.5%   decisions L1/L2/L3: 48532 / 180968 / 58910
| level | window | q mean | q p99 | |q| max | target mean | target p99 | stored R mean | |TD| mean | |TD| p50 | |TD| p90 | |TD| p99 | mse | level grad norm | grad norm (all, pre-clip) | post-clip | clipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | first third | 78.3 | 221.7 | 402 | 78.1 | 228.0 | -0.244 | 7.53 | 3.57 | 16.88 | 67.1 | 353 | 2032 | 2642 | 10.0 | 100% |
| 1 | middle | 24.7 | 99.7 | 259 | 24.7 | 103.3 | -0.230 | 3.49 | 1.32 | 8.50 | 33.7 | 59 | 821 | 3046 | 10.0 | 100% |
| 1 | last third | 18.2 | 99.7 | 294 | 18.2 | 102.5 | -0.313 | 3.26 | 1.08 | 7.84 | 34.3 | 69 | 671 | 2800 | 10.0 | 100% |
| 2 | first third | 237.6 | 321.2 | 376 | 237.2 | 346.2 | 8.364 | 12.11 | 6.61 | 23.18 | 117.5 | 709 | 3585 | 2642 | 10.0 | 100% |
| 2 | middle | 342.8 | 422.6 | 469 | 342.4 | 454.5 | 16.615 | 10.51 | 5.52 | 22.14 | 79.4 | 556 | 3243 | 3046 | 10.0 | 100% |
| 2 | last third | 349.6 | 429.3 | 483 | 349.2 | 463.3 | 16.970 | 10.22 | 5.21 | 21.80 | 78.0 | 540 | 3042 | 2800 | 10.0 | 100% |
| 3 | first third | 198.5 | 295.5 | 357 | 197.9 | 309.8 | 5.531 | 14.13 | 7.88 | 27.32 | 143.5 | 861 | 5499 | 2642 | 10.0 | 100% |
| 3 | middle | 301.8 | 409.8 | 470 | 300.8 | 431.0 | 13.198 | 15.49 | 8.33 | 31.91 | 128.4 | 1047 | 8674 | 3046 | 10.0 | 100% |
| 3 | last third | 315.5 | 422.0 | 483 | 314.6 | 442.4 | 13.300 | 14.79 | 8.41 | 30.51 | 108.4 | 923 | 7547 | 2800 | 10.0 | 100% |

stored returns in the replay at the end: level, size/capacity, mean, std, p01, p50, p99, min, max, mean duration, terminal fraction
  L1: 5913/50000  -0.317 5.763 -47.75 0.343 1.34 -50.0 1.5  k=5.98 term=0.014
  L2: 35760/50000  17.068 29.027 -8.30 9.867 107.90 -118.4 303.1  k=5.99 term=0.003
  L3: 8327/50000  13.420 27.907 -22.51 8.363 106.63 -101.4 211.4  k=5.98 term=0.010
  L1 last quarter of training: reward -23.1, frames 413, treasures 0.00, eps 0.080; actions up/down/left/right/none [0.11, 0.18, 0.38, 0.17, 0.16]; none/dash/sonar [0.32, 0.2, 0.49]
  L2 last quarter of training: reward 6201.6, frames 2134, treasures 30.55, eps 0.080; actions up/down/left/right/none [0.19, 0.18, 0.28, 0.3, 0.05]; none/dash/sonar [0.32, 0.33, 0.35]
  L3 last quarter of training: reward 1472.6, frames 646, treasures 7.28, eps 0.080; actions up/down/left/right/none [0.19, 0.19, 0.23, 0.31, 0.08]; none/dash/sonar [0.32, 0.31, 0.38]
