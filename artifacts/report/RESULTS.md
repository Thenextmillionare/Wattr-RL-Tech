# Measured results

> All values below come from the committed synthetic Pendulum benchmark.
> They are not production or customer claims.

## Nominal evaluation

| Algorithm | Variants | Episodes/variant | Mean return | Between-seed std | Action RMS | Saturation |
|---|---:|---:|---:|---:|---:|---:|
| Energy-shaping PD | 1 | 50 | -144.92 | 0.00 | 0.570 | 7.2% |
| PPO — this repo | 3 | 50 | -147.93 | 5.55 | 0.645 | 0.1% |
| SB3 PPO 2.7.0 | 3 | 50 | -358.24 | 311.13 | 0.712 | 4.7% |

## Compute disclosure

| Algorithm | Seed | Training steps | Optimizer seconds | Run seconds |
|---|---:|---:|---:|---:|
| PPO — this repo | 2026 | 1024000 | 462.34 | 466.38 |
| PPO — this repo | 42 | 1024000 | 507.32 | 511.49 |
| PPO — this repo | 7 | 1024000 | 464.30 | 468.29 |
| SB3 PPO 2.7.0 | 2026 | 1024000 | 397.89 | 401.30 |
| SB3 PPO 2.7.0 | 42 | 1024000 | 421.51 | 424.94 |
| SB3 PPO 2.7.0 | 7 | 1024000 | 404.31 | 407.66 |

For learned methods, robustness error bars are standard deviations across independently trained seeds; the deterministic PD reference has no training-seed error bar. Pendulum-v1 has no official binary success threshold, so the report does not invent a success-rate metric.
