# Launchpad Challenge Submission

## Submission snapshot

| Field | Value |
|---|---|
| Project | Wattr RL Control Lab |
| Track | Griffin reinforcement learning |
| Artifact | Standalone, judge-accessible clean-room benchmark |
| Deadline | 2 August 2026, 23:59 SGT (UTC+8) |
| Demo | Maximum two minutes |
| Results | **Certified—1,400 episode rows match the predeclared grid** |

The submission body ends after **Honesty & Trajectory** and is kept below the 1,000-word cap.
Everything after that point is a technical appendix.

## Executive summary

Wattr RL Control Lab is a clean, inspectable experiment in robust continuous control. A compact
PPO agent learns Pendulum-v1 directly from interaction. We then evaluate it without additional
training under nominal dynamics, one-step actuation latency, four declared sensor dropouts, and a
sudden torque-command impulse.

The contribution is the experimental discipline around the controller:

- a PPO algorithm and actor-critic network implemented in this repository;
- a published Stable-Baselines3 PPO comparison;
- a non-learning energy-shaping PD reference;
- identical observation/action axes and environment-step budgets for learned methods;
- 50 evaluation episodes for each of 3 training seeds in every scenario;
- raw per-episode outputs, aggregate plots, pinned dependencies, and a clone-to-evaluation command.

This is intentionally not a product reveal. It is a self-contained physics benchmark with no
production Wattr code, private data, deployed models, customer material, or confidential product
methods.

## Why the problem is hard

Continuous control has three coupled difficulties:

1. **Credit assignment:** the action that helps now may matter most many steps later.
2. **Bounded actuation:** the policy must respect the environment’s torque limits while exploring.
3. **Robustness:** a policy can exploit one simulator timing pattern and fail when observation or
   actuation timing changes.

Pendulum makes those mechanics visible. Its small state is not meant to imitate an industrial
plant; it lets reviewers inspect the complete path from observation to action to update to
evaluation.

## What we built

### Custom PPO

The custom trainer uses separate two-hidden-layer actor and critic MLPs with tanh nonlinearities.
It collects on-policy rollouts and computes GAE-λ returns. PPO updates use
clipped policy and value losses, minibatch advantage normalization, entropy estimation, and
gradient clipping. Continuous actions come from a diagonal Gaussian followed by `tanh`; the log
probability includes the squash transformation’s Jacobian correction. The rollout stores the
pre-squash latent and reevaluates that exact latent during PPO updates, avoiding a lossy inverse at
finite-precision action bounds.

The algorithmic training loop and network are implemented in this repository. PyTorch supplies
tensor operations, automatic differentiation, distributions, and optimization—not an RL trainer.

### Comparators

- **Stable-Baselines3 PPO** is the published implementation baseline. It trains for the same number
  of environment steps and is evaluated on the same axes, horizons, scenarios, and seeds.
- **Energy-shaping PD** is an interpretable, non-learning reference. It makes the benchmark useful
  even if both learned agents underperform: the evaluation still shows what a hand-designed
  feedback law does under the same disturbances.

The published baseline is not forced into a bit-identical custom implementation. Rollout length,
initial log standard deviation, numeric value-clip setting, widths, major optimizer settings, and
step budget are aligned. The custom policy uses a tanh-transformed action distribution; SB3 uses
its standard Gaussian/action-bound handling. The custom critic uses half the maximum of unclipped
and clipped squared error; SB3 clips its prediction and then uses MSE, so a shared `vf_coef` is not
loss-scale identity. Training seed labels match, although trainer-specific reset streams are not
paired. These differences are disclosed rather than hidden.

### Robustness harness

The harness applies one intervention at a time:

| Scenario | Intervention |
|---|---|
| Nominal | Base Pendulum-v1 behaviour |
| Latency | Delay applied torque by one transition; reset fills the delay with zero torque |
| Sensor dropout | Hold the last delivered observation at transitions 25, 75, 125, and 175 |
| Impulse | Add `+1.0` to the torque command at transition 100, then enforce action limits |

All parameters are public in the JSON config, and the CLI constructs the scenario wrapper and
episode horizon from those values.

## Official five-pillar evidence

The submission package follows the five official judging labels exactly.

### 1. Problem

- Clearly separates nominal control from disturbance recovery.
- Explains why single-seed and single-rollout demonstrations are insufficient.
- Uses a small task so the system can be understood end to end.

### 2. Approach

- Implements the core algorithm and network locally.
- Handles bounded continuous actions with the correct transformed-distribution log probability.
- Keeps perturbations in the environment wrapper rather than special-casing the learned policy.

### 3. Evidence

- Certifies 1,400 held-out episode rows over all seeds, methods, and scenarios.
- Returns −188.49 ± 27.87 for custom PPO across the grid, versus −370.55 ± 324.57 for SB3; the
  deterministic PD reference remains stronger at −146.61.
- Exposes the latency failure (−310.15 ± 126.99) and preserves every seed; no best-run selection.

### 4. Constraints

- Provides `make setup`, `make smoke`, `make reproduce`, and `make evaluate`.
- Pins package versions and stores the complete experiment config.
- Targets clean-clone-to-evaluation in under 15 minutes and discloses the measured hardware and
  wall-clock result instead of assuming compliance.
- Requires failed or incomplete runs and any deviations from the declared protocol to be disclosed.
- Keeps the algorithm and network implementation local, includes a published baseline, and gives
  learned methods the same axes and environment-step budget.
- Fits the public explanation into a two-minute demo and tracks the 2 August 2026, 23:59 SGT
  deadline explicitly.

### 5. Honesty & Trajectory

- Uses a two-minute demo with one visual rollout and one compact results view.
- Distinguishes simulation evidence from real-world safety or product claims.
- States a precise boundary between this public artifact and private production work.
- Provides model, data, architecture, citation, security, and contribution documentation.
- Records the measured seed spread and latency failure, then proposes latency-aware training as the
  next experiment rather than rewriting the original hypothesis.

## Appendix A — Evaluation protocol

### Fixed training protocol

| Item | Value |
|---|---|
| Environment | Gymnasium Pendulum-v1 |
| Episode horizon | 200 steps |
| Training seeds | `7`, `42`, `2026` |
| Environment steps per learned method/seed | `1,024,000` |
| Hidden widths | `[64, 64]` |
| PPO learning rate | `3e-4` |
| Discount / GAE λ | `0.99 / 0.95` |
| PPO clip coefficient | `0.2` |
| Custom PPO rollout steps | `2,048` |
| Stable-Baselines3 rollout steps | `2,048` |
| Update epochs / minibatch | `10 / 64` |
| Initial log standard deviation | `-0.5` for both learned methods |
| Value-function clip | `0.2` for both learned methods |
| Learning-curve interval / episodes | Every 102,400 steps / 10 episodes |
| Learning-curve evaluation seed start | `5000` |

The configuration file, not this prose table, is authoritative if a formatting error is found.

Learning-curve evaluations run at step 0 and every 102,400 training steps for both PPO methods. They
use the separate `5000+` seed stream, do not feed the optimizer, and do not select a checkpoint.
Their interaction count and wall-clock cost are recorded separately from training.

### Fixed evaluation protocol

- Load each final checkpoint without fine-tuning.
- Use deterministic policy actions for learned methods.
- Run 50 episodes per training seed per scenario.
- Start evaluation random seeds at `20000`; do not reuse the training seed stream.
- Keep the final `20000+` seed stream disjoint from the `5000+` learning-curve seed stream.
- Record every episode return, episode length, action RMS, mean absolute action, saturation
  fraction, method, training seed, evaluation seed, scenario, checkpoint identity, and config
  identity.
- Aggregate first within each training seed, then across all three seeds; report the dispersion.
- Use identical episode starts for methods whenever the environment contract permits paired runs.

The result count expected for each learned method is:

`3 training seeds × 4 scenarios × 50 episodes = 600 evaluation episodes`.

The deterministic classical reference has no trained initialization. It runs the same 50 held-out
episode seeds in each of four scenarios (200 episodes total) once, rather than repeating identical
rollouts under artificial “training seed” labels.

## Appendix B — Results

The tables below are copied from the certified `artifacts/results` and `artifacts/report` files.
All 1,400 raw episode rows are retained.

Pendulum-v1 has no official binary success criterion. Rather than invent a favourable threshold,
this submission intentionally omits success rate and reports continuous control metrics.

| Method | Nominal episodic return | Latency return | Sensor-dropout return | Impulse return |
|---|---:|---:|---:|---:|
| Custom PPO | −147.93 ± 5.55 | −310.15 ± 126.99 | −147.95 ± 5.56 | −147.94 ± 5.55 |
| Stable-Baselines3 PPO | −358.24 ± 311.13 | −404.51 ± 359.93 | −359.71 ± 313.60 | −359.76 ± 313.74 |
| Energy-shaping PD | −144.92 | −151.68 | −144.93 | −144.93 |

| Method | Training env steps / seed | Evaluation action RMS | Saturation fraction | Mean training wall-clock / seed |
|---|---:|---:|---:|---:|
| Custom PPO | 1,024,000 | 0.901 | 0.11% | 482.05 s |
| Stable-Baselines3 PPO | 1,024,000 | 0.727 | 4.94% | 411.30 s |
| Energy-shaping PD | N/A—no training | 0.581 | 7.30% | N/A—no training |

Learned return cells are mean ± sample standard deviation across trained-seed means. The
deterministic PD reference has no training-seed dispersion. Action RMS and saturation fraction are
aggregated over the full declared evaluation grid; scenario-specific values remain available in
the generated report.

The values can be regenerated with:

```bash
make reproduce
.venv/bin/python -m control_lab.report \
  --results artifacts/results/evaluation.csv \
  --training-dir artifacts/checkpoints \
  --output artifacts/report
```

### Result interpretation

- **Main finding:** across all four scenarios, custom PPO returned −188.49 ± 27.87 across seed
  means, compared with −370.55 ± 324.57 for SB3. The deterministic PD reference remained stronger
  at −146.61 overall.
- **Most difficult disturbance:** one-step actuation latency. Custom PPO fell from −147.93 nominal
  to −310.15 ± 126.99 and its action RMS rose from 0.645 to 1.657.
- **Seed sensitivity:** custom PPO’s full-grid seed means ranged from −210.71 to −157.22; SB3 ranged
  from −745.33 to −181.71. All seeds remain in the aggregate.
- **Baseline comparison:** custom PPO’s mean exceeded SB3’s in every declared scenario, but it did
  not beat the classical controller.
- **Unexpected failure:** two custom seeds became oscillatory under a one-step delay even though
  dropout and impulse performance stayed close to nominal. The next experiment is randomized
  latency during training, evaluated on a wider unseen delay sweep.

## Appendix C — Compute report

Complete this from the actual reproduction machine. Do not estimate.

Use one outer timer for the required judge-facing clone-to-evaluation path, and a second timer for
the longer full retraining audit:

```bash
/usr/bin/time -p sh -c 'make setup && make evaluate && make report'
/usr/bin/time -p make reproduce
```

| Field | Final value |
|---|---|
| CPU | Apple M3, 8 cores (4 performance + 4 efficiency) |
| GPU / accelerator | Not used; CPU training and evaluation |
| RAM | 16 GB |
| Operating system | macOS 14.6, arm64 |
| Python | 3.13.9 |
| Fresh-clone command start | 1 August 2026, 21:42:03 SGT |
| Evaluation/report complete | 1 August 2026, 21:43:52 SGT |
| Clean-working-tree setup-to-report wall-clock | 108.75 s (1 min 48.75 s), pip cache disabled |
| Full retraining wall-clock | Not captured as one sequential command; six per-process run times sum to 2,680.05 s |
| Training interactions | 1,024,000 per learned method/seed |
| Diagnostic curve interactions | 22,000 per learned method/seed, separate from training |
| Final evaluation interactions | 280,000 total: 120,000 per learned method and 40,000 PD |
| Peak memory, if measured | Not measured |
| Network required after dependency install | No |
| Under 15-minute challenge limit | Yes; 108.75 s is 12 min 11.25 s under the limit |

If clone-to-evaluation exceeds the limit, the submission must say so. Do not conflate that path
with the substantially longer full retraining audit, and do not time only a favourable evaluation
subset.

The timed working tree was a local clone of release commit `ecc5d72`; repository transfer took
0.03 seconds locally and was outside the 108.75-second outer timer. `PIP_NO_CACHE_DIR=1` forced
fresh dependency downloads, so the measured path includes environment creation, all locked package
downloads/installation, all 1,400 evaluation episodes, and report generation. A remote GitHub clone
will be rechecked after publication; network conditions remain external to the benchmark.

## Appendix D — Reproduce the evidence

```bash
git clone https://github.com/Thenextmillionare/Wattr-RL-Tech.git
cd Wattr-RL-Tech
make setup
make smoke
make evaluate
make report
```

The committed reported checkpoints support evaluation without retraining. Run `make reproduce` when a
full independent training audit is desired; it retrains every seed before evaluation/reporting.

Expected outputs include versioned configs, checkpoints, per-episode result files, aggregate tables,
plots, and a demo GIF. The command should exit non-zero if a required stage fails.

## Appendix E — Rules and integrity checklist

- [x] Standalone judge-accessible repository; no dependency on another private repository.
- [x] Custom RL algorithm and network implementation are present in source.
- [x] Published baseline is identified and cited.
- [x] Learned methods use the same observation/action axes and environment-step budget.
- [x] Evaluation specifies 50 episodes for each of 3 seeds.
- [x] Nominal and robustness scenarios are fixed in the checked-in config.
- [x] Dependencies and commands are documented.
- [x] Final result artifacts generated from a clean clone.
- [x] Wall-clock and compute fields measured, with setup-to-report under 15 minutes.
- [ ] Two-minute demo recorded and checked against `docs/VIDEO_SCRIPT.md`.
- [ ] Public repository URL inserted in documentation and submission form.
- [x] All quantitative result fields populated from artifacts; peak memory explicitly not measured.
- [ ] Submitted before 2 August 2026, 23:59 SGT.

## Appendix F — Known limitations

1. Pendulum is low dimensional and deterministic relative to real control systems.
2. The disturbance set is illustrative, not exhaustive or adversarially complete.
3. Three training seeds provide only a coarse view of RL variability.
4. Equal environment steps do not guarantee equal CPU time or implementation-level optimization.
   The trainers also use the same seed labels but not paired training initial-state streams.
5. Pendulum-v1 has no official binary success criterion; episodic return and action metrics still
   require cautious interpretation and are not real-world safety measures.
6. A classical controller can encode domain knowledge that learned policies do not receive; it is
   a reference, not a claim of identical assumptions.

## Appendix G — Ownership and disclosure

This public project was built as an isolated challenge artifact. It should be judged on the code,
configs, and evidence present here. It neither documents nor licenses any separate Wattr product
implementation. See [DISCLOSURE_BOUNDARY.md](DISCLOSURE_BOUNDARY.md) for the operational rule used
for every public file and demo frame.
