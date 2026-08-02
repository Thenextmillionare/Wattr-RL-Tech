# Wattr RL Control Lab

**A small, auditable benchmark for learning robust control from interaction.**

This repository trains a Proximal Policy Optimization (PPO) agent from scratch on a
physics-based pendulum task, then tests whether the learned controller still works when the
world is less tidy: actions arrive late, sensor readings disappear, or the system receives an
unexpected impulse.

It is a standalone, clean-room challenge entry. It contains no production Wattr code, data, model
weights, customer material, or confidential product methods. See
[Disclosure boundary](docs/DISCLOSURE_BOUNDARY.md).

> **Results status:** the checked-in protocol certified all **1,400 held-out episodes**. Across the
> full four-scenario grid, custom PPO returned **−188.49 ± 27.87** across seed means, versus
> **−370.55 ± 324.57** for SB3 PPO. The deterministic PD reference remained stronger at **−146.61**.
> These are simulator results, not product claims.

![Held-out robustness across the declared scenarios](artifacts/report/robustness_returns.png)

## The idea in one minute

A controller that succeeds only in the exact simulator it trained on has learned a brittle
answer. This lab asks a sharper question:

> Can a compact policy learn pendulum control under a fixed compute budget and retain useful
> behaviour under simple, declared disturbances?

The comparison is deliberately legible:

- **Custom PPO:** a compact PyTorch actor-critic and PPO training loop implemented in this
  repository, including GAE, clipped objectives, entropy estimation, gradient clipping, and a
  tanh-squashed Gaussian action distribution whose pre-squash latent is retained for numerically
  consistent PPO likelihood ratios.
- **Published baseline:** Stable-Baselines3 PPO, run through the same environment contract,
  step budget, seeds, and evaluation harness.
- **Classical reference:** an energy-shaping PD controller requiring no learned weights.
- **Four evaluation scenarios:** `nominal`, `latency`, `sensor_dropout`, and `impulse`.
- **One honest protocol:** each learned method gets 50 evaluation episodes for each of 3 training
  seeds, with the same observation/action axes, horizon, reward, training steps, and scenarios. The
  deterministic classical reference uses the same 50 held-out starts per scenario without fake seed
  replication.

The goal is not to suggest that Pendulum-v1 is a production system. It is to make the full
experimental chain small enough to inspect, reproduce, and challenge.

## Judging map

| Official pillar | Where the repository answers it |
|---|---|
| **Problem** | A nominal controller can be brittle under timing, sensing, and command disturbances |
| **Approach** | Local PPO/network implementation, public wrappers, and two legible comparators |
| **Evidence** | Same-axis, same-budget evaluation over 50 episodes × 3 seeds × 4 scenarios |
| **Constraints** | Published baseline, pinned setup, under-15-minute reproduction target, two-minute demo |
| **Honesty & Trajectory** | Raw runs, the latency failure, seed spread, compute, limitations, and next steps stay visible |

## Quickstart

Requirements: Python 3.11–3.13 and a Unix-like shell. A CPU is sufficient; GPU acceleration is
optional.

```bash
git clone https://github.com/Thenextmillionare/Wattr-RL-Tech.git
cd Wattr-RL-Tech
make setup
make smoke
make evaluate
make report
```

After cloning and entering the repository, the judge-facing clone-to-evaluation workflow is:

```bash
make setup && make evaluate && make report
```

Committed reported checkpoints make judge evaluation independent of a full retrain. `make smoke` is the
fast plumbing check. `make reproduce` is the longer audit workflow: retrain every declared seed,
evaluate all methods, and rebuild the report artifacts. Clone-to-evaluation must stay under 15
minutes on the disclosed reference machine; full retraining time is measured and reported
separately in [the submission report](docs/SUBMISSION.md).

To rerun evaluation and rebuild the report after checkpoints exist:

```bash
make evaluate
make report
```

The underlying commands are also available directly:

```bash
# Custom PPO, one seed
.venv/bin/python -m control_lab.train \
  --config configs/competition.json \
  --seed 7 \
  --output-dir artifacts/checkpoints

# Stable-Baselines3 PPO baseline, one seed
.venv/bin/python -m control_lab.train_sb3 \
  --config configs/competition.json \
  --seed 7 \
  --output-dir artifacts/checkpoints

# Fixed 50-episode evaluation protocol
.venv/bin/python -m control_lab.evaluate \
  --config configs/competition.json \
  --checkpoint-dir artifacts/checkpoints \
  --output artifacts/results/evaluation.csv

# Tables and plots from machine-readable results
.venv/bin/python -m control_lab.report \
  --results artifacts/results/evaluation.csv \
  --training-dir artifacts/checkpoints \
  --output artifacts/report

# One visual rollout for the two-minute demo
.venv/bin/python -m control_lab.demo \
  --checkpoint artifacts/checkpoints/ppo_seed7.pt \
  --scenario latency \
  --output artifacts/demo.gif
```

The JSON config is authoritative for budgets, seeds, trainer settings, episode horizon, and
scenario parameters; the CLI constructs environments from those values. Do not compare runs after
changing the config without labelling the new run separately.

## Benchmark contract

The base task is Gymnasium `Pendulum-v1`. Each policy observes the same three-dimensional state
representation and emits one bounded torque action. All learned methods train for 1,024,000
environment steps per seed with the same 200-step episode horizon.

| Scenario | Declared intervention | Why it matters |
|---|---|---|
| `nominal` | Unmodified task dynamics | Measures in-distribution control |
| `latency` | Applied torque delayed by one environment step; queue starts at zero | Tests tolerance to command delay |
| `sensor_dropout` | Hold the last delivered observation at steps 25, 75, 125, and 175 | Tests intermittent sensing |
| `impulse` | Add `+1.0` to the requested torque at step 100, then clip to action bounds | Tests recovery from a sudden command disturbance |

The exact implementation and parameters live in
[`configs/competition.json`](configs/competition.json). Evaluation uses 50 episodes for each of
three independently trained seeds (`7`, `42`, `2026`). Evaluation seeds begin at `20000` and are
kept separate from training seeds.

For learning curves only, both PPO methods run 10 nominal diagnostic episodes at step 0 and every
102,400 training steps using a separate seed stream beginning at `5000`. Those rollouts never enter
the optimizer or select a checkpoint. Their environment interactions and runtime are counted
separately from the 1,024,000-step training budget.

### Fair-comparison rules

For the two PPO implementations, the following remain fixed:

- observation and action spaces;
- reward function and termination/truncation rules;
- total environment interactions;
- network widths (`64 × 64`) and the declared optimizer settings where the APIs permit a direct
  match;
- training seeds, evaluation seeds, evaluation episodes, and perturbation schedule;
- deterministic evaluation actions.

The classical controller receives the same observations, action bounds, scenarios, and evaluation
episodes. Training steps are not applicable because it does not learn from rollouts. Differences
that cannot be exactly equated between libraries must be disclosed in the generated report.

This is a controlled implementation comparison, not a bit-identical PPO ablation. Rollout length,
initial log standard deviation, numeric value-clip setting, widths, major optimizer settings, and
step budget are aligned. Three material differences remain. The custom path uses a
tanh-transformed distribution while SB3 uses its standard Gaussian/action-bound handling; the
custom critic applies half the maximum of unclipped and clipped squared error while SB3 applies
MSE after clipping its value prediction; and the trainers do not consume paired initial-state RNG
streams. A shared numeric `vf_coef` therefore does not make the critic objectives loss-scale
identical.

## What is measured

For every evaluated method/run/scenario, the evaluator records episode return, episode length,
action RMS, mean absolute action, and action-saturation fraction. Reports aggregate these raw rows
without hiding low-return episodes. Pendulum-v1 defines no official binary success criterion, so
this benchmark intentionally does not invent or report a success rate.

| Method | Nominal episodic return | Latency return | Dropout return | Impulse return |
|---|---:|---:|---:|---:|
| Custom PPO | −147.93 ± 5.55 | −310.15 ± 126.99 | −147.95 ± 5.56 | −147.94 ± 5.55 |
| Stable-Baselines3 PPO | −358.24 ± 311.13 | −404.51 ± 359.93 | −359.71 ± 313.60 | −359.76 ± 313.74 |
| Energy-shaping PD | −144.92 | −151.68 | −144.93 | −144.93 |

| Method | Training env steps / seed | Evaluation action RMS | Saturation fraction | Mean training wall-clock / seed |
|---|---:|---:|---:|---:|
| Custom PPO | 1,024,000 | 0.901 | 0.11% | 482.05 s |
| Stable-Baselines3 PPO | 1,024,000 | 0.727 | 4.94% | 411.30 s |
| Energy-shaping PD | N/A—no training | 0.581 | 7.30% | N/A—no training |

Return cells for learned methods show mean ± sample standard deviation across three trained-seed
means. The deterministic PD controller has no training-seed error bar. Action RMS and saturation
fraction cover the full declared evaluation grid; scenario-specific values stay in the generated
report.

The central failure is equally important: one-step actuation latency moved custom PPO from
−147.93 nominal to −310.15 ± 126.99 and raised its action RMS from 0.645 to 1.657. That warrants
latency-aware training next; it is not hidden behind the stronger nominal result.

![Labelled latency rollout from a reported checkpoint](artifacts/demo.gif)

The table will only be populated from committed machine-readable artifacts. Learned-policy results
will be reported across all three seeds, with dispersion—not as a selected best run. The classical
reference is reported over its held-out episode set without pretending it has training-seed
variation. See
[Submission](docs/SUBMISSION.md), [Model card](MODEL_CARD.md), and [Data card](DATA_CARD.md).

## From-scratch PPO

The custom implementation uses PyTorch tensor operations and distributions, but no packaged RL
optimizer. Its actor-critic update includes:

1. rollout collection from the declared environment;
2. Generalized Advantage Estimation (GAE-λ);
3. normalized minibatch advantages;
4. the clipped PPO policy surrogate;
5. a clipped value objective;
6. a tanh-squashed diagonal Gaussian policy with the action-Jacobian correction;
7. entropy estimation, optimizer steps, and gradient-norm clipping.

The implementation is intentionally compact enough to audit. Stable-Baselines3 appears only as
the published comparison implementation, not inside the custom trainer. More detail is in
[Architecture](docs/ARCHITECTURE.md).

## Repository map

```text
configs/                  fixed smoke and competition protocols
src/control_lab/          environment, agents, training, evaluation, reporting
tests/                    unit, contract, and smoke tests
artifacts/                generated checkpoints, raw results, plots, and demo (gitignored as noted)
docs/ARCHITECTURE.md      system and evaluation design
docs/ALGORITHM_WALKTHROUGH.md  code-first network, GAE, loss, and diagnostics tour
docs/WRITEUP.md           concise five-pillar competition write-up
docs/SUBMISSION.md        judge-facing evidence and rules checklist
docs/NEGATIVE_RESULTS.md  pre-final under-training result and held-out-seed rotation
docs/VIDEO_SCRIPT.md      two-minute demo storyboard
docs/DISCLOSURE_BOUNDARY.md
MODEL_CARD.md             intended use and model limitations
DATA_CARD.md              simulator-rollout provenance
CITATIONS.md              research and software attribution
```

## Reproducibility and compute honesty

- The full reported Python 3.13 dependency graph is pinned in `requirements-lock.txt`, and setup/CI
  install from it before installing the project without dependency re-resolution.
- Training and evaluation seeds are explicit.
- Learning-curve seeds (`5000+`) and final evaluation seeds (`20000+`) are disjoint.
- The smoke config exercises the same path with fewer steps.
- Raw per-episode outputs are retained alongside aggregate tables.
- Automatic metadata records device type, machine architecture, operating system, Python, and
  package versions. The reported run used an 8-core Apple M3 CPU, 16 GB RAM, macOS 14.6 arm64,
  Python 3.13.9, and no GPU. Peak memory was not measured.
- Training interactions, diagnostic learning-curve interactions, and final evaluation interactions
  are counted separately.
- Certified competition evaluation rejects missing or unexpected checkpoints, stale config
  fingerprints, duplicate seeds, and an incomplete method/seed/scenario/episode grid.
- The official reproduction script trains and validates in a unique staging directory. It promotes
  checkpoints only after all declared runs and reports succeed, so an interruption cannot mix old
  and new final seeds.
- The under-15-minute target applies to the judge-facing setup/evaluation/report path. Full
  retraining is a longer audit and is timed separately.
- From a clean working tree with the pip cache disabled, locked setup, all 1,400 evaluation
  episodes, and report generation took 108.75 seconds on the disclosed Apple M3 machine.

Measure the final claim outside the Python processes so dependency setup is included:

```bash
/usr/bin/time -p sh -c 'make setup && make evaluate && make report'
/usr/bin/time -p make reproduce
```

## Scope and limitations

- This is a low-dimensional simulation benchmark, not evidence of safe real-world control.
- The disturbances are simple and declared; they do not span all forms of model mismatch.
- Three seeds are useful for a challenge artifact but too few for broad scientific conclusions.
- Pendulum reward is a proxy for control quality, not a business or product metric.
- A visually convincing rollout is not evidence; the fixed multi-seed evaluation is the evidence.
- The smaller pre-final budget and resulting seed-partition rotation are disclosed in
  [Negative results](docs/NEGATIVE_RESULTS.md).

Do not deploy a checkpoint from this repository to physical machinery or a safety-critical system.

## Challenge submission

This repository is prepared for the Griffin reinforcement-learning track of the Launchpad
Challenge. The submission deadline is **2 August 2026, 23:59 Singapore time (SGT, UTC+8)**. The
two-minute demo plan and the reproducibility checklist are kept in `docs/` so the public repository
and the submitted claims remain aligned.

The form-ready, sub-1,000-word response is [the five-pillar write-up](docs/WRITEUP.md).

## Contributing and security

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a change. Please report security concerns
using [SECURITY.md](SECURITY.md), and do not attach private or production material to an issue.

## Licensing and attribution

The root [LICENSE](LICENSE) grants Launchpad organisers and matched judges a narrow evaluation right
and reserves all other rights. It is not an open-source licence and cannot technically prevent
copying of anything disclosed; keeping the repository private and disclosing only clean-room,
public-domain methods remains the primary protection. Third-party research and software
attribution is listed in [CITATIONS.md](CITATIONS.md).
