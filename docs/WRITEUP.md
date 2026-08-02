# Wattr RL Control Lab — Launchpad Write-up

## Problem

A controller can look capable in exactly the simulator it trained in and still be brittle when a
command arrives late, a sensor reading disappears, or an unexpected input occurs. One polished
rollout cannot answer whether the policy learned control or a fragile timing pattern. We chose
Gymnasium Pendulum-v1 because its three-value observation and one bounded action make the entire
chain inspectable: interaction, credit assignment, policy update, checkpoint, disturbance, and
evaluation. This is a clean-room challenge artifact, not a miniature Wattr product. It contains no
production code, data, model, customer material, or confidential method.

## Approach

The primary method is PPO implemented locally in PyTorch. Separate `64 × 64` actor and critic
networks train from nominal environment interaction. The trainer exposes rollout collection,
time-limit bootstrapping, generalized advantage estimation, normalized advantages, clipped policy
and value objectives, entropy measurement, gradient clipping, and minibatch updates. Its
continuous policy samples a Gaussian latent, applies `tanh`, and includes the transformation
Jacobian in the log probability. The rollout retains the pre-squash latent so PPO evaluates the
same sample even when a float action reaches its bound.

We compare against published Stable-Baselines3 PPO and an interpretable energy-shaping PD
controller. The learned methods share the task, observation/action axes, network widths, major
numeric settings, 1,024,000-step budget, three seeds, and evaluation harness. They are controlled
implementations, not a bit-identical ablation: bounded-action handling, critic-loss convention, and
training RNG streams remain explicitly disclosed differences.

After training, frozen policies face nominal dynamics, one-step actuation latency, four
hold-last-observation dropouts, and one clipped torque impulse. Perturbations live in the public
environment wrapper; no policy knows which scenario is active.

## Evidence

The certified grid contains 1,400 held-out episodes. Each learned method runs 50 episodes for every
combination of three training seeds and four scenarios; the deterministic PD controller runs the
same 50 starts per scenario without fake seed replication. Final seeds `20000–20049` are disjoint
from training and diagnostic-curve seeds. Raw rows, checkpoint hashes, config identity, wall clocks,
plots, and per-update diagnostics are committed.

Across the four-scenario grid, custom PPO returned **−188.49 ± 27.87** across seed means, versus
**−370.55 ± 324.57** for SB3. Custom PPO’s mean was higher in every scenario and much less
seed-sensitive. It did not beat the classical reference, which returned **−146.61** overall.

The most useful result is a failure. Custom PPO was stable under dropout and impulse, but one-step
latency reduced return from **−147.93 ± 5.55** nominal to **−310.15 ± 126.99** and increased action
RMS from 0.645 to 1.657. The chart and demo show that degradation rather than selecting a favourable
rollout. Pendulum has no official binary success threshold, so we do not invent a success rate.

## Constraints

Dependencies, seeds, budgets, scenarios, and commands are pinned. The evaluator rejects missing or
unexpected checkpoints, stale config identities, altered SB3 checkpoint bytes, overlapping seed
partitions, and incomplete grids. A judge can run `make setup && make evaluate && make report` from
a clean clone; full retraining is a separate, longer audit. The reported run used an 8-core Apple
M3 CPU, 16 GB RAM, Python 3.13.9, and no GPU. With the pip cache disabled, clean setup, all 1,400
episodes, and report generation took 108.75 seconds. The two-minute demo follows a code-first
walkthrough of the networks, GAE, loss diagnostics, held-out plot, and labelled rollout.

## Honesty & Trajectory

This low-dimensional simulation does not establish real-world safety, production readiness, or a
Wattr product advantage. Three seeds provide only coarse uncertainty. Equal environment steps do
not equal identical compute, and the PD controller benefits from hand-designed structure.

The evidence changes the next experiment: train with randomized actuation delay, then evaluate on
an unseen sweep of longer and fractional delays while holding the current seed partition untouched.
Only after that should we add parameter shifts and observation noise. The repo preserves the
pre-final under-training decision and evaluation-seed rotation so a reviewer can see how the
protocol evolved. The result is modest by design: a small system whose claims, failures, compute,
and disclosure boundary can all be audited.
