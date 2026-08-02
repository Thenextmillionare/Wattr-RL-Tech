# Two-Minute Demo Script

## Recording rule

Maximum duration: **2:00**. Record only this public repository, its generated plots, and its
simulator demo. Use a clean terminal window and keep all private applications, paths, notifications,
and unrelated repositories out of frame.

Do not record until `make reproduce` has completed. Replace bracketed result fields only with values
copied from the generated report. If a value is unavailable, say “not yet measured” rather than
inventing it.

## Timed storyboard

| Time | On screen | Spoken script |
|---|---|---|
| 0:00–0:12 | Title, then a pendulum recovering from a labelled disturbance | “A controller can look intelligent in the exact world it trained in. The harder question is what happens one step late, with missing sensing, or after a sudden shove.” |
| 0:12–0:28 | Four scenario icons or a 2×2 plot: nominal, latency, dropout, impulse | “Wattr RL Control Lab is a standalone clean-room benchmark for that question. It trains on Pendulum, then freezes the policy and evaluates four declared scenarios. It uses only public simulation—no production code or private data.” |
| 0:28–0:55 | Live code tour: `ActorCritic` in `model.py`, `compute_gae` and `PPOTrainer.update` in `ppo.py`, then one `update_history` record | “The main agent is PPO implemented here from scratch. These are the separate actor and critic. Here the temporal-difference residuals accumulate backward into generalized advantages. Here the live ratio is clipped, the value error is clipped, the losses are combined, and gradient norm is bounded. Each update records loss, entropy, approximate KL, and clip fraction. PyTorch supplies tensors and gradients—not the RL trainer.” |
| 0:55–1:09 | Show the comparison table headings and config | “We compare with published Stable-Baselines3 PPO and an interpretable energy-shaping controller. Both learned methods get the same public task, axes, one million twenty-four thousand training steps, and three seeds; remaining implementation differences are disclosed.” |
| 1:09–1:25 | Run or replay the latency/impulse GIF with scenario and seed overlay | “This rollout is illustration, not evidence. Each learned method gets six hundred held-out episodes. The deterministic reference gets the same fifty starts per scenario without fake seed replication.” |
| 1:25–1:44 | Generated plot/table with uncertainty and all seeds visible | “Across all four scenarios, custom PPO returned minus 188.49, versus minus 370.55 for SB3; PD remained stronger at minus 146.61. One-step latency was the clear failure, and every seed remains visible.” |
| 1:44–1:55 | Fresh terminal: `make setup && make evaluate && make report`; show measured timer/compute card | “From a clean working tree with package cache disabled, an Apple M3 reproduced all 1,400 episodes and the report in 108.75 seconds. Full retraining compute is disclosed separately.” |
| 1:55–2:00 | Title card with repository URL | “Small benchmark, visible failures, reproducible evidence. That is the whole point.” |

The result sentence at 1:25 must be rewritten if the measured evidence does not support a concise
comparison. An honest alternative is: “The methods were statistically inconclusive on three seeds;
the repository shows the full spread and the failure cases.”

Use [`ALGORITHM_WALKTHROUGH.md`](ALGORITHM_WALKTHROUGH.md) to rehearse the live code segment. Do not
scroll through unrelated files; land directly on the named symbols and one recorded diagnostic.

## Visual checklist

- [ ] Runtime is 1:50–2:00, never over 2:00.
- [ ] Captions are readable at 1080p and do not cover the pendulum.
- [ ] Every rollout overlay names the method, training seed, evaluation seed, and scenario.
- [ ] Results view includes all three seeds or an aggregate with visible dispersion.
- [ ] No best-run-only chart is presented as the main result.
- [ ] Compute screen shows the measured machine and wall-clock time.
- [ ] Repository URL is judge-accessible and correct.
- [ ] No `TBD`, placeholder, private tab, shell history, environment variable, or unrelated path is
  visible.
- [ ] Audio does not mention or hint at technology outside this repository.
- [ ] Final frame appears long enough to read.

## Pre-record commands

```bash
make setup
make smoke
make evaluate
make report
make demo

.venv/bin/python -m control_lab.demo \
  --checkpoint artifacts/checkpoints/ppo_seed7.pt \
  --scenario latency \
  --output artifacts/demo.gif
```

The generated GIF header already shows method, training seed, evaluation seed, scenario, and step.
Its adjacent `artifacts/demo.json` preserves the same provenance with return and action RMS.

## Backup ending if results are incomplete

Use this only if the final run has not produced a valid full grid:

> “The pipeline and protocol are public, but the full result grid is not complete, so we are not
> claiming a winner. The repository marks the missing evidence explicitly and provides the exact
> reproduction command.”

That is preferable to presenting a smoke run, partial seed, or hand-entered estimate as final.
