# Judge Walkthrough: From Interaction to PPO Update

This is the short, code-first route through the implementation. It is designed for a live review
or a 25-second segment in the demo; every named component is local source, not a packaged RL
trainer.

## 1. Actor and critic

Open `src/control_lab/model.py` at `ActorCritic`. Separate two-layer MLPs map the public
three-value Pendulum observation to:

- a Gaussian policy mean and learned log standard deviation; and
- one scalar state-value estimate.

The sampled Gaussian latent is passed through `tanh` and scaled to the action bounds. The rollout
retains that pre-squash latent so the PPO likelihood ratio can be reevaluated without numerically
inverting a saturated action.

## 2. Rollout and GAE

Open `src/control_lab/ppo.py` at `collect_rollout`, then `compute_gae`. The trainer records rewards,
done flags, values, actions, pre-squash latents, and old log probabilities. It computes

`delta_t = reward_t + gamma * next_value_t * nonterminal_t - value_t`

and accumulates those residuals backward with `gamma * lambda`. Time-limit truncations bootstrap
from the final value; true terminations do not.

## 3. Clipped update and live diagnostics

Open `PPOTrainer.update`. The policy loss takes the larger penalty from the unclipped likelihood
ratio and the ratio clipped to `1 ± epsilon`. The critic takes the larger of unclipped and
value-clipped squared error, with the explicit half-MSE convention. The combined loss then applies
the configured value and entropy coefficients before gradient-norm clipping.

Point to `values_to_record` while explaining the live diagnostics: total loss, policy loss, value
loss, entropy, approximate KL, and clip fraction. Every update summary is written to
`ppo_seed*_training.json`; the learning-curve points and wall clocks are in the same sidecar.

## 4. Evaluation boundary

Open `src/control_lab/evaluate.py` at `run_evaluation`. Evaluation loads frozen checkpoints,
verifies config and checkpoint identity, applies the same held-out episode seeds to every method,
and rejects an incomplete certified grid. There is no optimizer call in the evaluation path.

## 5. One-sentence limitation

The SB3 comparison matches the public task, axes, budget, major numeric settings, seeds, and
evaluation harness, but it is not a bit-identical ablation. Bounded-action handling, training RNG
streams, and the precise critic-loss convention remain disclosed implementation differences.
