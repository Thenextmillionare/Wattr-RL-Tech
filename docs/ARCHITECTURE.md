# Architecture

## Design goal

The system is built around one constraint: every important claim should trace to a small piece of
code, a versioned configuration value, and a machine-readable result. The benchmark is intentionally
single-process and simulator-first so a reviewer can reproduce the full path on ordinary hardware.

```mermaid
flowchart LR
    C["Versioned JSON config"] --> E["Pendulum environment + scenario wrapper"]
    E --> P["Custom PPO trainer"]
    E --> S["Stable-Baselines3 PPO baseline"]
    E --> D["Energy-shaping PD reference"]
    P --> K["Checkpoints + training history"]
    S --> K
    K --> V["Fixed evaluator"]
    D --> V
    E --> V
    V --> R["Per-episode results"]
    R --> G["Tables, plots, and demo assets"]
```

## Component responsibilities

| Component | Responsibility | Must not do |
|---|---|---|
| Configuration | Define environment, budgets, seeds, PPO settings, and disturbances | Change silently between methods |
| Environment factory | Create seeded nominal or perturbed tasks with a common API | Branch on the policy identity |
| Custom PPO | Collect rollouts, estimate advantages, optimize actor and critic | Call a packaged RL trainer |
| SB3 baseline | Provide a published PPO implementation for comparison | Receive a larger step budget |
| Classical controller | Produce bounded torque from interpretable feedback | Learn from evaluation episodes |
| Evaluator | Run the fixed episode grid and preserve raw records | Select the best seed or tune checkpoints |
| Reporter | Derive aggregates and figures from raw records | Hand-edit numerical results |
| Demo renderer | Visualize one labelled rollout | Stand in for the multi-seed evaluation |

## Runtime flow

### 1. Resolve a protocol

The command loads either `configs/smoke.json` or `configs/competition.json`. The config defines the
evaluation horizon, environment-step budget, network widths, PPO hyperparameters, training seeds,
learning-curve seed stream, final evaluation seed stream, episode count, and declared scenario
parameters. The CLI constructs the wrapper scenarios and episode horizon from the active config. A
semantic config fingerprint accompanies the custom checkpoint, every training-metadata sidecar,
and certified evaluation; SB3 checkpoint identity is paired with its validated sidecar.

### 2. Construct the environment

`make_env(scenario, seed)` creates the same Pendulum-v1 observation and action contract for all
methods. Scenario wrappers modify timing or dynamics without exposing the policy identity:

- `nominal`: no additional intervention;
- `latency`: delay the applied torque by one transition, initializing the queue with zero torque;
- `sensor_dropout`: hold the last delivered observation at transitions 25, 75, 125, and 175 while
  the simulator continues normally;
- `impulse`: add `+1.0` to the requested torque at transition 100, then clip the applied action to
  the environment bounds.

The wrapper preserves the public observation/action spaces, clips requested and perturbed actions
to the environment bounds, and delegates reward, termination, and truncation to the common task
contract.

### 3. Train a custom PPO policy

The custom path contains the complete agent-environment loop:

```mermaid
sequenceDiagram
    participant Env as Environment
    participant AC as Actor-Critic
    participant Buf as Rollout Buffer
    participant Opt as PPO Update
    loop For each rollout step
        Env->>AC: observation
        AC->>Env: squashed bounded action
        Env-->>Buf: next observation, reward, terminated, truncated
        AC-->>Buf: value and log probability
    end
    Buf->>Opt: GAE advantages and returns
    loop Update epochs and minibatches
        Opt->>AC: clipped policy/value gradients
    end
```

#### Network

The competition config uses hidden widths `[64, 64]` with tanh nonlinearities. The actor produces
the location and scale parameters of a diagonal Gaussian. A tanh transform maps samples into the
bounded action interval. The critic estimates the scalar state value.

#### Action log probability

For a pre-squash action `u` and squashed action `a = tanh(u)`, PPO ratios must use the transformed
log probability. The implementation includes the change-of-variables correction for `tanh` rather
than treating the bounded action as an unsquashed Gaussian draw. Numerical stabilizers are applied
near the action bounds. Rollouts retain the original pre-squash latent and updates evaluate that
same latent; they never reconstruct it from a rounded boundary action.

#### Advantage and update

The rollout is converted into GAE-λ advantages with separate handling for true termination and time
limit truncation. Advantages are normalized per optimization batch. PPO performs multiple shuffled
minibatch epochs with:

- clipped probability-ratio policy objective;
- clipped value-loss objective;
- configured entropy contribution;
- global gradient-norm clipping;
- loss, KL, clipping, entropy, and explained-variance metrics for diagnostics.

No pretrained model or offline trajectory dataset is used.

At step 0 and every 102,400 training steps, a diagnostic learning-curve evaluation runs for 10
nominal episodes. It uses seeds beginning at `5000`, performs no optimizer update, and cannot select
the final checkpoint. Its interactions and runtime are stored separately from the 1,024,000-step
training budget.

### 4. Train the published baseline

The Stable-Baselines3 command receives the same nominal training environment, total environment
steps, policy widths, seeds, and directly comparable PPO hyperparameters. Library-specific defaults
that cannot be made identical are captured in output metadata and disclosed in the report. The
baseline is never imported by the custom trainer.

### 5. Evaluate without learning

The evaluator loads the final checkpoint for each training seed and disables training. It runs each
method over a fixed grid:

```text
Learned method: 3 training seeds × 4 scenarios × 50 episodes = 600 episodes
Classical reference: 4 scenarios × 50 episodes = 200 episodes
```

Learned policies use deterministic evaluation actions. Final evaluation seeds start at `20000` and
are separate from both training and the `5000+` learning-curve stream. Each raw record carries
sufficient keys to recover its method, checkpoint, training seed, evaluation seed, scenario,
episode index, return, length, action RMS, mean absolute action, and saturation fraction.

The reporter aggregates all rows. It must not drop low-return episodes, failed seeds, or incomplete
runs without making that exclusion visible.

Pendulum-v1 provides no official binary success criterion. The reporter therefore leaves success
rate undefined and uses continuous episodic-return and action-use metrics rather than introducing a
submission-specific threshold.

## Fairness boundaries

### Fixed across learned methods

- state and action axes;
- reward and horizon;
- nominal training task;
- 1,024,000 environment interactions per training seed;
- network widths where supported;
- training seed list;
- evaluation scenarios, seeds, and episode count;
- checkpoint-selection rule: final checkpoint, with no evaluation-set tuning.

### Expected differences

- library internals and numeric implementation details;
- optimizer/kernel overhead and therefore wall-clock time;
- custom tanh-transformed actions versus SB3’s standard Gaussian/action-bound handling;
- custom half-max-of-clipped/unclipped critic MSE versus SB3’s clipped-prediction MSE convention,
  so the same numeric value coefficient is not identical critic-loss scaling;
- exact entropy calculation and advantage batching;
- training reset/random-number streams, which use the same seed labels but are not paired across
  implementations.

These differences are limitations to disclose, not reasons to retune only one method.

### Not applicable to the classical reference

The energy-shaping PD controller has no network, rollout buffer, optimizer, or training step budget.
It shares the evaluation contract, not the learning contract. The current scorecard represents it
as one `not_applicable` run; that count must not be interpreted as a trained seed.

## Artifact flow

Generated outputs are organized so conclusions can be traced backward:

```text
artifacts/
├── checkpoints/      final model files and metadata
├── results/          raw per-episode records
├── report/           aggregate tables and plots
└── demo.gif          labelled visual rollout
```

The exact filenames are defined by the CLI implementation. A report is valid only when its inputs
are retained or reproducibly regenerated.

## Determinism and reproducibility

The project seeds Python-facing random state, NumPy, PyTorch, the Gymnasium environment, and action
spaces where applicable. Determinism is best effort across operating systems and PyTorch kernels;
bit-for-bit identity is not promised. Statistical reproducibility means the full declared seed grid
can be rerun and inspected.

Pinned dependencies and a smoke protocol reduce installation and contract failures. The
judge-facing command measures wall time from a clean clone through evaluation/reporting using the
committed reported checkpoints. The challenge requirement is under 15 minutes on the disclosed
reference machine; full retraining is timed and disclosed separately.

Run metadata counts training interactions, interim diagnostic interactions, and final evaluation
interactions separately. The final clone-to-evaluation claim comes from an outer timer around
setup/evaluation/reporting, while the training-budget comparison uses only optimizer-facing
environment steps.

## Failure handling

- Invalid scenario names, action shapes, bounds, or checkpoint formats cause visible errors.
- Certified competition evaluation checks exact learned checkpoint seeds, matching training
  metadata/config fingerprints, duplicate or unexpected learned-seed checkpoints, and the full
  result grid before writing the episode CSV. The small smoke protocol intentionally disables
  full-grid certification.
- Full reproduction trains, evaluates, and reports in a unique staging directory. Only a complete,
  validated checkpoint set is promoted; interrupted runs keep partial artifacts separate from
  final results.
- Scenario names and parameters are validated and used to construct the wrapper before rollout.
- Evaluation performs no optimizer step and writes no checkpoint.

## Security and disclosure architecture

The project has no reason to access production services, credentials, private datasets, or internal
repositories. Inputs are local configs and model files; outputs are local artifacts. Any future
network or private-system integration is outside this repository’s scope and should not be added to
the challenge branch. See [DISCLOSURE_BOUNDARY.md](DISCLOSURE_BOUNDARY.md) and
[`SECURITY.md`](../SECURITY.md).
