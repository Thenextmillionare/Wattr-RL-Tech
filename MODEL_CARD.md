# Model Card: Custom PPO Pendulum Controller

## Model details

| Field | Value |
|---|---|
| Model | Compact continuous-control actor-critic |
| Learning algorithm | Proximal Policy Optimization (PPO), implemented in this repository |
| Version | Package version `0.1.0` |
| Task | Pendulum-v1 swing-up/stabilization under declared simulator disturbances |
| Framework | PyTorch |
| Training source | Online interaction with the public Gymnasium simulator |
| Pretrained inputs | None |
| Production status | Research/challenge artifact only |
| Quantitative status | **Certified 1,400-episode evaluation complete** |

This card describes checkpoints produced by `.venv/bin/python -m control_lab.train`. It does not
describe a Wattr product model or any system outside this repository.

## Intended use

The model is intended for:

- demonstrating a from-scratch PPO implementation on a small continuous-control problem;
- comparing nominal control with recovery under action latency, intermittent sensing, and an
  impulse disturbance;
- teaching, testing, and reviewing reproducible RL evaluation practices;
- generating the public evidence required by this challenge submission.

## Out-of-scope use

The model is not intended for:

- control of physical equipment, vehicles, infrastructure, or safety-critical systems;
- product, customer, operational, or financial decision-making;
- claims about real-world robustness, general intelligence, or production readiness;
- inference on inputs that do not follow the Pendulum-v1 state/action contract;
- use as evidence about any separate private technology.

Do not deploy the checkpoint to hardware. A simulation reward is not a safety certificate.

## Inputs and outputs

### Input

The policy consumes the three Pendulum-v1 observation axes:

```text
[cos(theta), sin(theta), angular_velocity]
```

Values follow the Gymnasium observation space; the public scenario wrappers preserve that shape.
The model has no image, text, personal-data, or network input.

### Output

The actor produces one continuous action: a latent Gaussian value is tanh-squashed and affine-mapped
to the environment’s bounded torque interval. During training, actions are sampled from that
transformed distribution. During evaluation, the policy uses its deterministic transformed mean.

## Architecture

The competition configuration uses separate actor and critic MLPs with hidden widths `[64, 64]`
and tanh activations. The actor parameterizes a diagonal Gaussian before action squashing; the
critic estimates a scalar state value. The implementation includes the tanh change-of-variables
correction when calculating action log probabilities and stores pre-squash latent actions so PPO
updates remain likelihood-consistent at finite-precision action saturation.

The public configuration is authoritative for exact hyperparameters. No pretrained encoder,
external model service, or private checkpoint is used.

## Training

### Learning signal

Training is fully on-policy. Pendulum-v1 supplies the next observation, scalar reward, and episode
termination/truncation signal after each bounded action. No human labels or offline demonstrations
are used.

### Algorithm

The repository’s PPO trainer performs:

- rollout collection;
- Generalized Advantage Estimation with `gamma = 0.99` and `lambda = 0.95`;
- minibatch advantage normalization;
- clipped policy and value objectives with clip coefficient `0.2`;
- 10 update epochs with minibatches of 64;
- Adam-style optimization at learning rate `3e-4`;
- entropy measurement/contribution as configured;
- global gradient clipping at norm `0.5`.

### Training budget

Each competition checkpoint trains for 1,024,000 environment steps on the nominal task. Three
independent runs use seeds `7`, `42`, and `2026`. The smoke config is for pipeline validation only
and must not be reported as competition performance.

Ten-episode nominal learning-curve checks run at step 0 and every 102,400 training steps with a
separate seed stream beginning at `5000`. These checks do not update the model or choose the final
checkpoint. Their interactions and runtime are accounted for separately.

### Compute

Training and evaluation used an 8-core Apple M3 CPU, 16 GB RAM, macOS 14.6 arm64, Python 3.13.9,
and no GPU. Mean per-seed run time was 482.05 seconds for custom PPO. The populated-environment
certified evaluation, report, and demo took 53.94 seconds. From a clean working tree with the pip
cache disabled, locked setup, all 1,400 episodes, and report generation took 108.75 seconds.

## Evaluation

### Protocol

Each final checkpoint is evaluated without further optimization in four scenarios:

1. nominal dynamics;
2. one-transition actuation latency, with the delay queue initialized to zero torque;
3. hold-last-observation sensor dropouts at transitions 25, 75, 125, and 175;
4. a `+1.0` torque-command impulse at transition 100, clipped to the action bounds.

For each of three training seeds, the evaluator runs 50 episodes per scenario using a final
evaluation seed stream beginning at `20000`, disjoint from the learning-curve stream. That yields
600 evaluation episodes for the custom PPO method. Raw episode returns, lengths, action RMS, mean
absolute action, and saturation fractions are retained before aggregation.

### Comparators

- Stable-Baselines3 PPO with the same environment-step budget, observation/action axes, seed grid,
  and evaluation harness;
- an energy-shaping PD controller with the same observation/action and evaluation contract but no
  training budget.

### Results

Pendulum-v1 has no official binary success criterion. Success rate is intentionally omitted rather
than defined after seeing results.

| Scenario | Mean return across seeds | Dispersion | Action RMS | Saturation fraction |
|---|---:|---:|---:|---:|
| Nominal | −147.93 | 5.55 | 0.645 | 0.11% |
| Action latency | −310.15 | 126.99 | 1.657 | 0.11% |
| Sensor dropout | −147.95 | 5.56 | 0.646 | 0.11% |
| Impulse | −147.94 | 5.55 | 0.656 | 0.11% |

| Item | Custom PPO value |
|---|---:|
| Training environment steps / seed | 1,024,000 |
| Training wall-clock / seed | 482.05 s mean; 466.38–511.49 s observed range |

Return dispersion is the sample standard deviation across the three trained-seed means. The report
includes all seeds. Latency is a measured weakness, not evidence of real-world robustness.

## Limitations

- The state is fully structured and low dimensional; no perception problem is present.
- Training occurs only under nominal simulator dynamics.
- The declared disturbances cover a few failure modes, not the full space of delays, noise,
  parameter shifts, or adversarial inputs.
- Three seeds are insufficient for a strong general scientific claim.
- PPO is sensitive to initialization and hyperparameters; a 1,024,000-step budget may produce
  variable learning outcomes.
- Deterministic evaluation does not reveal the full stochastic policy distribution.
- Equal environment steps do not imply equal wall-clock compute across implementations.
- Pendulum’s continuous return and action-use metrics have no direct physical safety interpretation.

## Safety and ethics

The model acts only in a local physics simulator and is not trained on people or personal data.
Its principal misuse risk is overclaiming: treating a small simulated result as evidence about a
real system. Documentation and demo material must preserve the distinction.

Checkpoint files can be unsafe when loaded from untrusted sources because model serialization
formats may contain executable objects. Load only checkpoints generated by this repository in a
trusted environment; see `SECURITY.md`.

## Reproducibility

```bash
make setup
make smoke
make evaluate
make report
```

`make reproduce` is the longer independent audit: it retrains every declared seed, then evaluates
and reports. `make evaluate` uses the committed checkpoints.

The model must be accompanied by its config fingerprint, training seed, dependency versions, and
evaluation artifacts. A checkpoint without that metadata is not a valid submission result.

## Disclosure

This model was created for a self-contained public benchmark. It contains no customer data,
production weights, or private service dependency. See `docs/DISCLOSURE_BOUNDARY.md`.
