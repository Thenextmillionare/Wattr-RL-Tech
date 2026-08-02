# Citations and Attribution

This project implements a compact public benchmark; it does not claim to have invented PPO, GAE,
Pendulum, energy shaping, PyTorch, or Stable-Baselines3. The sources below define the research and
software context.

## Research

### Proximal Policy Optimization

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). “Proximal Policy
Optimization Algorithms.” arXiv:1707.06347.
<https://arxiv.org/abs/1707.06347>

Used for the clipped on-policy objective and multi-epoch minibatch update design.

### Generalized Advantage Estimation

Schulman, J., Moritz, P., Levine, S., Jordan, M., and Abbeel, P. (2015). “High-Dimensional
Continuous Control Using Generalized Advantage Estimation.” arXiv:1506.02438.
<https://arxiv.org/abs/1506.02438>

Used for the bias/variance-controlled advantage estimator in the custom PPO trainer.

### Reinforcement-learning foundations

Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, second edition.
MIT Press.
<http://incompleteideas.net/book/the-book-2nd.html>

Used as general background for value functions, policy gradients, and agent-environment evaluation.

### Pendulum control and energy shaping

Tedrake, R. *Underactuated Robotics*, “The Simple Pendulum” chapter.
<https://underactuated.csail.mit.edu/pend.html>

Used as conceptual background for the interpretable energy-shaping reference controller. The exact
public controller used in this benchmark is implemented and parameterized in this repository.

## Software

### Gymnasium / Pendulum-v1

Farama Foundation. “Pendulum” environment documentation.
<https://gymnasium.farama.org/environments/classic_control/pendulum/>

Provides the public simulator, observation/action contract, reward, and base dynamics.

### Stable-Baselines3

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., and Dormann, N. (2021).
“Stable-Baselines3: Reliable Reinforcement Learning Implementations.” *Journal of Machine Learning
Research*, 22(268), 1–8.
<https://jmlr.org/papers/v22/20-1364.html>

Stable-Baselines3 PPO is the published implementation baseline. It is not called by the custom PPO
trainer.

### PyTorch

Paszke, A., et al. (2019). “PyTorch: An Imperative Style, High-Performance Deep Learning Library.”
*Advances in Neural Information Processing Systems 32*.
<https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library>

Provides tensor operations, automatic differentiation, distributions, neural-network layers, and
optimization primitives.

### NumPy

Harris, C. R., et al. (2020). “Array programming with NumPy.” *Nature*, 585, 357–362.
<https://doi.org/10.1038/s41586-020-2649-2>

Used for numerical utilities and result handling.

### Matplotlib

Hunter, J. D. (2007). “Matplotlib: A 2D Graphics Environment.” *Computing in Science &
Engineering*, 9(3), 90–95.
<https://doi.org/10.1109/MCSE.2007.55>

Used to generate report figures and demo assets.

## Challenge source

The Launchpad Challenge, public challenge page.
<https://boardingpass.work/experience/challenges/the-launchpad-challenge>

The repository’s submission checklist reflects the Griffin reinforcement-learning track details
available to the entrant, including the from-scratch implementation requirement, published
baseline, fixed multi-seed evaluation, compute disclosure, reproducibility target, two-minute demo,
and the 2 August 2026 23:59 SGT deadline. If the live rules change, the submission must follow the
official page and record the resulting repository revision.

## Implementation attribution matrix

| Component | Origin | How it is used |
|---|---|---|
| Custom PPO trainer | Local implementation informed by PPO and GAE papers | Primary method under evaluation |
| Actor-critic network | Local PyTorch implementation | Primary policy and value estimator |
| Pendulum dynamics/reward | Gymnasium | Public benchmark environment |
| Robustness wrappers | Local implementation | Declared latency, dropout, and impulse scenarios |
| SB3 PPO | Stable-Baselines3 package | Published implementation baseline only |
| Energy-shaping PD | Local implementation informed by standard control references | Interpretable non-learning reference |
| Tables/plots | Local CSV reporting code and Matplotlib | Derive presentation artifacts from raw rows |

## Reuse notes

- The full reported Python 3.13 environment is pinned in `requirements-lock.txt`; third-party
  licences remain with their authors.
- Contributors must add a citation and licence note before introducing a new algorithm, code sample,
  environment, asset, or dataset.
- Conceptual influence is cited even when code is independently implemented.
- No source in a private repository or non-public document may be used to create a public file.
