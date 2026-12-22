# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone both repos as siblings:

```bash
mkdir supermimic_ws && cd supermimic_ws
git clone git@github.com:HybridRobotics/supermimic.git
git clone git@github.com:HybridRobotics/mjlab_research.git
cd supermimic
```

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Independent Research Fork (`trust` branch)

This fork extends upstream SuperMimic for independent research on first-order world-model policy gradients, gradient trust, and physical disturbances (pushes, command latency, payload mass, and torque-limit randomization):

- [docs/READING_GUIDE.md](docs/READING_GUIDE.md): architecture walk, `trust` branch extensions, CLI conventions, and reading order.
- [colab/run.ipynb](colab/run.ipynb): end-to-end Colab / cluster notebook for training, deterministic evaluation, gradient trust diagnostics, matched PPO baselines, and Monte Carlo stress sweeps.
- Key scripts on `trust`:
  - `src/supermimic/scripts/train.py`: supports DMO (`--runner.states-from sim`), per-rollout gradient capping (`--runner.policy.rollout-cap 10`), and opt-in disturbance / DR flags.
  - `src/supermimic/scripts/evaluate.py`: deterministic clip scoring and structured disturbance stress sweeps (`--stress-sweep True`).
  - `src/supermimic/scripts/grad_trust.py`: simulator gradient-trust diagnostics across norm bands, contact phases, and critic value terciles.
  - `src/supermimic/tasks/ppo_matched_cfg.py`: matched model-free PPO tasks (`SuperMimic-Matched-PPO-G1`, `SuperMimic-Matched-PPO-DR-G1`).

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
