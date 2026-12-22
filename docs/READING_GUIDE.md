# Reading guide

This guide is for someone who knows RL and has read the SuperMimic paper and wants to pick this codebase back up quickly. It covers how the core loop works, what the `trust` branch adds on top of upstream SuperMimic, and which files to read first. References use the form `path:Symbol` (or `path:Class.method`). Paths starting with `src/supermimic/` are in this repo. Paths starting with `mjlab_research/` are in the sibling simulator repo (`../mjlab_research`).

Everything here was verified against the `trust` branch.

## How to run

Use the notebook `colab/run.ipynb` for full GPU runs on Colab or a cluster. It clones both forks (`xSurus/mjlab_research` on `main` and `xSurus/supermimic` on `trust`), installs dependencies with `uv sync --locked --group dev`, runs the unit tests, fetches the 40 LAFAN1 G1 clips from W&B (`surus/supermimic/lafan1-g1-npz:latest`), and launches training, evaluation, gradient-trust diagnostics, matched PPO baselines, and stress sweeps.

Plain training command:

```bash
uv run src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file '<path/to/lafan1/*.npz>' --runner.run-name <name>
```

Available task ids (registered in `src/supermimic/tasks/__init__.py` and `src/supermimic/tasks/ppo_matched_cfg.py`):
- `SuperMimic-GenCoord-G1`: generalized coordinates world model + policy (default).
- `SuperMimic-MaxCoord-G1`: maximal coordinates world model + policy.
- `SuperMimic-Matched-PPO-G1`: model-free PPO matched to `SuperMimic-GenCoord-G1` (nominal physics).
- `SuperMimic-Matched-PPO-DR-G1`: model-free PPO matched to `SuperMimic-GenCoord-G1` (full disturbance randomization).

Training logs to W&B (`wandb_project = "supermimic"` in `SuperMimicRunnerCfg`) and needs `WANDB_API_KEY`. Motions come from a W&B registry by default (`src/supermimic/scripts/train_utils.py:download_registry_motions`) or from `--motion-file`.

The first learning update compiles with `torch.compile` and can print nothing for several minutes on GPU. That is expected and is not a hang.

### CLI flag conventions (`tyro`)

- `train.py` and `evaluate.py` use `mjlab.TYRO_FLAGS` (`FlagConversionOff`, `UsePythonSyntaxForLiteralCollections`). Boolean flags require explicit `True` / `False` (e.g. `--runner.enable-pushes True`, `--stress-sweep True`), and tuple overrides use Python tuple syntax (e.g. `--push-vels "(0.0, 0.5, 1.0, 1.5)"`).
- `grad_trust.py` drops `FlagConversionOff` and `UsePythonSyntaxForLiteralCollections`, so bare flags (`--check-noboot`) and space-separated lists (`--warmup-schedule 0 5 25 100`, `--eps-values 0 0.015 0.05`) are valid there.

## One training iteration

The outer loop is `src/supermimic/runners/supermimic_runner.py:SuperMimicRunner.run`. One loop index is one real environment step for all `num_envs` (4096 by default) plus zero or more learning updates.

1. `src/supermimic/scripts/train.py:main` builds the mjlab env through `src/supermimic/scripts/train_utils.py:create_env` and sets the motion command's `sampling_mode` (the default `return` maps to mjlab's `external` mode). It then constructs `SuperMimicRunner`.
2. Construction runs `src/supermimic/runners/supermimic_runner.py:SuperMimicRunner._init_common`. It calls `build_world_model`, which reads the env's observation sizes, builds the sim context (`src/supermimic/sim_context.py:SimContext.from_env`), the representation (`src/supermimic/representations.py:create_representation`), and the `src/supermimic/models.py:Dynamics` MLP. It also creates the `src/supermimic/replay_buffer.py:ReplayBuffer` and `src/supermimic/learners/wm_learner.py:WorldModelLearner`.
3. `src/supermimic/runners/supermimic_runner.py:SuperMimicRunner._init_policy` builds the actor (`build_actor`, returning `src/supermimic/models.py:MultiEncoderAE`), a critic MLP, and `src/supermimic/envs/world_model_env.py:WorldModelEnv`. The default policy learner is `src/supermimic/learners/policy_learner.py:ActorCriticPolicyLearner`.
4. Collection (`SuperMimicRunner.step`): reads `obs["full_state"]`, converts it with `represent`, reads `sim_ctx`, builds the actor input in `_build_sim_obs_td`, and runs the actor. The simulator gets the actor's action as is (upstream removed collection noise in `7e94b07`). `_step_and_store` steps the real simulator and writes state, action, previous action, motion frame, terminated, truncated, `sim_ctx`, and (when pushes are enabled) `pushed` into the replay buffer.
5. Reset sampling: inside `step`, `src/supermimic/runners/reset_sampling.py:ReturnSampler.record` buffers rewards per motion bin and periodically updates mjlab through `MotionCommand.set_sampling_distribution`.
6. Update schedule: `src/supermimic/runners/supermimic_runner.py:Ratio` decides how many updates follow each step. With defaults that is 4096 / (10 * 2048 * 8) * 16 = 0.4 updates per env step (about one update every 2.5 steps).
7. World model update (`WorldModelLearner.update`): samples 10 windows of 8 steps (batch 2048) from `ReplayBuffer.sample`. `_rollout` runs the dynamics open loop on recorded actions, and `_compute_losses` scores predicted states with per-group weights `1 / nominal_error^2`. When `mask_pushed_windows=True`, steps at and after any `pushed` transition are masked out in a capture-safe way.
8. Policy update (`BpttPolicyLearner.update`): freezes dynamics parameters (`requires_grad_(False)`), draws start states (or replay windows when `states_from="sim"`), and rolls the actor under bfloat16 autocast on CUDA for `horizon` (32) steps through `WorldModelEnv.step`. Sums reward weighted by `(1 - term_prob)`, adds critic bootstrap (`ActorCriticPolicyLearner._bootstrap`), and takes one actor step on the negated return. When `rollout_cap > 0`, runs a second policy-only pass scaling each rollout by `min(1, k * median(G) / G_b)`.
9. Critic update (`ActorCriticPolicyLearner._fit_critic`): fits the critic on detached imagined steps with `gae_returns` (`gamma=0.99`, `lam=0.95`), 5 epochs of 4 minibatches.
10. One imagined step (`WorldModelEnv.step`): calls `Dynamics.forward`, computes soft termination in `_compute_term_prob` (sigmoid over anchor height and tilt errors), and computes reward via `StateRepresentation.compute_wm_reward_from_reference` -> `src/supermimic/utils/tracking_reward.py:tracking_reward`. `_compute_commands` advances the reference frame.
11. Checkpoints: every `save_interval` (1000) loop indices, `run` saves `world_model.pt`, `actor.pt`, and `critic.pt` and uploads them to W&B (`src/supermimic/utils/wandb_artifacts.py:log_model_artifact` keeps the last 5 versions plus every 5th milestone version).

Both updates run as CUDA graphs after three warmup calls (`src/supermimic/learners/learner_utils.py:CapturedUpdate`). Anything added inside `_update_from` or `_train_batch` must avoid host syncs and keep fixed tensor shapes, or capture breaks. Optimizers are Muon on hidden Linear weights and Adam on the rest (`build_optimizers`).

## Research extensions on `trust`

These additions live on `trust` (leaving `main` identical to `upstream/main` and `../mjlab_research` untouched):

| Feature | Where | CLI / Config |
|---|---|---|
| DMO & fresh-start arms | `envs/world_model_env.py:WorldModelEnv.step`, `sample_replay_window`, `runners/supermimic_runner.py` | `--runner.states-from {model,sim,model-fresh}`, `--runner.dmo-hold <int>` |
| Per-rollout gradient cap (arXiv 2611.27648) | `learners/policy_learner.py:BpttPolicyLearner._train_batch`, `cap_weights` | `--runner.policy.rollout-cap 10` (0 disables) |
| Simulator gradient-trust diagnostics | `scripts/grad_trust.py`, `utils/sim_clone.py` | `uv run src/supermimic/scripts/grad_trust.py SuperMimic-GenCoord-G1 --wandb-path ...` |
| Deterministic clip eval & stress sweep | `scripts/evaluate.py` | `uv run src/supermimic/scripts/evaluate.py ... [--stress-sweep True]` |
| Interval pushes + WM push masking + DMO detach | `tasks/env_cfgs.py`, `learners/wm_learner.py`, `envs/world_model_env.py` | `--runner.enable-pushes True`, `--runner.wm.mask-pushed-windows True`, `--runner.detach-pushed-dmo True` |
| Actuator delay + action-history Dynamics | `tasks/env_cfgs.py`, `models.py:Dynamics`, `learners/wm_learner.py`, `envs/world_model_env.py` | `--runner.action-delay-max-lag 3`, `--runner.dynamics-action-history 4` |
| Payload mass, inertia, and effort-scale DR | `tasks/env_cfgs.py`, `sim_context.py` (`BodyMassSpec`, `PseudoInertiaMassSpec`, `EffortScaleSpec`) | `--runner.enable-torso-mass-dr True`, `--runner.enable-whole-body-inertia-dr True`, `--runner.enable-effort-scale-dr True` |
| Matched model-free PPO baselines | `tasks/ppo_matched_cfg.py` | `uv run python -m supermimic.tasks.ppo_matched_cfg SuperMimic-Matched-PPO-{G1,DR-G1} ...` |
| Local motion builder & Colab runner | `colab/build_motions.py`, `colab/run.ipynb` | See `colab/run.ipynb` |

## Reading order

Line counts are from `wc -l` on `trust` (`src/supermimic/` totals 9,338 lines).

| Order | File | Lines | Why |
|---|---|---|---|
| 1 | `src/supermimic/scripts/train.py` | 100 | Entry point, CLI, task selection |
| 2 | `src/supermimic/runners/supermimic_runner.py` | 818 | Config defaults, DMO / Step 5 wiring, main loop, checkpoints |
| 3 | `src/supermimic/envs/world_model_env.py` | 366 | Imagined step, DMO straight-through state swap, termination, reward, start sampling |
| 4 | `src/supermimic/learners/policy_learner.py` | 295 | BPTT, actor-critic objective, per-rollout gradient cap |
| 5 | `src/supermimic/learners/wm_learner.py` | 228 | World model loss, push-window masking, action history |
| 6 | `src/supermimic/models.py` | 266 | `Dynamics` (with optional action history) and `MultiEncoderAE` |
| 7 | `src/supermimic/representations.py` | 784 | GenCoord / MaxCoord state layouts, integration, goals, sensor synthesis |
| 8 | `src/supermimic/utils/tracking_reward.py` | 86 | Differentiable tracking reward |
| 9 | `src/supermimic/sim_context.py` | 513 | Physical DR parameters passed to the world model |
| 10 | `src/supermimic/replay_buffer.py` | 137 | Window sampling across episode boundaries |
| 11 | `src/supermimic/tasks/env_cfgs.py` | 372 | G1 tracking env config and opt-in disturbance helpers |
| 12 | `src/supermimic/tasks/ppo_matched_cfg.py` | 285 | Matched nominal and Full-DR PPO task configs |
| 13 | `src/supermimic/tasks/task_spec.py` | 218 | Motion and velocity goal encoders |
| 14 | `src/supermimic/runners/reset_sampling.py` | 153 | Return-based reset distribution |
| 15 | `src/supermimic/learners/learner_utils.py` | 156 | Optimizers, CUDA graph capture (`CapturedUpdate`) |
| 16 | `src/supermimic/scripts/evaluate.py` | 617 | Deterministic LAFAN1 eval and Monte Carlo stress sweep |
| 17 | `src/supermimic/scripts/grad_trust.py` | 1503 | Simulator gradient-trust measurement across norm bands and contact phases |
| 18 | `src/supermimic/utils/sim_clone.py` | 51 | Mid-episode simulator state snapshot and restore |

Tests under `tests/` mirror these modules (e.g. `tests/test_dmo_replay.py`, `tests/test_step5_disturbances.py`, `tests/test_grad_trust.py`, `tests/test_stress_eval.py`) and run on CPU without a GPU (`uv run pytest -q -rs`).

## The two representations

Both live in `src/supermimic/representations.py`. Each defines a full state (what `full_state` emits), a rep state (what `Dynamics` and the critic see), an aux state `[root_pos, root_quat]` in the world frame, and a velocity-delta prediction integrated analytically into the next state.

- `GenCoordRepresentation` (default): joint space `[z, g_b, v_b, w_b, qj, vj]`. Predicts `[dv_b, dw_b, dvj]` in the current root frame, integrated semi-implicitly with `substep_coeff` to match 4 physics substeps. Body poses for the reward come from mjlab's forward kinematics in `world_frame_bodies`.
- `MaxCoordRepresentation`: per-body coordinates (position, rot6d, linear and angular velocity in root frame, plus root height and up direction). Joint angles for the proprio sensor are recovered by `src/supermimic/utils/analytic_ik.py:AnalyticIK`.

## What lives in `mjlab_research`

The sibling repo at `../mjlab_research` carries no local commits and tracks `HybridRobotics/mjlab_research` (`main`):

- G1 tracking task: `mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:make_tracking_env_cfg` and `mjlab_research/src/mjlab/tasks/tracking/config/g1/env_cfgs.py:unitree_g1_flat_tracking_env_cfg`.
- Motion data and reset sampling: `mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py:MotionLoader` and `MotionCommand`.
- Forward kinematics: `mjlab_research/src/mjlab/utils/forward_kinematics.py:ForwardKinematics`.
- Termination rules reused by the world model: `bad_anchor_pos_z_only` and `bad_anchor_ori` in `mjlab_research/src/mjlab/tasks/tracking/mdp/terminations.py`.
- Disturbances & DR primitives: `push_by_setting_velocity`, `dr.body_mass`, `dr.pseudo_inertia`, `dr.effort_limits`, and actuator `delay_min_lag` / `delay_max_lag`.
- Model-free PPO runner: `mjlab_research/src/mjlab/tasks/tracking/rl/runner.py:MotionTrackingOnPolicyRunner`.

## Known sharp edges

- `# ponytail:` in `src/supermimic/utils/sim_clone.py:23`: assumes the robot's free joint is the first `qpos` entry (only articulated entity in the scene).
- `# ponytail:` in `src/supermimic/scripts/evaluate.py:500`: overrides private `MotionCommand._external_sampling` to start each env at frame 0 of its assigned clip; breaks if upstream mjlab renames it.
- `dr.body_mass` (used by `--runner.enable-torso-mass-dr True`) randomizes point mass at the COM without changing the inertia tensor; use `--runner.enable-whole-body-inertia-dr True` for physically consistent density scaling.
- `actor_obs` defaults to `rep_state` and `history_length` defaults to `1` (privileged state, no ONNX export).
- Logged `Policy/reward` in `BpttPolicyLearner._update_from` is the imagined return divided by horizon and `dt` (including critic bootstrap in actor-critic mode); always use `scripts/evaluate.py` for comparable real-simulator scores.
