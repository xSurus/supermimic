"""CPU unit tests for Step 5 disturbances (pushes, latency/action-history, mass & torque DR)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mjlab.tasks  # noqa: F401
import numpy as np
import pytest
import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTUATOR_5020
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from supermimic.envs.world_model_env import (
  WorldModelEnv,
  sample_replay_window,
  sample_start,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import create_representation
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.sim_context import (
  BodyMassSpec,
  EffortScaleSpec,
  PseudoInertiaMassSpec,
  SimContext,
)
from supermimic.tasks.env_cfgs import (
  apply_step5_disturbances,
  enable_action_delay,
  enable_effort_scale_dr,
  enable_push_robot,
  enable_torso_mass_dr,
  enable_whole_body_inertia_dr,
  gencoord_env_cfg,
)
from tests.conftest import (
  ACTION_DIM,
  make_actor_specs,
  make_mock_command_env,
  make_mock_wm_representation,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "colab"))
from build_motions import convert  # noqa: E402

NUM_JOINTS = 20
NUM_ACTIONS = 4
FULL_DIM = 13 + 2 * NUM_JOINTS


def _make_stand_npz(tmp_path: Path) -> str:
  csv = tmp_path / "stand.csv"
  np.savetxt(
    csv, np.tile([0, 0, 0.79, 0, 0, 0, 1] + [0.0] * 29, (200, 1)), delimiter=","
  )
  npz = tmp_path / "stand.npz"
  convert(csv, npz, "cpu")
  return str(npz)


def _make_gencoord_rep():
  return create_representation(
    "gencoord",
    FULL_DIM,
    NUM_ACTIONS,
    dt=0.02,
    decimation=4,
    default_joint_pos=torch.zeros(NUM_JOINTS),
    actor_obs_mode="rep_state",
  )


def _random_states(batch: int, length: int, seed: int = 0) -> torch.Tensor:
  gen = torch.Generator().manual_seed(seed)
  states = torch.randn(batch, length, FULL_DIM, generator=gen) * 0.2
  quats = torch.randn(batch, length, 4, generator=gen)
  quats = quats / quats.norm(dim=-1, keepdim=True)
  states[..., 3:7] = quats
  return states


# ---------------------------------------------------------------------------
# Default opt-in invariant
# ---------------------------------------------------------------------------


def test_step5_features_disabled_by_default():
  env_cfg = gencoord_env_cfg(play=False)
  assert "push_robot" not in env_cfg.events
  assert "torso_mass" not in env_cfg.events
  assert "whole_body_inertia" not in env_cfg.events
  assert "effort_scale" not in env_cfg.events
  for act in env_cfg.scene.entities["robot"].articulation.actuators:
    assert act.delay_min_lag == 0
    assert act.delay_max_lag == 0

  runner_cfg = SuperMimicRunnerCfg()
  assert runner_cfg.enable_pushes is False
  assert runner_cfg.detach_pushed_dmo is False
  assert runner_cfg.action_delay_max_lag == 0
  assert runner_cfg.dynamics_action_history == 1
  assert runner_cfg.enable_torso_mass_dr is False
  assert runner_cfg.enable_whole_body_inertia_dr is False
  assert runner_cfg.enable_effort_scale_dr is False
  assert runner_cfg.wm.mask_pushed_windows is False


# ---------------------------------------------------------------------------
# Step 5a: pushed-flag storage + push-masked WM loss
# ---------------------------------------------------------------------------


def test_replay_buffer_stores_and_samples_pushed_flag():
  num_envs, buf_size = 3, 6
  schema = {
    "state": FieldSpec(4),
    "action": FieldSpec(2),
    "prev_action": FieldSpec(2),
    "motion_time": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "pushed": FieldSpec(dtype=torch.bool),
    "sim_ctx": FieldSpec(1),
  }
  buf = ReplayBuffer(schema, buffer_size=buf_size, num_envs=num_envs)
  for step in range(buf_size):
    pushed = torch.zeros(num_envs, dtype=torch.bool)
    if step == 2:
      pushed[1] = True
    buf.insert(
      TensorDict(
        {
          "state": torch.full((num_envs, 4), float(step)),
          "action": torch.zeros(num_envs, 2),
          "prev_action": torch.zeros(num_envs, 2),
          "motion_time": torch.full((num_envs,), step, dtype=torch.long),
          "terminated": torch.zeros(num_envs, dtype=torch.bool),
          "truncated": torch.zeros(num_envs, dtype=torch.bool),
          "pushed": pushed,
          "sim_ctx": torch.zeros(num_envs, 1),
        },
        batch_size=[num_envs],
      )
    )

  newest = buf.sample_newest(buf_size, num_envs)
  # Exactly one env has pushed=True at frame 2.
  assert newest["pushed"].sum().item() == 1
  assert newest["pushed"][:, 2].sum().item() == 1

  sampled = buf.sample(4, 16)
  assert sampled["pushed"].dtype == torch.bool
  assert sampled["pushed"].shape == (16, 4)


def test_push_masked_wm_loss_gives_zero_grad_from_pushed_transitions():
  rep = _make_gencoord_rep()
  torch.manual_seed(0)
  dyn_masked = Dynamics(
    rep,
    NUM_ACTIONS,
    sim_ctx_dim=1,
    action_scale=torch.ones(NUM_ACTIONS),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=(32, 32),
  )
  dyn_ref = Dynamics(
    rep,
    NUM_ACTIONS,
    sim_ctx_dim=1,
    action_scale=torch.ones(NUM_ACTIONS),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=(32, 32),
  )
  dyn_ref.load_state_dict(dyn_masked.state_dict())

  learner_masked = WorldModelLearner(
    dyn_masked, rep, WorldModelLearnerCfg(horizon=5, mask_pushed_windows=True)
  )
  learner_ref = WorldModelLearner(
    dyn_ref, rep, WorldModelLearnerCfg(horizon=5, mask_pushed_windows=False)
  )

  # Batch of 2 rollouts (horizon=5): row 0 is pushed at step 0 with a massive
  # state corruption at t>=1; row 1 is completely unpushed.
  states = _random_states(2, 5, seed=7)
  states[0, 1:] += 1e3
  actions = torch.randn(2, 5, NUM_ACTIONS, generator=torch.Generator().manual_seed(8))
  sim_ctx = torch.zeros(2, 5, 1)
  pushed = torch.zeros(2, 5, dtype=torch.bool)
  pushed[0, 0] = True

  # Compute gradients on full batch with masking.
  rep_all = rep.represent(states)
  aux_all = rep.extract_aux_state(states)
  pred_rep, pred_aux = learner_masked._rollout(
    rep_all[:, 0], actions, aux_all[:, 0], sim_ctx[:, 0]
  )
  valid_mask = pushed[:, :-1].long().cumsum(dim=1) == 0
  assert not valid_mask[0].any()
  assert valid_mask[1].all()
  loss_masked, _ = learner_masked._compute_losses(
    pred_rep, pred_aux, rep_all[:, 1:], aux_all[:, 1:], valid_mask
  )
  loss_masked.backward()

  # Reference: compute gradients on unpushed row 1 alone.
  pred_rep_r, pred_aux_r = learner_ref._rollout(
    rep_all[1:2, 0], actions[1:2], aux_all[1:2, 0], sim_ctx[1:2, 0]
  )
  loss_ref, _ = learner_ref._compute_losses(
    pred_rep_r, pred_aux_r, rep_all[1:2, 1:], aux_all[1:2, 1:]
  )
  loss_ref.backward()

  assert torch.allclose(loss_masked, loss_ref, rtol=1e-5, atol=1e-5)
  for p_m, p_r in zip(dyn_masked.parameters(), dyn_ref.parameters(), strict=True):
    assert p_m.grad is not None and p_r.grad is not None
    assert torch.allclose(p_m.grad, p_r.grad, rtol=1e-4, atol=1e-4)

  # All-pushed batch: finite zero loss and zero grad (no NaN).
  dyn_masked.zero_grad()
  all_invalid = torch.zeros_like(valid_mask)
  pred_rep2, pred_aux2 = learner_masked._rollout(
    rep_all[:, 0], actions, aux_all[:, 0], sim_ctx[:, 0]
  )
  loss_zero, _ = learner_masked._compute_losses(
    pred_rep2, pred_aux2, rep_all[:, 1:], aux_all[:, 1:], all_invalid
  )
  assert loss_zero.item() == 0.0
  loss_zero.backward()
  for p_m in dyn_masked.parameters():
    assert p_m.grad is not None and torch.equal(p_m.grad, torch.zeros_like(p_m.grad))


def test_push_robot_prediction_matches_cpu_env(tmp_path):
  cfg = gencoord_env_cfg(play=False)
  enable_push_robot(cfg, interval_range_s=(0.02, 0.04))
  cfg.commands["motion"].motion_file = [_make_stand_npz(tmp_path)]
  cfg.commands["motion"].sampling_mode = "uniform"
  cfg.scene.num_envs = 4
  cfg.episode_length_s = int(1e9)
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.reset()

  runner_stub = SimpleNamespace(
    env=SimpleNamespace(unwrapped=env, num_envs=env.num_envs),
    device="cpu",
  )
  event_mgr = env.event_manager
  push_idx = event_mgr.active_terms["interval"].index("push_robot")

  fired_total = 0
  for _ in range(10):
    predicted = SuperMimicRunner._predict_step_pushed(runner_stub)
    time_before = event_mgr._interval_term_time_left[push_idx].clone()
    env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
    # Envs whose timer crossed < 1e-6 had their timer resampled to >= 0.02.
    expected = (time_before - env.step_dt) < 1e-6
    assert torch.equal(predicted, expected)
    fired_total += int(predicted.sum().item())
  assert fired_total > 0
  env.close()


# ---------------------------------------------------------------------------
# Step 5a: DMO pre-push reward/termination alignment & detach_pushed_dmo
# ---------------------------------------------------------------------------


def _make_dmo_env(
  weight: torch.Tensor, *, detach_pushed_dmo: bool = False
) -> WorldModelEnv:
  E, REP = 2, 16
  rep = make_mock_wm_representation(E)
  rep.represent.side_effect = lambda x: x[..., :1].expand(*x.shape[:-1], REP).clone()
  rep.extract_aux_state.side_effect = lambda x: x[..., :7].clone()
  rep.compute_wm_reward_from_reference.side_effect = lambda rs, *a, **kw: rs.mean(-1)

  def dynamics(rep_state, action, aux_state, sim_ctx):
    del sim_ctx
    # Next state depends on BOTH current rep_state and action so multi-step grad is visible.
    pred = 0.5 * rep_state[:, :1] + weight * action[:, :1] - 10.0
    return aux_state * 0 + pred, rep_state * 0 + pred

  return WorldModelEnv(
    dynamics=dynamics,
    representation=rep,
    env=make_mock_command_env(),
    task_specs=make_actor_specs(velocity=False),
    history_length=1,
    termination_softness=0.05,
    detach_pushed_dmo=detach_pushed_dmo,
  )


def _make_pushed_replay_buffer(push_env0_at: int = 1) -> ReplayBuffer:
  E, FULL = 2, 182
  schema = {
    "state": FieldSpec(FULL),
    "action": FieldSpec(ACTION_DIM),
    "prev_action": FieldSpec(ACTION_DIM),
    "motion_time": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "pushed": FieldSpec(dtype=torch.bool),
    "sim_ctx": FieldSpec(1),
  }
  buf = ReplayBuffer(schema, buffer_size=6, num_envs=E)
  for k in range(4):
    pushed = torch.zeros(E, dtype=torch.bool)
    if k == push_env0_at:
      pushed[0] = True
    state_val = torch.full((E, FULL), float(k))
    # Frame k=2 for env 0 is the post-push state after transition k=1 -> 2.
    if k == push_env0_at + 1:
      state_val[0] = 50.0
    buf.insert(
      TensorDict(
        {
          "state": state_val,
          "action": torch.full((E, ACTION_DIM), float(k + 1)),
          "prev_action": torch.zeros(E, ACTION_DIM),
          "motion_time": torch.full((E,), k, dtype=torch.long),
          "terminated": torch.zeros(E, dtype=torch.bool),
          "truncated": torch.zeros(E, dtype=torch.bool),
          "pushed": pushed,
          "sim_ctx": torch.zeros(E, 1),
        },
        batch_size=[E],
      )
    )
  return buf


@pytest.mark.parametrize("detach_pushed_dmo", [False, True])
def test_dmo_pre_push_reward_alignment_and_detach_toggle(detach_pushed_dmo):
  weight = torch.tensor(2.0, requires_grad=True)
  env = _make_dmo_env(weight, detach_pushed_dmo=detach_pushed_dmo)
  buf = _make_pushed_replay_buffer(push_env0_at=1)
  start = sample_replay_window(buf, horizon=3, batch_size=2, replay_states=True)
  real = start["real"]
  assert "pushed" in real.keys()
  # Locate which batch row is env 0 (the pushed env).
  pushed_row = int(real["pushed"][:, 1].nonzero().item())
  clean_row = 1 - pushed_row

  env.reset(start)
  actions = [torch.zeros(2, ACTION_DIM, requires_grad=True) for _ in range(3)]
  rewards = []
  for t in range(3):
    _, r, _ = env.step(actions[t], real[:, t])
    rewards.append(r)
    if t == 1:
      # Step t=1 is pushed for pushed_row: reward must use model-predicted pre-push
      # state (0.5 * 1.0 + 2.0 * 2.0 - 10.0 = -5.5), NOT the +50.0 post-push state!
      assert rewards[1][pushed_row].item() == pytest.approx(-5.5)
      # Unpushed row uses real stored state value 2.0.
      assert rewards[1][clean_row].item() == pytest.approx(2.0)
      # Carried next state for t=2 MUST be the real post-push state +50.0!
      assert env.rep_state[pushed_row, 0].item() == pytest.approx(50.0)

  # Differentiate ONLY step t=2's reward (after the push at t=1) w.r.t. action at t=1.
  rewards[2][pushed_row].backward(retain_graph=True)
  grad_a1_from_r2 = actions[1].grad[pushed_row, 0].item()
  if detach_pushed_dmo:
    # Detached across push boundary: step 2 reward has ZERO grad w.r.t. action[1].
    assert grad_a1_from_r2 == pytest.approx(0.0)
  else:
    # Straight-through keeps model Jacobian: d(r2)/d(s2) * d(s2)/d(a1) = 0.5 * 2.0 = 1.0.
    assert grad_a1_from_r2 == pytest.approx(1.0)

  # Step t=1's own pre-push reward ALWAYS differentiates cleanly w.r.t. action[1].
  actions[1].grad.zero_()
  rewards[1][pushed_row].backward()
  assert actions[1].grad[pushed_row, 0].item() == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Step 5b: Multi-step action latency + action-history Dynamics + DMO history
# ---------------------------------------------------------------------------


def test_dynamics_action_history_forward_backward():
  rep = _make_gencoord_rep()
  K = 4
  dyn = Dynamics(
    rep,
    NUM_ACTIONS,
    sim_ctx_dim=2,
    action_scale=torch.ones(NUM_ACTIONS),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=(32, 32),
    action_history=K,
  )
  assert dyn.mlp[0].in_features == rep.rep_state_dim + NUM_ACTIONS * K + 2

  B = 6
  rep_s = torch.randn(B, rep.rep_state_dim)
  aux_s = torch.cat(
    [torch.zeros(B, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(B, 4)], dim=-1
  )
  act_hist = torch.randn(B, K, NUM_ACTIONS, requires_grad=True)
  sim_ctx = torch.zeros(B, 2)

  next_aux, next_rep = dyn(rep_s, act_hist, aux_s, sim_ctx)
  assert next_aux.shape == (B, 7)
  assert next_rep.shape == (B, rep.rep_state_dim)

  (next_rep.sum() + next_aux.sum()).backward()
  assert act_hist.grad is not None
  # Every lag slot 0..K-1 must receive non-zero gradient.
  for lag in range(K):
    assert act_hist.grad[:, lag].abs().sum().item() > 0.0

  # Wrong action rank raises ValueError.
  with pytest.raises(ValueError, match="action_history=4"):
    dyn(rep_s, torch.randn(B, NUM_ACTIONS), aux_s, sim_ctx)


def test_wm_env_and_learner_with_action_history_and_sim_history():
  rep = _make_gencoord_rep()
  K, H_OBS, B = 4, 4, 3
  dyn = Dynamics(
    rep,
    NUM_ACTIONS,
    sim_ctx_dim=1,
    action_scale=torch.ones(NUM_ACTIONS),
    action_offset=torch.zeros(NUM_ACTIONS),
    hidden_dims=(32, 32),
    action_history=K,
  )

  # 1. WorldModelLearner with horizon=5 + K-1=3 => window length 8.
  learner = WorldModelLearner(
    dyn, rep, WorldModelLearnerCfg(horizon=5, mask_pushed_windows=True)
  )
  win_len = 5 + K - 1
  td = TensorDict(
    {
      "state": _random_states(B, win_len, seed=11),
      "action": torch.randn(B, win_len, NUM_ACTIONS),
      "sim_ctx": torch.zeros(B, win_len, 1),
      "pushed": torch.zeros(B, win_len, dtype=torch.bool),
    },
    batch_size=[B, win_len],
  )
  logs = learner.update([td])
  assert torch.isfinite(logs["Loss/state"])

  # 2. ReplayBuffer with actor_obs + sample_start / sample_replay_window (H=4, K=4).
  obs_dim = 12
  schema = {
    "state": FieldSpec(FULL_DIM),
    "action": FieldSpec(NUM_ACTIONS),
    "prev_action": FieldSpec(NUM_ACTIONS),
    "actor_obs": FieldSpec(obs_dim),
    "motion_time": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "sim_ctx": FieldSpec(1),
  }
  buf = ReplayBuffer(schema, buffer_size=12, num_envs=B)
  for k in range(10):
    done = torch.zeros(B, dtype=torch.bool)
    if k == 4:
      done[0] = True
    buf.insert(
      TensorDict(
        {
          "state": _random_states(B, 1, seed=20 + k).squeeze(1),
          "action": torch.full((B, NUM_ACTIONS), float(k)),
          "prev_action": torch.full((B, NUM_ACTIONS), float(k - 1)),
          "actor_obs": torch.full((B, obs_dim), float(k)),
          "motion_time": torch.full((B,), k, dtype=torch.long),
          "terminated": done,
          "truncated": torch.zeros(B, dtype=torch.bool),
          "sim_ctx": torch.zeros(B, 1),
        },
        batch_size=[B],
      )
    )

  # sample_start with both history_length=4 and action_history=4
  start_img = sample_start(buf, history_length=H_OBS, batch_size=B, action_history=K)
  assert start_img["sensor_window"].shape == (B, H_OBS, obs_dim)
  assert start_img["pad_mask"].shape == (B, H_OBS)
  assert start_img["action_history"].shape == (B, K - 1, NUM_ACTIONS)

  # sample_replay_window with history_length=4 and action_history=4 (states_from="sim")
  start_dmo = sample_replay_window(
    buf,
    horizon=3,
    batch_size=B,
    replay_states=True,
    history_length=H_OBS,
    action_history=K,
  )
  assert start_dmo["sensor_window"].shape == (B, H_OBS, obs_dim)
  assert start_dmo["action_history"].shape == (B, K - 1, NUM_ACTIONS)
  assert start_dmo["real"].shape == torch.Size([B, 3])

  # Step WorldModelEnv with action_history=4 and verify grad flows across steps.
  mock_rep = make_mock_wm_representation(B)
  mock_rep.represent.side_effect = lambda x: rep.represent(x)
  mock_rep.extract_aux_state.side_effect = lambda x: rep.extract_aux_state(x)
  mock_rep.joint_state.side_effect = lambda x: rep.joint_state(x)
  mock_rep.compute_actor_sensor.side_effect = lambda rs, *a, **kw: rs[:, :obs_dim]
  mock_rep.compute_wm_reward_from_reference.side_effect = lambda rs, *a, **kw: rs.mean(
    -1
  )

  wm_env = WorldModelEnv(
    dynamics=dyn,
    representation=mock_rep,
    env=make_mock_command_env(),
    task_specs=make_actor_specs(velocity=False),
    history_length=H_OBS,
    termination_softness=0.05,
  )
  obs0 = wm_env.reset(start_dmo)
  assert obs0["history"].shape == (B, H_OBS, obs_dim)
  a0 = torch.randn(B, NUM_ACTIONS, requires_grad=True)
  a1 = torch.randn(B, NUM_ACTIONS, requires_grad=True)
  wm_env.step(a0, start_dmo["real"][:, 0])
  _, r1, _ = wm_env.step(a1, start_dmo["real"][:, 1])
  r1.sum().backward()
  assert a0.grad is not None and a0.grad.abs().sum().item() > 0.0
  assert a1.grad is not None and a1.grad.abs().sum().item() > 0.0


def test_action_delay_max_lag_on_cpu_env(tmp_path):
  cfg = gencoord_env_cfg(play=False)
  enable_action_delay(cfg, max_lag=3)
  # Module-level G1 constant must NOT be mutated.
  assert G1_ACTUATOR_5020.delay_max_lag == 0

  cfg.commands["motion"].motion_file = [_make_stand_npz(tmp_path)]
  cfg.commands["motion"].sampling_mode = "uniform"
  cfg.scene.num_envs = 2
  cfg.episode_length_s = int(1e9)
  cfg.seed = 0
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.reset()

  robot = env.scene["robot"]
  assert len(robot.actuators) > 0
  for act in robot.actuators:
    assert act.has_delay
    assert act.cfg.delay_min_lag == 0
    assert act.cfg.delay_max_lag == 3

  obs, rew, term, trunc, _ = env.step(
    torch.zeros(env.num_envs, env.action_manager.total_action_dim)
  )
  assert torch.isfinite(obs["full_state"]).all()
  assert torch.isfinite(rew).all()
  env.close()


# ---------------------------------------------------------------------------
# Step 5c: Mass & shared-scale torque SimContextSpecs on CPU env
# ---------------------------------------------------------------------------


def test_mass_and_shared_effort_scale_sim_context_on_cpu_env(tmp_path):
  cfg = gencoord_env_cfg(play=False)
  apply_step5_disturbances(
    cfg,
    enable_torso_mass=True,
    enable_effort_scale=True,
  )
  enable_torso_mass_dr(
    cfg, mass_range=(-2.0, 5.0), body_names=("torso_link",), operation="add"
  )
  enable_effort_scale_dr(cfg, effort_limit_range=(0.7, 1.3))
  cfg.commands["motion"].motion_file = [_make_stand_npz(tmp_path)]
  cfg.commands["motion"].sampling_mode = "uniform"
  cfg.scene.num_envs = 4
  cfg.episode_length_s = int(1e9)
  cfg.seed = 42

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.reset()

  ctx = SimContext.from_env(env)
  spec_names = [s.name for s in ctx.specs]
  assert spec_names == [
    "foot_friction",
    "base_com",
    "encoder_bias",
    "torso_mass",
    "effort_scale",
  ]
  assert isinstance(ctx.specs[3], BodyMassSpec)
  assert isinstance(ctx.specs[4], EffortScaleSpec)
  assert ctx.specs[3].dim == 1
  assert ctx.specs[4].dim == 1

  sim_ctx = ctx.read(env)
  assert sim_ctx.shape == (4, ctx.output_dim)
  assert torch.isfinite(sim_ctx).all()

  # Normalized torso_mass and effort_scale lie in [-1, 1].
  mass_sl = ctx.find("torso_mass")
  eff_sl = ctx.find("effort_scale")
  assert mass_sl is not None and eff_sl is not None
  assert (sim_ctx[:, mass_sl].abs() <= 1.0 + 1e-5).all()
  assert (sim_ctx[:, eff_sl].abs() <= 1.0 + 1e-5).all()

  # Shared-scale torque DR: every actuator in env e shares the exact same multiplier.
  scales = ctx.denormalize(sim_ctx, eff_sl).squeeze(-1)
  default_fr = env.sim.get_default_field("actuator_forcerange")
  robot = env.scene["robot"]
  for act in robot.actuators:
    ctrl_ids = act.global_ctrl_ids
    actual_ratio = (
      env.sim.model.actuator_forcerange[:, ctrl_ids, 1] / default_fr[ctrl_ids, 1]
    )
    assert torch.allclose(
      actual_ratio, scales[:, None].expand_as(actual_ratio), atol=1e-5
    )
  # Different envs received different scales.
  assert scales.std().item() > 1e-4

  env.close()


def test_whole_body_pseudo_inertia_sim_context_on_cpu_env(tmp_path):
  cfg = gencoord_env_cfg(play=False)
  enable_whole_body_inertia_dr(cfg, alpha_range=(-0.1, 0.1), body_names=(".*",))
  cfg.commands["motion"].motion_file = [_make_stand_npz(tmp_path)]
  cfg.commands["motion"].sampling_mode = "uniform"
  cfg.scene.num_envs = 4
  cfg.episode_length_s = int(1e9)
  cfg.seed = 7

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env.reset()

  ctx = SimContext.from_env(env)
  inertia_specs = [s for s in ctx.specs if isinstance(s, PseudoInertiaMassSpec)]
  assert len(inertia_specs) == 1
  assert inertia_specs[0].dim > 1

  sim_ctx = ctx.read(env)
  sl = ctx.find("whole_body_inertia")
  assert sl is not None
  assert (sim_ctx[:, sl].abs() <= 1.0 + 1e-4).all()
  ratios = ctx.denormalize(sim_ctx, sl)
  assert ratios.std().item() > 1e-4
  env.close()
