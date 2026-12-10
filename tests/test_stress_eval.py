"""CPU tests for matched PPO tracking tasks and evaluate.py stress-sweep harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mjlab
import mjlab.tasks  # noqa: F401
import numpy as np
import pytest
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

import supermimic.tasks  # noqa: F401
from supermimic.scripts.evaluate import (
  ActionDelayBuffer,
  EvaluateConfig,
  apply_physics_stress,
  build_stress_grid,
  pin_randomization,
  run_stress_sweep,
)
from supermimic.tasks.ppo_matched_cfg import (
  MATCHED_PPO_DR_TASK_ID,
  MATCHED_PPO_NOMINAL_TASK_ID,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "colab"))
from build_motions import convert  # noqa: E402


@pytest.fixture(scope="module")
def standing_clip(tmp_path_factory: pytest.TempPathFactory) -> str:
  """Synthetic short standing clip (.npz) for fast CPU env tests."""
  tmp_dir = tmp_path_factory.mktemp("stress_eval_clip")
  csv_path = tmp_dir / "stand.csv"
  npz_path = tmp_dir / "stand.npz"
  # 20 frames at 30 fps -> ~33 frames at 50 fps (< 1 s rollout).
  np.savetxt(
    csv_path,
    np.tile([0.0, 0.0, 0.79, 0.0, 0.0, 0.0, 1.0] + [0.0] * 29, (20, 1)),
    delimiter=",",
  )
  convert(csv_path, npz_path, "cpu")
  return str(npz_path)


def test_matched_ppo_tasks_registered_with_rsl_rl_runner():
  tasks = set(list_tasks())
  assert MATCHED_PPO_NOMINAL_TASK_ID in tasks
  assert MATCHED_PPO_DR_TASK_ID in tasks

  for task_id in (MATCHED_PPO_NOMINAL_TASK_ID, MATCHED_PPO_DR_TASK_ID):
    rl_cfg = load_rl_cfg(task_id)
    assert rl_cfg.obs_groups == {"actor": ("actor",), "critic": ("critic",)}
    assert load_runner_cls(task_id) is MotionTrackingOnPolicyRunner


@pytest.mark.parametrize(
  "task_id", [MATCHED_PPO_NOMINAL_TASK_ID, MATCHED_PPO_DR_TASK_ID]
)
def test_matched_ppo_exact_parity_with_gencoord(task_id: str):
  gen_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
  ppo_cfg = load_env_cfg(task_id, play=False)

  # Anchor body name parity.
  assert ppo_cfg.commands["motion"].anchor_body_name == "pelvis"
  assert (
    ppo_cfg.commands["motion"].anchor_body_name
    == gen_cfg.commands["motion"].anchor_body_name
  )

  # Exact reward term parity (names and weights).
  assert "self_collisions" not in ppo_cfg.rewards
  assert set(ppo_cfg.rewards.keys()) == set(gen_cfg.rewards.keys())
  for name, gen_term in gen_cfg.rewards.items():
    assert ppo_cfg.rewards[name].weight == pytest.approx(gen_term.weight)
  assert ppo_cfg.rewards["joint_limit"].weight == pytest.approx(-2.0)

  # Exact termination term parity.
  assert "ee_body_pos" not in ppo_cfg.terminations
  assert set(ppo_cfg.terminations.keys()) == set(gen_cfg.terminations.keys())

  # Actor observation group includes motion goal terms + sensor proprio terms.
  actor_terms = ppo_cfg.observations["actor"].terms
  assert "command" in actor_terms
  assert "motion_anchor_ori_b" in actor_terms
  for sensor_term in gen_cfg.observations["actor"].terms:
    assert sensor_term in actor_terms
  assert ppo_cfg.observations["actor"].enable_corruption is True

  # Nominal vs DR events and actuator delay.
  if task_id == MATCHED_PPO_NOMINAL_TASK_ID:
    assert set(ppo_cfg.events.keys()) == set(gen_cfg.events.keys())
    assert "push_robot" not in ppo_cfg.events
    for act in ppo_cfg.scene.entities["robot"].articulation.actuators:
      assert act.delay_max_lag == 0
  else:
    assert {"push_robot", "torso_mass", "torque_scale"}.issubset(ppo_cfg.events.keys())
    for act in ppo_cfg.scene.entities["robot"].articulation.actuators:
      assert act.delay_min_lag == 0
      assert act.delay_max_lag == 3

  # Play mode disables pushes, actuator delay, and actor corruption.
  play_cfg = load_env_cfg(task_id, play=True)
  assert "push_robot" not in play_cfg.events
  assert play_cfg.observations["actor"].enable_corruption is False
  for act in play_cfg.scene.entities["robot"].articulation.actuators:
    assert act.delay_max_lag == 0


@pytest.mark.parametrize(
  "task_id", [MATCHED_PPO_NOMINAL_TASK_ID, MATCHED_PPO_DR_TASK_ID]
)
def test_matched_ppo_envs_step_on_cpu(task_id: str, standing_clip: str):
  cfg = load_env_cfg(task_id, play=False)
  cfg.commands["motion"].motion_file = [standing_clip]
  cfg.scene.num_envs = 2
  cfg.seed = 0

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
  try:
    obs = env.get_observations()
    assert "actor" in obs
    assert "critic" in obs
    # Sensor proprio (93) + windowed command (580) + motion_anchor_ori_b (60) = 733.
    assert obs["actor"].shape == (2, 733)
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(obs["critic"]).all()

    if task_id == MATCHED_PPO_DR_TASK_ID:
      # Shared-scale torque DR applies one uniform scale per env across all actuators.
      base = env.unwrapped
      default_fr = base.sim.get_default_field("actuator_forcerange")
      actual_fr = base.sim.model.actuator_forcerange
      ratios = actual_fr[:, :, 1] / default_fr[:, 1]
      for env_idx in range(2):
        assert torch.allclose(
          ratios[env_idx], ratios[env_idx, 0].expand_as(ratios[env_idx]), atol=1e-5
        )
        assert 0.7 - 1e-5 <= float(ratios[env_idx, 0]) <= 1.1 + 1e-5

    actions = torch.zeros(2, env.num_actions)
    for _ in range(3):
      next_obs, rewards, dones, _ = env.step(actions)
      assert torch.isfinite(next_obs["actor"]).all()
      assert torch.isfinite(rewards).all()
      assert dones.shape == (2,)
  finally:
    env.close()


def test_action_delay_buffer_fifo():
  buf0 = ActionDelayBuffer(0)
  a1 = torch.ones(2, 3)
  assert torch.equal(buf0.push_and_pop(a1), a1)

  buf2 = ActionDelayBuffer(2)
  a2 = torch.full((2, 3), 2.0)
  a3 = torch.full((2, 3), 3.0)
  assert torch.equal(buf2.push_and_pop(a1), torch.zeros(2, 3))
  assert torch.equal(buf2.push_and_pop(a2), torch.zeros(2, 3))
  assert torch.equal(buf2.push_and_pop(a3), a1)
  assert torch.equal(buf2.push_and_pop(torch.zeros(2, 3)), a2)


def test_evaluate_cli_parses_stress_sweep_flags():
  cfg = tyro.cli(
    EvaluateConfig,
    args=[
      "--wandb-path",
      "org/proj/run123",
      "--stress-sweep",
      "True",
      "--push-vels",
      "(0.0, 0.5)",
      "--delay-steps",
      "(0, 2)",
      "--payload-masses",
      "(0.0, 2.0)",
      "--torque-scales",
      "(1.0, 0.8)",
      "--stress-trials",
      "2",
    ],
    config=mjlab.TYRO_FLAGS,
  )
  assert cfg.stress_sweep is True
  assert cfg.push_vels == (0.0, 0.5)
  assert cfg.delay_steps == (0, 2)
  assert cfg.payload_masses == (0.0, 2.0)
  assert cfg.torque_scales == (1.0, 0.8)
  assert cfg.stress_trials == 2


def test_stress_sweep_on_cpu_restores_model_and_serializes_json(standing_clip: str):
  env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
  pin_randomization(env_cfg)
  cmd_cfg = env_cfg.commands["motion"]
  cmd_cfg.motion_file = [standing_clip]
  cmd_cfg.pose_range = {}
  cmd_cfg.velocity_range = {}
  cmd_cfg.joint_position_range = (0.0, 0.0)
  cmd_cfg.sampling_mode = "external"
  env_cfg.episode_length_s = int(1e9)
  env_cfg.scene.num_envs = 1
  env_cfg.seed = 0

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"))
  try:
    base = env.unwrapped
    cmd = base.command_manager.get_term("motion")
    ends = cmd.motion.motion_ends.to("cpu")
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])

    def start_of_own_clip(env_ids: torch.Tensor, probs: torch.Tensor) -> None:
      del probs
      cmd.time_steps[env_ids] = starts[env_ids]

    cmd._sample_bins = start_of_own_clip

    orig_mass = base.sim.model.body_mass.clone()
    orig_fr = base.sim.model.actuator_forcerange.clone()

    # Verify apply_physics_stress mutates inside context and restores cleanly after.
    robot = base.scene["robot"]
    torso_ids, _ = robot.find_bodies("torso_link")
    torso_global = robot.indexing.body_ids[torso_ids]
    with apply_physics_stress(env, payload_mass=2.0, torque_scale=0.8):
      assert torch.allclose(
        base.sim.model.body_mass[:, torso_global],
        orig_mass[:, torso_global] + 2.0,
        atol=1e-5,
      )
      assert torch.allclose(
        base.sim.model.actuator_forcerange,
        orig_fr * 0.8,
        atol=1e-5,
      )
    assert torch.equal(base.sim.model.body_mass, orig_mass)
    assert torch.equal(base.sim.model.actuator_forcerange, orig_fr)

    # Tiny deterministic random actor for CPU stress sweep.
    torch.manual_seed(0)
    actor_weight = torch.randn(env.num_actions, 93) * 0.01

    def tiny_policy(e: RslRlVecEnvWrapper) -> torch.Tensor:
      obs = e.get_observations()["actor"]
      return obs @ actor_weight.T

    conditions = build_stress_grid(
      push_vels=(0.0, 0.5),
      delay_steps=(0, 2),
      payload_masses=(0.0, 2.0),
      torque_scales=(1.0, 0.8),
    )
    assert len(conditions) == 8

    sweep = run_stress_sweep(
      env,
      tiny_policy,
      starts,
      ends,
      conditions=conditions,
      trials=2,
      seed=0,
      push_interval_steps=10,
    )

    # Model fields must be bit-for-bit identical after the full sweep.
    assert torch.equal(base.sim.model.body_mass, orig_mass)
    assert torch.equal(base.sim.model.actuator_forcerange, orig_fr)

    # Check structure and strict JSON serialization (allow_nan=False).
    assert len(sweep["conditions"]) == 8
    for entry in sweep["conditions"]:
      assert np.isfinite(entry["mean_normalized_return"])
      assert 0.0 <= entry["survival_rate"] <= 1.0
      assert entry["failed_clips"] >= 0.0
      if entry["push_vel"] > 0.0:
        assert entry["trials"] == 2
      else:
        assert entry["trials"] == 1

    encoded = json.dumps(sweep, indent=2, allow_nan=False)
    decoded = json.loads(encoded)
    assert len(decoded["conditions"]) == 8
  finally:
    env.close()
