"""Score a SuperMimic checkpoint: one whole-clip episode per clip, normalized."""

from __future__ import annotations

import contextlib
import json
import math
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import resolve_motion_file
from mjlab.utils.wrappers import VideoRecorder

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches, load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import disable_sim_overflow_warnings, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.wandb_artifacts import download_artifact_cached


@dataclass
class EvaluateConfig:
  wandb_path: str
  motion_file: str | None = None
  checkpoint: str = "latest"
  """Model artifact alias or version (``latest``, ``v3``)."""
  output_file: str | None = None
  device: str | None = None
  seed: int = 0
  video: bool = False
  """Save an MP4 of the first clip to ``videos/``. Pass one clip in
  ``--motion-file`` to choose which. On Colab set ``MUJOCO_GL=egl``."""
  randomize: bool = False
  """Keep the training domain randomization. Off by default: the paper evaluates
  with foot friction 1.0, no CoM offset and no encoder bias (appendix F)."""
  video_length: int = 1000
  """Frames to record (50 per second). Frames are held in memory until saved."""
  stress_sweep: bool = False
  """Run an opt-in Monte Carlo stress-sweep across pushes, command delays,
  torso payload masses, and torque scales instead of a single nominal eval."""
  push_vels: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5)
  """Horizontal push impulse magnitudes (m/s) for ``--stress-sweep``."""
  delay_steps: tuple[int, ...] = (0, 1, 2, 3)
  """Command delay steps (0..3 = 0..60 ms at 50 Hz) for ``--stress-sweep``."""
  payload_masses: tuple[float, ...] = (0.0, 2.0, 4.0)
  """Torso payload mass offsets (kg) for ``--stress-sweep``."""
  torque_scales: tuple[float, ...] = (1.0, 0.85, 0.70)
  """Shared actuator torque scale factors for ``--stress-sweep``."""
  stress_trials: int = 3
  """Monte Carlo trials per stochastic push condition in ``--stress-sweep``."""
  push_interval_steps: int = 100
  """Env steps between push impulses when ``push_vel > 0`` (100 = 2.0 s at 50 Hz)."""


@dataclass(frozen=True)
class StressCondition:
  """One evaluation condition in the opt-in stress-sweep grid."""

  axis: str
  value: float
  push_vel: float = 0.0
  delay_steps: int = 0
  payload_mass: float = 0.0
  torque_scale: float = 1.0

  @property
  def label(self) -> str:
    return f"{self.axis}={self.value:g}"


def build_stress_grid(
  push_vels: Sequence[float] = (0.0, 0.5, 1.0, 1.5),
  delay_steps: Sequence[int] = (0, 1, 2, 3),
  payload_masses: Sequence[float] = (0.0, 2.0, 4.0),
  torque_scales: Sequence[float] = (1.0, 0.85, 0.70),
) -> list[StressCondition]:
  """Build a structured per-axis stress grid around nominal physics."""
  conditions: list[StressCondition] = []
  for vel in push_vels:
    conditions.append(
      StressCondition(axis="push_vel", value=float(vel), push_vel=float(vel))
    )
  for lag in delay_steps:
    if lag < 0:
      raise ValueError(f"delay_steps must be >= 0, got {lag}")
    conditions.append(
      StressCondition(axis="delay_steps", value=float(lag), delay_steps=int(lag))
    )
  for mass in payload_masses:
    conditions.append(
      StressCondition(axis="payload_mass", value=float(mass), payload_mass=float(mass))
    )
  for scale in torque_scales:
    if scale <= 0.0:
      raise ValueError(f"torque_scales must be > 0, got {scale}")
    conditions.append(
      StressCondition(
        axis="torque_scale", value=float(scale), torque_scale=float(scale)
      )
    )
  return conditions


class ActionDelayBuffer:
  """Fixed-lag FIFO buffer for evaluating multi-step action command latency."""

  def __init__(self, delay_steps: int) -> None:
    if delay_steps < 0:
      raise ValueError(f"delay_steps must be >= 0, got {delay_steps}")
    self.delay_steps = int(delay_steps)
    self._queue: deque[torch.Tensor] = deque()

  def reset(self) -> None:
    self._queue.clear()

  def push_and_pop(self, actions: torch.Tensor) -> torch.Tensor:
    if self.delay_steps == 0:
      return actions
    if not self._queue:
      for _ in range(self.delay_steps):
        self._queue.append(torch.zeros_like(actions))
    self._queue.append(actions.clone())
    return self._queue.popleft()


@contextlib.contextmanager
def apply_physics_stress(
  env: Any,
  *,
  payload_mass: float = 0.0,
  torque_scale: float = 1.0,
  torso_body_name: str = "torso_link",
):
  """Temporarily apply torso payload mass offset and shared actuator torque scale.

  Restores ``body_mass`` and ``actuator_forcerange`` exactly on exit.
  """
  base = env.unwrapped
  robot = base.scene["robot"]
  model = base.sim.model

  saved_mass: tuple[torch.Tensor, torch.Tensor] | None = None
  saved_forcerange: tuple[torch.Tensor, torch.Tensor] | None = None

  try:
    if payload_mass != 0.0:
      body_ids, _ = robot.find_bodies(torso_body_name)
      if not body_ids:
        raise ValueError(f"Body {torso_body_name!r} not found on robot")
      global_body_ids = robot.indexing.body_ids[body_ids]
      orig_mass = model.body_mass[:, global_body_ids].clone()
      saved_mass = (global_body_ids, orig_mass)
      new_mass = orig_mass + float(payload_mass)
      if (new_mass <= 0.0).any():
        raise ValueError(
          f"payload_mass={payload_mass} produces non-positive torso mass"
        )
      model.body_mass[:, global_body_ids] = new_mass

    if torque_scale != 1.0:
      if torque_scale <= 0.0:
        raise ValueError(f"torque_scale must be > 0, got {torque_scale}")
      ctrl_ids = torch.cat([act.global_ctrl_ids for act in robot.actuators])
      orig_fr = model.actuator_forcerange[:, ctrl_ids, :].clone()
      saved_forcerange = (ctrl_ids, orig_fr)
      model.actuator_forcerange[:, ctrl_ids, :] = orig_fr * float(torque_scale)

    yield
  finally:
    if saved_mass is not None:
      global_body_ids, orig_mass = saved_mass
      model.body_mass[:, global_body_ids] = orig_mass
    if saved_forcerange is not None:
      ctrl_ids, orig_fr = saved_forcerange
      model.actuator_forcerange[:, ctrl_ids, :] = orig_fr


def apply_horizontal_push(
  env: Any,
  alive: torch.Tensor,
  push_vel: float,
  generator: torch.Generator | None = None,
) -> None:
  """Apply a horizontal root velocity impulse of magnitude ``push_vel`` (m/s)."""
  if push_vel <= 0.0:
    return
  env_ids = torch.nonzero(alive, as_tuple=False).squeeze(-1)
  if env_ids.numel() == 0:
    return
  base = env.unwrapped
  robot = base.scene["robot"]
  angles = torch.rand(len(env_ids), generator=generator, device="cpu").to(
    base.device
  ) * (2.0 * math.pi)
  vel_w = robot.data.root_link_vel_w[env_ids].clone()
  vel_w[:, 0] += float(push_vel) * torch.cos(angles)
  vel_w[:, 1] += float(push_vel) * torch.sin(angles)
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=env_ids)


def run_episode_rollout(
  env: Any,
  policy_fn: Callable[[Any], torch.Tensor],
  starts: torch.Tensor,
  ends: torch.Tensor,
  *,
  delay_steps: int = 0,
  push_vel: float = 0.0,
  push_interval_steps: int = 100,
  push_generator: torch.Generator | None = None,
  verbose: bool = False,
) -> dict[str, Any]:
  """Run one whole-clip evaluation rollout under optional delay and push stress."""
  base = env.unwrapped
  device = base.device
  cmd = base.command_manager.get_term("motion")
  motion = cmd.motion
  num_clips = len(ends)

  env.reset()
  delay_buf = ActionDelayBuffer(delay_steps)
  alive = torch.ones(num_clips, dtype=torch.bool, device=device)
  fell = torch.zeros(num_clips, dtype=torch.bool, device=device)
  reward_sum = torch.zeros(num_clips, device=device)
  steps = torch.zeros(num_clips, dtype=torch.long, device=device)
  step_idx = 0

  with torch.no_grad():
    while alive.any():
      if (
        push_vel > 0.0
        and push_interval_steps > 0
        and step_idx > 0
        and step_idx % push_interval_steps == 0
      ):
        apply_horizontal_push(env, alive, push_vel, generator=push_generator)
      raw_actions = policy_fn(env)
      actions = delay_buf.push_and_pop(raw_actions)
      _, rewards, dones, _ = env.step(actions)
      tm = base.termination_manager
      failed = (tm.terminated & ~tm.time_outs).to(device)
      reward_sum += torch.where(alive, rewards.to(device), 0.0)
      steps += alive
      ended = alive & dones.to(device).bool()
      fell |= ended & failed
      alive &= ~ended
      step_idx += 1

  max_step = reward_ceiling(base.step_dt, base.cfg.rewards)
  rows = []
  for i in range(num_clips):
    frames = int((ends[i] - starts[i]).item())
    if verbose and not fell[i] and int(steps[i]) != frames - 1:
      print(f"[WARN] clip {i}: {int(steps[i])} steps, expected {frames - 1}")
    rows.append(
      {
        "index": i,
        "clip": motion.motion_names[i],
        "frames": frames,
        "normalized_return": normalized_return(float(reward_sum[i]), max_step, frames),
        "fell": bool(fell[i]),
      }
    )
    if verbose:
      r = rows[-1]
      print(
        f"{i:4d}  {r['clip']}  frames={frames}  "
        f"return={r['normalized_return']:.4f}  fell={r['fell']}"
      )

  mean_ret = sum(r["normalized_return"] for r in rows) / num_clips
  failed_clips = sum(int(r["fell"]) for r in rows)
  survival_rate = (num_clips - failed_clips) / num_clips
  return {
    "clips": rows,
    "mean_normalized_return": float(mean_ret),
    "failed_clips": int(failed_clips),
    "num_clips": int(num_clips),
    "survival_rate": float(survival_rate),
  }


def run_stress_sweep(
  env: Any,
  policy_fn: Callable[[Any], torch.Tensor],
  starts: torch.Tensor,
  ends: torch.Tensor,
  *,
  conditions: Sequence[StressCondition],
  trials: int = 3,
  seed: int = 0,
  push_interval_steps: int = 100,
) -> dict[str, Any]:
  """Evaluate ``policy_fn`` across a grid of stress conditions with clean restore."""
  if trials < 1:
    raise ValueError(f"trials must be >= 1, got {trials}")

  condition_results: list[dict[str, Any]] = []
  for cond_idx, cond in enumerate(conditions):
    n_trials = trials if cond.push_vel > 0.0 else 1
    trial_returns: list[float] = []
    trial_failed: list[int] = []
    trial_survival: list[float] = []

    with apply_physics_stress(
      env,
      payload_mass=cond.payload_mass,
      torque_scale=cond.torque_scale,
    ):
      for trial_idx in range(n_trials):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 1000 * cond_idx + trial_idx)
        rollout = run_episode_rollout(
          env,
          policy_fn,
          starts,
          ends,
          delay_steps=cond.delay_steps,
          push_vel=cond.push_vel,
          push_interval_steps=push_interval_steps,
          push_generator=gen,
          verbose=False,
        )
        trial_returns.append(rollout["mean_normalized_return"])
        trial_failed.append(rollout["failed_clips"])
        trial_survival.append(rollout["survival_rate"])

    mean_return = sum(trial_returns) / len(trial_returns)
    mean_failed = sum(trial_failed) / len(trial_failed)
    mean_survival = sum(trial_survival) / len(trial_survival)
    entry = {
      "label": cond.label,
      "axis": cond.axis,
      "value": cond.value,
      "push_vel": cond.push_vel,
      "delay_steps": cond.delay_steps,
      "payload_mass": cond.payload_mass,
      "torque_scale": cond.torque_scale,
      "trials": n_trials,
      "mean_normalized_return": float(mean_return),
      "failed_clips": float(mean_failed),
      "survival_rate": float(mean_survival),
      "trial_returns": [float(x) for x in trial_returns],
      "trial_failed_clips": [int(x) for x in trial_failed],
    }
    condition_results.append(entry)
    print(
      f"[STRESS] {cond.label:18s}  trials={n_trials}  "
      f"return={mean_return:.4f}  failed={mean_failed:.2f}/{len(ends)}  "
      f"survival={mean_survival:.3f}"
    )

  return {
    "seed": int(seed),
    "trials": int(trials),
    "push_interval_steps": int(push_interval_steps),
    "num_clips": int(len(ends)),
    "conditions": condition_results,
  }


def reward_ceiling(step_dt: float, rewards: Any) -> float:
  """Per-step reward ceiling; same formula as ``WorldModelEnv.max_step_reward``."""
  return step_dt * sum(t.weight for t in rewards.values() if t.weight > 0.0)


def normalized_return(reward_sum: float, max_step: float, clip_len: int) -> float:
  return reward_sum / (max_step * (clip_len - 1))


def pin_randomization(env_cfg: Any) -> None:
  """Nominal foot friction, no CoM offset, no encoder bias (the paper's
  appendix F). Pinned, not removed: removing an event would change the sim
  context layout the world model was trained on."""
  events = env_cfg.events
  events["foot_friction"].params["ranges"] = (1.0, 1.0)
  events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
  events["encoder_bias"].params["bias_range"] = (0.0, 0.0)


def load_run(task_id: str, wandb_path: str) -> tuple[Any, Any, Any]:
  """``(api, run, runner_cfg)`` of a W&B training run (history_length 1 only)."""
  import wandb

  print(f"[INFO] Connecting to WandB run: {wandb_path}")
  api = wandb.Api()
  run = api.run(wandb_path)
  runner_cfg = load_runner_cfg(run.config)
  check_representation_matches(task_id, runner_cfg.representation)
  if runner_cfg.history_length != 1:
    raise ValueError(
      f"history_length={runner_cfg.history_length} is not supported "
      "(only history_length == 1)"
    )
  return api, run, runner_cfg


def load_checkpoint(api, run, checkpoint: str, wm, runner_cfg, device: str):
  """Load ``world_model.pt`` into ``wm`` and return ``(actor, model_dir,
  artifact)`` with the actor in eval mode on the motion slot only."""
  artifact = api.artifact(f"{run.entity}/{run.project}/model-{run.id}:{checkpoint}")
  print(f"[INFO] Checkpoint artifact: {artifact.name} (version {artifact.version})")
  model_dir = download_artifact_cached(artifact)
  wm.load_bundle(torch.load(model_dir / "world_model.pt", map_location=device))
  actor = build_actor(runner_cfg, wm, device)
  actor.set_slot_mix({"motion": 1.0})
  actor.load_state_dict(torch.load(model_dir / "actor.pt", map_location=device))
  actor.eval()
  return actor, model_dir, artifact


def act(env, wm, actor, proprio: bool, *, noisy: bool = False):
  """One deterministic policy step's input and output, as the runner's
  collection step builds them: ``(actions, full_state, motion_times, sim_ctx)``."""
  representation = wm.representation
  cmd = env.unwrapped.command_manager.get_term("motion")
  obs = env.get_observations()  # the env and the models share one device
  full_state = obs["full_state"]
  motion_times = cmd.time_steps.clone()
  rep_state = representation.represent(full_state)
  aux_state = representation.extract_aux_state(full_state)
  sim_ctx = wm.sim_context.read(env.unwrapped)
  sensor = representation.compute_actor_sensor(
    rep_state,
    sim_ctx,
    aux_state=aux_state,
    sim_actor_obs=obs["actor"] if proprio else None,
    noisy=noisy and proprio,
  )
  goals = {
    ts.name: ts.extract_training_goal(cmd.motion, motion_times, aux_state)
    for ts in actor.task_specs
    if ts.name == "motion"
  }
  actions = actor(build_actor_obs_td(goals, sensor.unsqueeze(1)))
  return actions, full_state, motion_times, sim_ctx


def evaluate(task_id: str, cfg: EvaluateConfig) -> dict:
  device = setup_device(cfg.device)
  env_cfg = load_env_cfg(task_id, play=False)
  if not cfg.randomize:
    pin_randomization(env_cfg)
  api, run, runner_cfg = load_run(task_id, cfg.wandb_path)

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  if cfg.motion_file is not None:
    files = resolve_motion_file(cfg.motion_file)
  else:
    artifacts = [a for a in run.used_artifacts() if a.type == "motions"]
    if not artifacts:
      raise ValueError("No --motion-file given and the run has no motions artifact")
    files = [str(download_artifact_cached(a) / "motion.npz") for a in artifacts]
  command_term.motion_file = files
  num_clips = len(files)
  print(f"[INFO] Evaluating {num_clips} clip(s)")

  # Whole-clip episodes from frame 0, no reset randomization.
  env_cfg.episode_length_s = int(1e9)
  command_term.pose_range = {}
  command_term.velocity_range = {}
  command_term.joint_position_range = (0.0, 0.0)
  env_cfg.seed = cfg.seed
  command_term.sampling_mode = "external"

  env_cfg.scene.num_envs = num_clips
  base = ManagerBasedRlEnv(
    cfg=env_cfg, device=device, render_mode="rgb_array" if cfg.video else None
  )
  disable_sim_overflow_warnings(base)
  if cfg.video:
    base = VideoRecorder(
      base,
      video_folder="videos",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )
    print(f"[INFO] Recording {cfg.video_length} frames of clip 0 to videos/")
  env = RslRlVecEnvWrapper(base)
  cmd = env.unwrapped.command_manager.get_term("motion")
  motion = cmd.motion
  ends = motion.motion_ends.to(device)
  if len(ends) != num_clips:
    raise RuntimeError(f"expected {num_clips} clips, motion loader has {len(ends)}")
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])

  # ponytail: overrides a private MotionCommand method; breaks if mjlab renames it.
  def start_of_own_clip(env_ids: torch.Tensor, probs: torch.Tensor) -> None:
    del probs  # external mode's bin distribution, unused here
    cmd.time_steps[env_ids] = starts[env_ids]

  cmd._sample_bins = start_of_own_clip

  wm = build_world_model(runner_cfg, env, device)
  actor, _, artifact = load_checkpoint(api, run, cfg.checkpoint, wm, runner_cfg, device)
  proprio = runner_cfg.actor_obs == "proprio"

  if cfg.stress_sweep:
    conditions = build_stress_grid(
      push_vels=cfg.push_vels,
      delay_steps=cfg.delay_steps,
      payload_masses=cfg.payload_masses,
      torque_scales=cfg.torque_scales,
    )
    sweep = run_stress_sweep(
      env,
      lambda e: act(e, wm, actor, proprio)[0],
      starts,
      ends,
      conditions=conditions,
      trials=cfg.stress_trials,
      seed=cfg.seed,
      push_interval_steps=cfg.push_interval_steps,
    )
    results = {
      "run": cfg.wandb_path,
      "seed": cfg.seed,
      "checkpoint": artifact.version,
      "stress_sweep": sweep,
    }
    if cfg.output_file:
      out = Path(cfg.output_file)
      out.parent.mkdir(parents=True, exist_ok=True)
      out.write_text(json.dumps(results, indent=2, allow_nan=False))
      print(f"[INFO] Wrote {cfg.output_file}")
    env.close()
    return results

  env.reset()
  base = env.unwrapped
  alive = torch.ones(num_clips, dtype=torch.bool, device=device)
  fell = torch.zeros(num_clips, dtype=torch.bool, device=device)
  reward_sum = torch.zeros(num_clips, device=device)
  steps = torch.zeros(num_clips, dtype=torch.long, device=device)
  with torch.inference_mode():
    while alive.any():
      actions = act(env, wm, actor, proprio)[0]
      _, rewards, dones, _ = env.step(actions)
      tm = base.termination_manager
      failed = (tm.terminated & ~tm.time_outs).to(device)
      reward_sum += torch.where(alive, rewards.to(device), 0.0)
      steps += alive
      ended = alive & dones.to(device).bool()
      fell |= ended & failed
      alive &= ~ended

  max_step = reward_ceiling(base.step_dt, base.cfg.rewards)
  rows = []
  for i in range(num_clips):
    frames = int((ends[i] - starts[i]).item())
    # frames - 1 steps: env.reset() already advances time_steps by one, so an
    # episode starts at start + 1 and motion_end fires after frames - 1 steps.
    if not fell[i] and int(steps[i]) != frames - 1:
      print(f"[WARN] clip {i}: {int(steps[i])} steps, expected {frames - 1}")
    rows.append(
      {
        "index": i,
        "clip": motion.motion_names[i],
        "frames": frames,
        "normalized_return": normalized_return(float(reward_sum[i]), max_step, frames),
        "fell": bool(fell[i]),
      }
    )
    r = rows[-1]
    print(
      f"{i:4d}  {r['clip']}  frames={frames}  "
      f"return={r['normalized_return']:.4f}  fell={r['fell']}"
    )
  mean = sum(r["normalized_return"] for r in rows) / num_clips
  failed_clips = sum(r["fell"] for r in rows)
  print(f"mean normalized return: {mean:.4f}")
  print(f"failed clips: {failed_clips} / {num_clips}")

  results = {
    "run": cfg.wandb_path,
    "seed": cfg.seed,
    "checkpoint": artifact.version,
    "clips": rows,
    "mean_normalized_return": mean,
    "failed_clips": failed_clips,
  }
  if cfg.output_file:
    out = Path(cfg.output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[INFO] Wrote {cfg.output_file}")
  env.close()
  return results


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(EvaluateConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  evaluate(chosen_task, args)


if __name__ == "__main__":
  main()
