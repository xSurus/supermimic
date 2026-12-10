"""Matched PPO tracking task configurations for Unitree G1.

Provides ``SuperMimic-Matched-PPO-G1`` (Nominal) and
``SuperMimic-Matched-PPO-DR-G1`` (Full-DR) so PPO baselines share identical
rewards, terminations, ``anchor_body_name = "pelvis"``, motion command, and
concatenated actor+goal observation space with ``SuperMimic-GenCoord-G1``.

Launch 6-run Matched PPO baseline (Nominal x 3 seeds, Full-DR x 3 seeds)::

  for seed in 0 1 2; do
    uv run python -m supermimic.tasks.ppo_matched_cfg SuperMimic-Matched-PPO-G1 \\
      --env.commands.motion.motion-file <path/to/motions> \\
      --agent.seed $seed --agent.run-name matched_ppo_nominal_s${seed}
  done

  for seed in 0 1 2; do
    uv run python -m supermimic.tasks.ppo_matched_cfg SuperMimic-Matched-PPO-DR-G1 \\
      --env.commands.motion.motion-file <path/to/motions> \\
      --agent.seed $seed --agent.run-name matched_ppo_dr_s${seed}
  done
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import mjlab.envs.mdp as mdp
import torch
from mjlab.actuator import (
  BuiltinDcMotorActuator,
  BuiltinPdActuator,
  BuiltinPositionActuator,
  IdealPdActuator,
)
from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.xml_actuator import XmlActuator
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from mjlab.tasks.tracking.tracking_env_cfg import VELOCITY_RANGE

from .env_cfgs import (
  _sensor_actor_group,
  motion_anchor_ori_b,
  motion_command_window,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

MATCHED_PPO_NOMINAL_TASK_ID = "SuperMimic-Matched-PPO-G1"
MATCHED_PPO_DR_TASK_ID = "SuperMimic-Matched-PPO-DR-G1"

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


@requires_model_fields("actuator_forcerange", "jnt_actfrcrange", "tendon_actfrcrange")
def shared_scale_effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  scale_range: tuple[float, float] = (0.7, 1.1),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Scale all actuator effort limits per env by one shared scalar factor."""
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  low, high = scale_range
  shared_scale = torch.empty((len(env_ids), 1), device=env.device).uniform_(low, high)

  if isinstance(asset_cfg.actuator_ids, list):
    actuators = [asset.actuators[i] for i in asset_cfg.actuator_ids]
  elif isinstance(asset_cfg.actuator_ids, slice):
    actuators = asset.actuators[asset_cfg.actuator_ids]
  else:
    actuators = [asset.actuators[asset_cfg.actuator_ids]]

  for actuator in actuators:
    ctrl_ids = actuator.global_ctrl_ids
    if isinstance(actuator, (BuiltinPositionActuator, BuiltinDcMotorActuator)) or (
      isinstance(actuator, XmlActuator) and actuator.command_field == "position"
    ):
      default_forcerange = env.sim.get_default_field("actuator_forcerange")
      env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 0] = (
        default_forcerange[ctrl_ids, 0] * shared_scale
      )
      env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
        default_forcerange[ctrl_ids, 1] * shared_scale
      )
    elif isinstance(actuator, IdealPdActuator):
      assert actuator.default_force_limit is not None
      actuator.set_effort_limit(
        env_ids,
        effort_limit=actuator.default_force_limit[env_ids] * shared_scale,
      )
    elif isinstance(actuator, BuiltinPdActuator):
      if actuator.transmission_type == TransmissionType.JOINT:
        field = "jnt_actfrcrange"
        target_global_ids = asset.indexing.joint_ids[actuator.target_ids]
      else:
        field = "tendon_actfrcrange"
        target_global_ids = asset.indexing.tendon_ids[actuator.target_ids]
      arr = getattr(env.sim.model, field)
      default = env.sim.get_default_field(field)
      arr[env_ids[:, None], target_global_ids, 0] = (
        default[target_global_ids, 0] * shared_scale
      )
      arr[env_ids[:, None], target_global_ids, 1] = (
        default[target_global_ids, 1] * shared_scale
      )
    else:
      raise TypeError(
        f"shared_scale_effort_limits does not support {type(actuator).__name__}"
      )


def _matched_actor_group(*, enable_corruption: bool) -> ObservationGroupCfg:
  """Concatenated sensor proprio + actor motion goal for PPO.

  Matches the deployed ``SuperMimic-GenCoord-G1`` proprio actor input:
  sensor terms (``projected_gravity``, ``base_ang_vel``, ``joint_pos``,
  ``joint_vel``, ``actions``) concatenated with the actor motion goal
  (``command`` future joint window and ``motion_anchor_ori_b``).
  """
  sensor_group = _sensor_actor_group()
  terms: dict[str, ObservationTermCfg] = {
    "command": ObservationTermCfg(func=motion_command_window),
    "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
    **sensor_group.terms,
  }
  return ObservationGroupCfg(
    terms=terms,
    concatenate_terms=True,
    enable_corruption=enable_corruption,
  )


def matched_ppo_env_cfg(
  play: bool = False,
  *,
  domain_randomization: bool = False,
  delay_max_lag: int = 3,
  torso_mass_range: tuple[float, float] = (-1.0, 4.0),
  torque_scale_range: tuple[float, float] = (0.7, 1.1),
) -> ManagerBasedRlEnvCfg:
  """Create matched PPO tracking config with exact SuperMimic-GenCoord-G1 parity.

  Parity fixes relative to ``Mjlab-Tracking-Flat-Unitree-G1``:
  1. ``anchor_body_name = "pelvis"`` (instead of ``"torso_link"``).
  2. ``push_robot`` dropped in Nominal mode (enabled only when
     ``domain_randomization=True`` and ``not play``).
  3. ``joint_limit`` reward weight set to ``-2.0`` (instead of ``-10.0``).
  4. ``self_collisions`` reward popped.
  5. ``ee_body_pos`` termination popped.
  6. ``obs["actor"]`` concatenates SuperMimic's sensor proprio terms with the
     actor motion goal (``command`` + ``motion_anchor_ori_b``).
  """
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)

  # Match SuperMimic-GenCoord-G1 anchor body, rewards, and terminations.
  cfg.commands["motion"].anchor_body_name = "pelvis"
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  cfg.terminations.pop("ee_body_pos", None)

  # Concatenated actor + motion goal observation group for rsl_rl.
  cfg.observations["actor"] = _matched_actor_group(enable_corruption=not play)

  # Nominal events match SuperMimic-GenCoord-G1 exactly.
  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }

  if domain_randomization:
    # Multi-step actuator command delay (0..delay_max_lag steps) via ActuatorCfg.
    if not play and delay_max_lag > 0:
      robot_cfg = cfg.scene.entities["robot"]
      assert robot_cfg.articulation is not None
      delayed_actuators = tuple(
        dataclasses.replace(act, delay_min_lag=0, delay_max_lag=delay_max_lag)
        for act in robot_cfg.articulation.actuators
      )
      robot_cfg.articulation = dataclasses.replace(
        robot_cfg.articulation, actuators=delayed_actuators
      )

    # Interval velocity pushes (disabled in play mode).
    if not play:
      cfg.events["push_robot"] = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
      )

    # Torso payload mass randomization.
    cfg.events["torso_mass"] = EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": torso_mass_range,
      },
    )

    # Shared-scale torque limit randomization (1 scalar per env).
    cfg.events["torque_scale"] = EventTermCfg(
      mode="startup",
      func=shared_scale_effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "scale_range": torque_scale_range,
      },
    )

  return cfg


def matched_ppo_dr_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Full-DR matched PPO tracking config (pushes, delay, torso mass, torque DR)."""
  return matched_ppo_env_cfg(play=play, domain_randomization=True)


def matched_ppo_runner_cfg(
  experiment_name: str = "supermimic_matched_ppo",
) -> RslRlOnPolicyRunnerCfg:
  """PPO runner config matching G1 tracking hyperparameters."""
  cfg = unitree_g1_tracking_ppo_runner_cfg()
  cfg.experiment_name = experiment_name
  return cfg


def register_matched_ppo_tasks() -> None:
  """Register Nominal and Full-DR matched PPO tasks in the mjlab task registry."""
  for task_id, env_fn, exp_name in (
    (
      MATCHED_PPO_NOMINAL_TASK_ID,
      matched_ppo_env_cfg,
      "supermimic_matched_ppo_nominal",
    ),
    (
      MATCHED_PPO_DR_TASK_ID,
      matched_ppo_dr_env_cfg,
      "supermimic_matched_ppo_dr",
    ),
  ):
    try:
      register_mjlab_task(
        task_id=task_id,
        env_cfg=env_fn(play=False),
        play_env_cfg=env_fn(play=True),
        rl_cfg=matched_ppo_runner_cfg(experiment_name=exp_name),
        runner_cls=MotionTrackingOnPolicyRunner,
      )
    except ValueError:
      pass


def main() -> None:
  """CLI entrypoint that registers SuperMimic tasks and delegates to mjlab train."""
  import mjlab.tasks  # noqa: F401
  from mjlab.scripts.train import main as mjlab_train_main

  import supermimic.tasks  # noqa: F401

  mjlab_train_main()


if __name__ == "__main__":
  main()
