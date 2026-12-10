"""Per-env sim-context conditioning for the world model."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
from mjlab.actuator import (
  BuiltinDcMotorActuator,
  BuiltinPdActuator,
  BuiltinPositionActuator,
  IdealPdActuator,
)
from mjlab.actuator.actuator import TransmissionType
from mjlab.actuator.xml_actuator import XmlActuator
from mjlab.envs.mdp.dr._types import resolve_distribution
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


_DEGENERATE_HALF_WIDTH = 1e-3
"""Half-widths at or below this are treated as constant. Float32 ULP for
O(1) values is ~1e-7; dividing ``(raw - mean)`` by ``half_width`` amplifies
that noise by ``1/half_width``. At 1e-3 the worst-case amplified noise is
~1e-4 — well below the [-1, 1] signal range. Below ~1e-6 the noise
overwhelms the signal entirely. All default DR ranges
(foot_friction ±0.45, base_com ±0.025–0.05, encoder_bias ±0.01) clear
this threshold."""


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range → (mean, scale). Half-widths below the precision floor get
  scale=1.0 so ``(raw - mean) ≈ 0`` instead of amplifying float-ULP noise."""
  assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices and ``dim``; return each column's DR range ``(lo, hi)``."""
    ...

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return raw per-env values of shape ``(num_envs, dim)``."""
    ...

  @staticmethod
  def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
    """Asset-local entity index → mjModel global index. DR writes at global
    ids; reading at asset-local silently returns an unrandomized neighbor."""
    return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


class FootFrictionSpec(SimContextSpec):
  """Per-env tangential foot friction read from one matching geom.

  mjlab's ``foot_friction`` event uses ``shared_random=True``, so all matching
  geoms in one env carry the same value; we read from the first match.
  """

  name = "foot_friction"
  dim = 1

  def __init__(self) -> None:
    self._geom_idx: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"FootFrictionSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]

    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    pattern = asset_cfg.geom_names
    if isinstance(pattern, str):
      pat = re.compile(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
    elif isinstance(pattern, (list, tuple)) and pattern:
      name_set = set(pattern)
      matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
    else:
      raise ValueError(f"FootFrictionSpec: '{self.name}' has empty geom_names")
    if not matches:
      raise ValueError(
        f"FootFrictionSpec: no geoms in '{asset_cfg.name}' match {pattern!r}"
      )
    self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
    return [ranges[0] if isinstance(ranges, dict) else ranges]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._geom_idx is None:
      raise RuntimeError("FootFrictionSpec.read() called before bind()")
    return env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]


class CoMOffsetSpec(SimContextSpec):
  name = "base_com"
  dim = 3

  def __init__(self) -> None:
    self._body_id: int | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"CoMOffsetSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    ranges = params["ranges"]
    asset_cfg = params["asset_cfg"]
    if len(asset_cfg.body_names) != 1:
      raise ValueError(
        f"CoMOffsetSpec: expected exactly 1 body_name, got {asset_cfg.body_names!r}"
      )
    body_name = asset_cfg.body_names[0]
    asset = env.scene[asset_cfg.name]
    self._body_id = self._global_entity_id(
      asset, "body", asset.body_names.index(body_name)
    )
    return [ranges[i] for i in range(self.dim)]

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_id is None:
      raise RuntimeError("CoMOffsetSpec.read() called before bind()")
    return env.sim.model.body_ipos[:, self._body_id, :]


class EncoderBiasSpec(SimContextSpec):
  name = "encoder_bias"
  dim = 0  # set in bind() from asset.num_joints

  def __init__(self) -> None:
    self._asset_name: str | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"EncoderBiasSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    self._asset_name = asset_cfg.name
    self.dim = env.scene[self._asset_name].num_joints
    return [params["bias_range"]] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._asset_name is None:
      raise RuntimeError("EncoderBiasSpec.read() called before bind()")
    return env.scene[self._asset_name].data.encoder_bias


def _resolve_body_local_indices(asset, body_names) -> list[int]:
  """Match ``body_names`` (string regex or sequence of names/regexes) against ``asset.body_names``."""
  if isinstance(body_names, str):
    patterns = (body_names,)
  elif isinstance(body_names, (list, tuple)) and body_names:
    patterns = tuple(body_names)
  else:
    raise ValueError("body_names must be a non-empty string or sequence")
  compiled = [re.compile(f"^{p}$" if not p.startswith("^") else p) for p in patterns]
  matches: list[int] = []
  for idx, name in enumerate(asset.body_names):
    if any(pat.match(name) for pat in compiled):
      matches.append(idx)
  return matches


class BodyMassSpec(SimContextSpec):
  """Per-env body mass read from ``sim.model.body_mass`` (e.g. torso payload).

  Normalizes against the true post-operation mass range using ``sim.get_default_field``
  when available (``add`` shifts by default mass, ``scale`` multiplies default mass,
  ``abs`` uses the range directly).
  """

  name = "torso_mass"
  dim = 0  # set in bind() from matching bodies

  def __init__(self) -> None:
    self._body_ids: list[int] | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"BodyMassSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    matches = _resolve_body_local_indices(asset, asset_cfg.body_names)
    if not matches:
      raise ValueError(
        f"BodyMassSpec: no bodies in '{asset_cfg.name}' match {asset_cfg.body_names!r}"
      )
    self._body_ids = [self._global_entity_id(asset, "body", i) for i in matches]
    self.dim = len(self._body_ids)

    raw_ranges = params["ranges"]
    lo, hi = raw_ranges[0] if isinstance(raw_ranges, dict) else raw_ranges
    operation = str(params.get("operation", "scale"))
    get_default = getattr(env.sim, "get_default_field", None)
    default_mass = get_default("body_mass") if callable(get_default) else None

    out_ranges: list[tuple[float, float]] = []
    for bid in self._body_ids:
      if default_mass is not None:
        base = float(default_mass[bid].item())
        if operation == "add":
          out_ranges.append((base + lo, base + hi))
        elif operation == "scale":
          out_ranges.append((base * lo, base * hi))
        else:
          out_ranges.append((lo, hi))
      else:
        out_ranges.append((lo, hi))
    return out_ranges

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_ids is None:
      raise RuntimeError("BodyMassSpec.read() called before bind()")
    return env.sim.model.body_mass[:, self._body_ids]


class PseudoInertiaMassSpec(SimContextSpec):
  """Per-env mass-scale ratios from ``dr.pseudo_inertia`` (whole-body or subset).

  Reads ``body_mass / default_body_mass`` for every positive-mass matched body.
  Under ``dr.pseudo_inertia(alpha_range=(lo, hi))``, each body's mass scales by
  ``exp(2 * alpha)``, so every column lies in ``[exp(2*lo), exp(2*hi)]``.
  """

  name = "whole_body_inertia"
  dim = 0  # set in bind()

  def __init__(self) -> None:
    self._body_ids: list[int] | None = None
    self._default_mass: torch.Tensor | None = None

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(
        f"PseudoInertiaMassSpec: no event '{self.name}' on env.cfg.events"
      )
    params = event_cfg.params
    asset_cfg = params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset = env.scene[asset_cfg.name]
    matches = _resolve_body_local_indices(asset, asset_cfg.body_names)
    if not matches:
      raise ValueError(
        f"PseudoInertiaMassSpec: no bodies in '{asset_cfg.name}' match "
        f"{asset_cfg.body_names!r}"
      )
    global_ids = [self._global_entity_id(asset, "body", i) for i in matches]

    get_default = getattr(env.sim, "get_default_field", None)
    if callable(get_default):
      default_all = get_default("body_mass")
      valid_pairs = [
        (bid, float(default_all[bid].item()))
        for bid in global_ids
        if float(default_all[bid].item()) > 0.0
      ]
    else:
      valid_pairs = [(bid, 1.0) for bid in global_ids]

    if not valid_pairs:
      raise ValueError(
        f"PseudoInertiaMassSpec: no positive-mass bodies matched in '{asset_cfg.name}'"
      )
    self._body_ids = [bid for bid, _ in valid_pairs]
    self._default_mass = torch.tensor(
      [m for _, m in valid_pairs], dtype=torch.float32, device=env.device
    )
    self.dim = len(self._body_ids)

    alpha_lo, alpha_hi = params.get("alpha_range", (0.0, 0.0))
    ratio_range = (math.exp(2.0 * alpha_lo), math.exp(2.0 * alpha_hi))
    return [ratio_range] * self.dim

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._body_ids is None or self._default_mass is None:
      raise RuntimeError("PseudoInertiaMassSpec.read() called before bind()")
    mass = env.sim.model.body_mass[:, self._body_ids]
    default = self._default_mass.to(device=mass.device, dtype=mass.dtype)
    return mass / default


@requires_model_fields("actuator_forcerange", "jnt_actfrcrange", "tendon_actfrcrange")
def shared_effort_limits(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  effort_limit_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Literal["uniform", "log_uniform"] = "uniform",
) -> None:
  """Randomize all selected actuator effort limits with one shared per-env scale.

  Unlike ``mjlab.envs.mdp.dr.effort_limits`` (which draws independent scales per
  actuator), this draws a single scalar multiplier per environment so the world
  model needs only 1 ``sim_ctx`` dimension (via :class:`EffortScaleSpec`).
  """
  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)

  if isinstance(asset_cfg.actuator_ids, list):
    actuators = [asset.actuators[i] for i in asset_cfg.actuator_ids]
  else:
    actuators = asset.actuators[asset_cfg.actuator_ids]
  if not isinstance(actuators, list):
    actuators = [actuators]

  dist = resolve_distribution(distribution)
  shared_scale = dist.sample(
    torch.tensor(effort_limit_range[0], device=env.device),
    torch.tensor(effort_limit_range[1], device=env.device),
    (len(env_ids), 1),
    env.device,
  )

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
        field_name = "jnt_actfrcrange"
        target_global_ids = asset.indexing.joint_ids[actuator.target_ids]
      else:
        field_name = "tendon_actfrcrange"
        target_global_ids = asset.indexing.tendon_ids[actuator.target_ids]
      arr = getattr(env.sim.model, field_name)
      default = env.sim.get_default_field(field_name)
      arr[env_ids[:, None], target_global_ids, 0] = (
        default[target_global_ids, 0] * shared_scale
      )
      arr[env_ids[:, None], target_global_ids, 1] = (
        default[target_global_ids, 1] * shared_scale
      )
    else:
      raise TypeError(
        f"shared_effort_limits does not support actuator type {type(actuator).__name__}"
      )


class EffortScaleSpec(SimContextSpec):
  """Per-env scalar torque-limit multiplier set by :func:`shared_effort_limits`."""

  name = "effort_scale"
  dim = 1

  def __init__(self) -> None:
    self._mode: str | None = None
    self._field_name: str | None = None
    self._index: int | None = None
    self._actuator = None
    self._default_upper: float = 1.0

  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    event_cfg = env.cfg.events.get(self.name)
    if event_cfg is None:
      raise RuntimeError(f"EffortScaleSpec: no event '{self.name}' on env.cfg.events")
    params = event_cfg.params
    asset_cfg = params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset = env.scene[asset_cfg.name]

    actuators = list(asset.actuators)
    if not actuators:
      raise ValueError(f"EffortScaleSpec: asset '{asset_cfg.name}' has no actuators")

    get_default = getattr(env.sim, "get_default_field", None)
    for actuator in actuators:
      if isinstance(actuator, IdealPdActuator):
        assert actuator.default_force_limit is not None
        base = float(actuator.default_force_limit[0, 0].item())
        if base > 0.0:
          self._mode = "ideal_pd"
          self._actuator = actuator
          self._default_upper = base
          return [params["effort_limit_range"]]
      elif isinstance(actuator, BuiltinPdActuator):
        if actuator.transmission_type == TransmissionType.JOINT:
          field_name = "jnt_actfrcrange"
          gid = int(asset.indexing.joint_ids[actuator.target_ids][0].item())
        else:
          field_name = "tendon_actfrcrange"
          gid = int(asset.indexing.tendon_ids[actuator.target_ids][0].item())
        base = (
          float(get_default(field_name)[gid, 1].item())
          if callable(get_default)
          else 1.0
        )
        if base > 0.0:
          self._mode = "model_field"
          self._field_name = field_name
          self._index = gid
          self._default_upper = base
          return [params["effort_limit_range"]]
      else:
        gid = int(actuator.global_ctrl_ids[0].item())
        base = (
          float(get_default("actuator_forcerange")[gid, 1].item())
          if callable(get_default)
          else 1.0
        )
        if base > 0.0:
          self._mode = "model_field"
          self._field_name = "actuator_forcerange"
          self._index = gid
          self._default_upper = base
          return [params["effort_limit_range"]]

    raise ValueError(
      f"EffortScaleSpec: no actuator in '{asset_cfg.name}' has positive effort limit"
    )

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self._mode is None:
      raise RuntimeError("EffortScaleSpec.read() called before bind()")
    if self._mode == "ideal_pd":
      assert self._actuator is not None and self._actuator.force_limit is not None
      return self._actuator.force_limit[:, 0:1] / self._default_upper
    assert self._field_name is not None and self._index is not None
    arr = getattr(env.sim.model, self._field_name)
    return arr[:, self._index : self._index + 1, 1] / self._default_upper


class SimContext(nn.Module):
  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
    super().__init__()
    self.specs = list(specs)
    stats = [_mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats]))
    self.register_buffer("scale", torch.tensor([s for _, s in stats]))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    """Discover, build, bind, and validate from the env's active DR events.

    Spec order here is the column layout of the normalized context: the replay
    buffer's ``sim_ctx`` field and the Dynamics input.
    """
    candidates: tuple[type[SimContextSpec], ...] = (
      FootFrictionSpec,
      CoMOffsetSpec,
      EncoderBiasSpec,
      BodyMassSpec,
      PseudoInertiaMassSpec,
      EffortScaleSpec,
    )
    specs = [c() for c in candidates if c.name in env.cfg.events]
    if not specs:
      raise RuntimeError(
        "No sim_ctx specs derived from env.cfg.events. "
        "Enable at least one DR event (foot_friction, base_com, encoder_bias, "
        "torso_mass, whole_body_inertia, effort_scale) in the task cfg."
      )
    return cls(specs, [r for s in specs for r in s.bind(env)]).to(env.device)

  @property
  def output_dim(self) -> int:
    return sum(spec.dim for spec in self.specs)

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized per-env context ``(num_envs, output_dim)``, in spec order."""
    return (torch.cat([s.read(env) for s in self.specs], -1) - self.mean) / self.scale

  def find(self, name: str) -> slice | None:
    """The columns spec ``name`` occupies in a normalized context."""
    offset = 0
    for spec in self.specs:
      if spec.name == name:
        return slice(offset, offset + spec.dim)
      offset += spec.dim
    return None

  def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
    """Raw values of ``columns`` in the normalized context ``sim_ctx``."""
    return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
