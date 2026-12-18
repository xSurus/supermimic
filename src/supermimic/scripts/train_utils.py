"""Shared utilities for training scripts."""

from __future__ import annotations

import torch
import wandb
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends

from supermimic.utils.wandb_artifacts import download_artifact_cached


def download_registry_motions(registry_name: str | None) -> str | list[str] | None:
  """Download motion files from W&B registry artifacts.

  Supports comma-separated registry names for multi-motion.
  Returns a single path string if one motion, a list if multiple, or None.
  """
  if not registry_name:
    return None

  names = [n.strip() for n in registry_name.split(",")]
  api = wandb.Api()

  paths = []
  for name in names:
    if ":" not in name:
      name = name + ":latest"
    artifact = api.artifact(name)
    paths.append(str(download_artifact_cached(artifact) / "motion.npz"))

  print(f"[INFO] Loaded {len(paths)} motion(s)")
  return paths if len(paths) > 1 else paths[0]


def setup_device(device: str | None = None) -> str:
  """Configure torch backends and resolve device."""
  configure_torch_backends()
  return device or ("cuda:0" if torch.cuda.is_available() else "cpu")


def disable_sim_overflow_warnings(env: object) -> bool:
  """Silence MuJoCo Warp per-world ``wp.printf`` overflow warnings on ``env``.

  MuJoCo Warp defaults ``wp_model.opt.warn_overflow`` to ``OverflowType.ALL``
  and bakes that bitmask into Warp kernels via ``wp.static``. When CUDA graphs
  are active, re-captures them so the silent kernels take effect. Returns True
  if ``warn_overflow`` was cleared.
  """
  base = getattr(env, "unwrapped", env)
  sim = getattr(base, "sim", None)
  wp_model = getattr(sim, "wp_model", None)
  wp_opt = getattr(wp_model, "opt", None)
  if wp_opt is None or not hasattr(wp_opt, "warn_overflow"):
    return False
  if wp_opt.warn_overflow == 0:
    return False
  wp_opt.warn_overflow = 0
  if getattr(sim, "use_cuda_graph", False) and callable(
    getattr(sim, "create_graph", None)
  ):
    sim.create_graph()
  return True


def create_env(
  env_cfg: ManagerBasedRlEnvCfg, num_envs: int, device: str
) -> RslRlVecEnvWrapper:
  """Set ``env_cfg.scene.num_envs`` and build a wrapped RL environment."""
  env_cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  disable_sim_overflow_warnings(env)
  return RslRlVecEnvWrapper(env)
