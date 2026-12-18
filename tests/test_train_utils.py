"""Unit tests for training script utilities."""

from __future__ import annotations

from types import SimpleNamespace

from supermimic.scripts.train_utils import disable_sim_overflow_warnings


def test_disable_sim_overflow_warnings_clears_and_recaptures_graph() -> None:
  recaptured = 0

  def create_graph() -> None:
    nonlocal recaptured
    recaptured += 1

  opt = SimpleNamespace(warn_overflow=0xFF)
  sim = SimpleNamespace(
    wp_model=SimpleNamespace(opt=opt),
    use_cuda_graph=True,
    create_graph=create_graph,
  )
  wrapped = SimpleNamespace(unwrapped=SimpleNamespace(sim=sim))

  assert disable_sim_overflow_warnings(wrapped) is True
  assert opt.warn_overflow == 0
  assert recaptured == 1

  # Idempotent when already cleared: should not recapture again.
  assert disable_sim_overflow_warnings(wrapped) is False
  assert recaptured == 1


def test_disable_sim_overflow_warnings_no_graph_skips_recapture() -> None:
  recaptured = 0

  def create_graph() -> None:
    nonlocal recaptured
    recaptured += 1

  opt = SimpleNamespace(warn_overflow=7)
  sim = SimpleNamespace(
    wp_model=SimpleNamespace(opt=opt),
    use_cuda_graph=False,
    create_graph=create_graph,
  )
  env = SimpleNamespace(sim=sim)

  assert disable_sim_overflow_warnings(env) is True
  assert opt.warn_overflow == 0
  assert recaptured == 0


def test_disable_sim_overflow_warnings_handles_missing_attrs() -> None:
  assert disable_sim_overflow_warnings(SimpleNamespace()) is False
  assert disable_sim_overflow_warnings(SimpleNamespace(sim=None)) is False
  assert (
    disable_sim_overflow_warnings(
      SimpleNamespace(
        sim=SimpleNamespace(wp_model=SimpleNamespace(opt=SimpleNamespace()))
      )
    )
    is False
  )
