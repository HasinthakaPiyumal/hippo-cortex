"""CPU unit tests for ModAdam (baselines/mamba-cl/utils/mod_adam.py).

Verifies left vs right projection axis dispatch, eta=0 / eta=1 null-space
projection semantics, and exact agreement with torch.optim.Adam updates.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
MCL_UTILS = os.path.join(ROOT, "baselines", "mamba-cl", "utils")

RIGHT_READERS = (
    "interm_reader_step",
    "interm_reader_B",
    "interm_reader_C",
    "interm_reader_out",
)
LEFT_READERS = ("interm_reader_A",)


def _load_mod_adam(name: str = "_mcl_utils_mod_adam_test"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name,
            os.path.join(MCL_UTILS, "__init__.py"),
            submodule_search_locations=[MCL_UTILS],
        )
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        spec.loader.exec_module(pkg)
    return importlib.import_module(f"{name}.mod_adam").ModAdam


ModAdam = _load_mod_adam()


def _make_subspaces(dim: int, null_dim: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return orthonormal (V_prot, V_null) with shapes (dim, dim - null_dim) and (dim, null_dim)."""
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
    prot = q[:, : dim - null_dim]
    null = q[:, dim - null_dim :]
    return prot, null


def _make_projector(null_basis: torch.Tensor, eta: float) -> torch.Tensor:
    """Mamba-CL projector P = eta * N / ||N||_F + (1 - eta) * I, N = V_null V_null^T."""
    n = null_basis @ null_basis.T
    eye = torch.eye(n.shape[0], dtype=n.dtype)
    return eta * (n / torch.norm(n)) + (1.0 - eta) * eye


def _clone_param(shape: tuple[int, ...], seed: int) -> tuple[torch.nn.Parameter, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    init = torch.randn(shape, generator=gen)
    grad = torch.randn(shape, generator=gen)
    p = torch.nn.Parameter(init.clone())
    p.grad = grad.clone()
    return p, grad


@pytest.mark.parametrize("reader", RIGHT_READERS)
def test_right_readers_project_columns_and_match_adam_times_proj(reader: str) -> None:
    shape = (6, 12)
    p_mod, grad = _clone_param(shape, seed=11)
    p_ref = torch.nn.Parameter(p_mod.detach().clone())
    p_ref.grad = grad.clone()
    init = p_mod.detach().clone()

    _, v_null = _make_subspaces(shape[1], null_dim=5, seed=3)
    proj = _make_projector(v_null, eta=0.9)

    opt_mod = ModAdam([p_mod], {id(p_mod): {reader: proj}}, {}, lr=1e-2, foreach=True)
    opt_ref = torch.optim.Adam([p_ref], lr=1e-2, foreach=True)

    opt_mod.step()
    opt_ref.step()

    delta_mod = p_mod.detach() - init
    delta_ref = p_ref.detach() - init
    assert delta_mod.shape == shape
    assert torch.allclose(delta_mod, delta_ref @ proj, atol=1e-6, rtol=1e-5)


def test_left_reader_projects_rows_and_match_proj_times_adam() -> None:
    shape = (12, 4)  # A_log / A_b_log layout: (d_inner, d_state)
    p_mod, grad = _clone_param(shape, seed=19)
    p_ref = torch.nn.Parameter(p_mod.detach().clone())
    p_ref.grad = grad.clone()
    init = p_mod.detach().clone()

    _, v_null = _make_subspaces(shape[0], null_dim=5, seed=7)
    proj = _make_projector(v_null, eta=0.85)

    opt_mod = ModAdam([p_mod], {id(p_mod): {"interm_reader_A": proj}}, {}, lr=1e-2, foreach=True)
    opt_ref = torch.optim.Adam([p_ref], lr=1e-2, foreach=True)

    opt_mod.step()
    opt_ref.step()

    delta_mod = p_mod.detach() - init
    delta_ref = p_ref.detach() - init
    assert delta_mod.shape == shape
    assert torch.allclose(delta_mod, proj @ delta_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("reader,shape,axis", [
    ("interm_reader_step", (5, 10), 1),
    ("interm_reader_A", (10, 5), 0),
])
def test_mismatched_projection_shape_raises(reader: str, shape: tuple[int, int], axis: int) -> None:
    p, _ = _clone_param(shape, seed=23)
    wrong_dim = shape[axis] + 2
    bad_proj = torch.eye(wrong_dim)
    opt = ModAdam([p], {id(p): {reader: bad_proj}}, {}, lr=1e-2, foreach=True)
    with pytest.raises((RuntimeError, AssertionError)):
        opt.step()


@pytest.mark.parametrize("reader,shape,proj_dim", [
    ("interm_reader_out", (6, 10), 10),
    ("interm_reader_A", (10, 4), 10),
])
def test_eta_zero_matches_standard_adam(reader: str, shape: tuple[int, int], proj_dim: int) -> None:
    p_mod, grad = _clone_param(shape, seed=31)
    p_ref = torch.nn.Parameter(p_mod.detach().clone())
    p_ref.grad = grad.clone()

    _, v_null = _make_subspaces(proj_dim, null_dim=4, seed=5)
    proj = _make_projector(v_null, eta=0.0)  # equals identity

    opt_mod = ModAdam([p_mod], {id(p_mod): {reader: proj}}, {}, lr=5e-3, foreach=True)
    opt_ref = torch.optim.Adam([p_ref], lr=5e-3, foreach=True)

    opt_mod.step()
    opt_ref.step()

    assert torch.allclose(p_mod.detach(), p_ref.detach(), atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("reader,shape,side", [
    ("interm_reader_B", (6, 12), "right"),
    ("interm_reader_C", (6, 12), "right"),
    ("interm_reader_A", (12, 4), "left"),
])
def test_eta_one_zeros_protected_subspace_and_scales_null_space(
    reader: str, shape: tuple[int, int], side: str
) -> None:
    null_dim = 4
    proj_dim = shape[0] if side == "left" else shape[1]
    v_prot, v_null = _make_subspaces(proj_dim, null_dim=null_dim, seed=13)
    proj = _make_projector(v_null, eta=1.0)

    p_mod, grad = _clone_param(shape, seed=41)
    p_ref = torch.nn.Parameter(p_mod.detach().clone())
    p_ref.grad = grad.clone()
    init = p_mod.detach().clone()

    opt_mod = ModAdam([p_mod], {id(p_mod): {reader: proj}}, {}, lr=1e-2, foreach=True)
    opt_ref = torch.optim.Adam([p_ref], lr=1e-2, foreach=True)

    opt_mod.step()
    opt_ref.step()

    delta_mod = p_mod.detach() - init
    delta_ref = p_ref.detach() - init

    if side == "right":
        prot_component = delta_mod @ v_prot
        null_mod = delta_mod @ v_null
        null_ref = delta_ref @ v_null
    else:
        prot_component = v_prot.T @ delta_mod
        null_mod = v_null.T @ delta_mod
        null_ref = v_null.T @ delta_ref

    assert torch.allclose(prot_component, torch.zeros_like(prot_component), atol=1e-6)
    # ||N||_F = sqrt(null_dim), so eta=1 scales null-space components by 1 / sqrt(null_dim)
    assert torch.allclose(null_mod, null_ref / math.sqrt(null_dim), atol=1e-6, rtol=1e-5)
