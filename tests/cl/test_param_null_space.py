"""
Tests for ParamNullSpace (hippocortex/cl/param_null_space.py), the port of Mamba-CL's
per-parameter null space from baselines/inf-ssm/mamba_cl.py.

OWNER: Praveen Dedigama

CPU only, on a tiny real Vim (the model code of baselines/mamba-cl/utils/vim_mamba.py, as in
tests/models/test_backbone_vim.py). The reference implementation runs on the same model and
data, so the port is checked against it directly.
"""
import os
import sys

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("timm")
pytest.importorskip("scipy")

from hippocortex.cl.param_null_space import ParamNullSpace, adaptive_threshold  # noqa: E402
from hippocortex.models.backbone import MambaBackbone, _build_vim_small  # noqa: E402
from hippocortex.models.fake_defocus import TinyDefocus  # noqa: E402

INF_SSM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../baselines/inf-ssm"))
if INF_SSM_DIR not in sys.path:
    sys.path.insert(0, INF_SSM_DIR)
import mamba_cl  # noqa: E402  (the reference)

IMG = 32
DEPTH = 2
N_TOTAL = 20


def tiny_backbone(embed_dim: int = 32, seed: int = 0) -> MambaBackbone:
    """Tiny Vim (d_inner = 2 * embed_dim) behind the HippoCortex backbone, shared head."""
    torch.manual_seed(seed)
    model = _build_vim_small(None, num_classes=N_TOTAL, img_size=IMG, embed_dim=embed_dim, depth=DEPTH)
    return MambaBackbone(model=model, image_size=IMG, head_mode="shared", n_classes_total=N_TOTAL)


def images(task: int, n: int = 16) -> TensorDataset:
    g = torch.Generator().manual_seed(100 + task)
    return TensorDataset(torch.randn(n, 3, IMG, IMG, generator=g), torch.zeros(n, dtype=torch.long))


def loader(task: int) -> DataLoader:
    return DataLoader(images(task), batch_size=8, shuffle=False)


def trainable(bb: MambaBackbone) -> set[str]:
    return {n for n, p in bb.model.named_parameters() if p.requires_grad}


def protected_rows(ns: ParamNullSpace, name: str) -> torch.Tensor:
    """The singular directions of a parameter's covariance that are NOT in its null space."""
    _, S, Vt = torch.linalg.svd(ns.cov[name], full_matrices=True)
    return Vt[~adaptive_threshold(S)]


# ── which parameters, which side ─────────────────────────────────────────────

def test_every_trainable_backbone_parameter_has_its_own_reader():
    bb = tiny_backbone()
    ns = ParamNullSpace(bb.model, eta=0.95)
    assert set(ns.side) == trainable(bb)
    assert len(ns.side) == 9 * DEPTH            # x_proj_{step,B,C} x 2 directions, A_log, A_b_log, out_proj
    for name, side in ns.side.items():
        expected = "left" if name.endswith(("A_log", "A_b_log")) else "right"
        assert side == expected, name


def test_a_model_without_readers_is_rejected():
    with pytest.raises(ValueError, match="null_space: feature"):
        ParamNullSpace(TinyDefocus(embed_dim=32), eta=0.95)


@pytest.mark.parametrize("eta", [-0.1, 1.5])
def test_eta_outside_0_1_is_rejected(eta):
    with pytest.raises(ValueError, match="null_eta"):
        ParamNullSpace(tiny_backbone().model, eta=eta)


# ── collect / update ─────────────────────────────────────────────────────────

def test_collect_sums_the_covariances_of_every_task_and_restores_the_model():
    bb = tiny_backbone()
    bb.set_task_head(10)
    bb.train()
    grads_before = {n: p.requires_grad for n, p in bb.named_parameters()}

    ns = ParamNullSpace(bb.model, eta=0.95)
    ns.collect(bb, loader(0))
    first = {n: c.clone() for n, c in ns.cov.items()}
    ns.collect(bb, loader(1))
    alone = ParamNullSpace(bb.model, eta=0.95)
    alone.collect(bb, loader(1))

    d_inner = 2 * 32
    for n, c in ns.cov.items():
        assert c.shape == (d_inner, d_inner)
        torch.testing.assert_close(c, c.T)
        torch.testing.assert_close(c, first[n] + alone.cov[n])
    assert bb.training, "train mode not restored"
    assert {n: p.requires_grad for n, p in bb.named_parameters()} == grads_before


@pytest.mark.parametrize("n", [64, 768])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adaptive_threshold_equals_mamba_cl(n, seed):
    """Both branches: < 128 values (tiny models) and >= 128 with the Gaussian filter (Vim-small: 768)."""
    g = torch.Generator().manual_seed(seed)
    knee = n // 3
    svals = torch.cat([torch.rand(knee, generator=g) * 10 + 5, torch.rand(n - knee, generator=g) * 0.1])
    svals = svals.sort(descending=True).values
    assert torch.equal(adaptive_threshold(svals), mamba_cl.adaptive_threshold(svals))


@pytest.mark.parametrize("embed_dim", [32, 64])   # d_inner 64 and 128: both threshold branches
def test_projections_equal_mamba_cl_over_two_tasks(embed_dim):
    bb = tiny_backbone(embed_dim)
    ours = ParamNullSpace(bb.model, eta=0.95)
    ref = mamba_cl.NullSpace(bb.model, eta=0.95)

    for task in (0, 1):
        ref.collect(bb.model, images(task), batch_size=8, workers=0, device="cpu")  # also updates
        ours.collect(bb, loader(task))
        ours.update()

        assert set(ours.proj) == set(ref.proj) == trainable(bb)
        assert ours.side == ref.side
        assert ours.null_dims == ref.null_dims
        for name in ref.proj:
            torch.testing.assert_close(ours.cov[name], ref.cov[name], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(ours.proj[name], ref.proj[name], rtol=1e-5, atol=1e-6)


# ── project ──────────────────────────────────────────────────────────────────

def test_eta_one_removes_every_component_in_the_protected_directions():
    bb = tiny_backbone()
    ns = ParamNullSpace(bb.model, eta=1.0)
    ns.collect(bb, loader(0))
    ns.update()
    shapes = {n: p.shape for n, p in bb.model.named_parameters()}

    for name in ns.proj:
        update = torch.randn(shapes[name], generator=torch.Generator().manual_seed(5))
        projected = ns.project(name, update)
        prot = protected_rows(ns, name)
        assert 0 < ns.null_dims[name] < prot.shape[1], name
        leak = prot @ projected if ns.side[name] == "left" else projected @ prot.T
        assert leak.abs().max() < 1e-5 * projected.abs().max(), name
        assert projected.abs().max() > 0, name


def test_eta_zero_projection_is_the_identity():
    bb = tiny_backbone()
    ns = ParamNullSpace(bb.model, eta=0.0)
    ns.collect(bb, loader(0))
    ns.update()
    shapes = {n: p.shape for n, p in bb.model.named_parameters()}
    for name, P in ns.proj.items():
        assert torch.equal(P, torch.eye(P.shape[0])), name
        update = torch.randn(shapes[name])
        assert torch.equal(ns.project(name, update), update), name
