"""
Tests for the per-parameter null space inside the Trainer (training.null_space: param).

OWNER: Praveen Dedigama

CPU only, on a tiny real Vim with the shared head (the HippoCortex protocol): consolidation
builds the null space of every trainable backbone parameter, and Phase 2 projects the optimizer
update, as baselines/inf-ssm/mamba_cl.py does.
"""
import logging

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("timm")
pytest.importorskip("scipy")

from hippocortex.cl.null_space_projector import NullSpaceProjector  # noqa: E402
from hippocortex.cl.param_null_space import ParamNullSpace, adaptive_threshold  # noqa: E402
from hippocortex.cl.stats_buffer import StatsBuffer  # noqa: E402
from hippocortex.models.backbone import MambaBackbone, _build_vim_small  # noqa: E402
from hippocortex.models.fake_defocus import TinyDefocus  # noqa: E402
from hippocortex.models.swr_generator import SWRGenerator  # noqa: E402
from hippocortex.training.trainer import Trainer  # noqa: E402

IMG = 32
D = 32          # embed_dim; d_inner = 64
DEPTH = 2
N_TOTAL = 20
PER_TASK = 10
N_PROJECTED = 9 * DEPTH


def make_trainer(backbone: MambaBackbone | None = None, **training) -> Trainer:
    torch.manual_seed(0)
    if backbone is None:
        model = _build_vim_small(None, num_classes=N_TOTAL, img_size=IMG, embed_dim=D, depth=DEPTH)
        backbone = MambaBackbone(model=model, image_size=IMG, head_mode="shared", n_classes_total=N_TOTAL)
    t = dict(lr=1e-2, head_lr_scale=1.0, weight_decay=0.0, head_weight_decay=0.0,
             betas=[0.9, 0.999], epochs_warmup=0, epochs_joint=1, epochs_consolidation=1,
             grad_clip=1.0, kl_weight=1e-3, use_amp=False, consolidate=True,
             cvae_lr=1e-3, cvae_batch_size=8, replay_samples=8,
             null_space="param", null_eta=0.95)
    t.update(training)
    cfg = OmegaConf.create({"dataset": {"n_classes_per_task": PER_TASK}, "training": t})
    swr = SWRGenerator(hidden_dim=D, latent_dim=8, n_tasks=4)
    return Trainer(backbone, swr, NullSpaceProjector(rank_budget=8), StatsBuffer(), cfg)


def make_loader(task: int, n: int = 16) -> DataLoader:
    g = torch.Generator().manual_seed(1000 + task)
    x = torch.randn(n, 3, IMG, IMG, generator=g)
    y = torch.randint(0, PER_TASK, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def trainable(tr: Trainer) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in tr.backbone.model.named_parameters() if p.requires_grad}


def one_step_on_task_1(tr: Trainer) -> dict[str, torch.Tensor]:
    """Start task 1 and run one Phase-2 step; returns every trainable parameter's change."""
    tr._start_task(1)
    before = {n: p.detach().clone() for n, p in trainable(tr).items()}
    images, labels = next(iter(make_loader(1)))
    torch.manual_seed(9)
    tr._joint_step(1, images, labels)
    return {n: p.detach() - before[n] for n, p in trainable(tr).items()}


# ── consolidation builds the null space ──────────────────────────────────────

def test_consolidation_builds_a_null_space_for_every_trainable_backbone_parameter():
    tr = make_trainer()
    metrics = tr.train_task(0, make_loader(0))

    ns = tr.param_null_space
    assert metrics["proj_params_projected"] == 0          # task 0: nothing to protect yet
    assert set(ns.proj) == set(trainable(tr))
    assert len(ns.proj) == N_PROJECTED
    assert all(0 < k < 2 * D for k in ns.null_dims.values())


def test_the_null_space_is_built_from_the_collect_loader():
    tr = make_trainer()
    tr.train_task(0, make_loader(0), collect_loader=make_loader(5))

    expected = ParamNullSpace(tr.backbone.model, eta=0.95)
    expected.collect(tr.backbone, make_loader(5))           # same weights: Phase 3 does not train
    other = ParamNullSpace(tr.backbone.model, eta=0.95)
    other.collect(tr.backbone, make_loader(0))
    for n, c in tr.param_null_space.cov.items():
        torch.testing.assert_close(c, expected.cov[n])
        assert not torch.allclose(c, other.cov[n])


# ── Phase 2 projects the update ──────────────────────────────────────────────

def test_eta_one_update_has_no_component_in_the_protected_directions():
    """Weight decay on: the whole AdamW change is projected, decay included."""
    tr = make_trainer(null_eta=1.0, weight_decay=0.05)
    tr.train_task(0, make_loader(0))
    deltas = one_step_on_task_1(tr)

    ns = tr.param_null_space
    for name, delta in deltas.items():
        _, S, Vt = torch.linalg.svd(ns.cov[name], full_matrices=True)
        prot = Vt[~adaptive_threshold(S)]                    # directions the old inputs use
        leak = prot @ delta if ns.side[name] == "left" else delta @ prot.T
        assert delta.norm() > 0, f"{name} did not move"
        assert leak.norm() < 1e-4 * delta.norm(), f"{name} moved in a protected direction"


def test_warmup_updates_are_projected_too():
    """Phase 1 must not move the backbone in the protected directions either (Mamba-CL projects every epoch)."""
    tr = make_trainer(null_eta=1.0, epochs_warmup=1, epochs_joint=0)
    tr.train_task(0, make_loader(0))
    tr._start_task(1)
    before = {n: p.detach().clone() for n, p in trainable(tr).items()}
    tr._run_warmup(1, make_loader(1))
    ns = tr.param_null_space
    for name, p in trainable(tr).items():
        delta = p.detach() - before[name]
        _, S, Vt = torch.linalg.svd(ns.cov[name], full_matrices=True)
        prot = Vt[~adaptive_threshold(S)]
        leak = prot @ delta if ns.side[name] == "left" else delta @ prot.T
        assert delta.norm() > 0, f"{name} did not move in warmup"
        assert leak.norm() < 1e-4 * delta.norm(), f"{name} moved in a protected direction in warmup"


def test_eta_zero_changes_nothing():
    projected = make_trainer(null_eta=0.0)
    unprojected = make_trainer(null_eta=0.0)
    for tr in (projected, unprojected):
        tr.train_task(0, make_loader(0))
    unprojected.param_null_space.proj.clear()               # same run, projection switched off

    d_proj = one_step_on_task_1(projected)
    d_none = one_step_on_task_1(unprojected)
    for name in d_proj:
        assert d_none[name].norm() > 0
        torch.testing.assert_close(d_proj[name], d_none[name], rtol=0, atol=1e-7)


def test_every_vim_parameter_is_projected_and_none_is_skipped(caplog):
    tr = make_trainer()
    tr.train_task(0, make_loader(0))
    with caplog.at_level(logging.WARNING, logger="hippocortex.training.trainer"):
        metrics = tr.train_task(1, make_loader(1))

    assert metrics["proj_params_projected"] == N_PROJECTED
    assert metrics["proj_params_skipped"] == 0
    assert not [r for r in caplog.records if "unprojected" in r.getMessage()]


# ── the feature projector is still there ─────────────────────────────────────

def test_feature_mode_keeps_the_gradient_projection():
    tr = make_trainer(null_space="feature")
    assert tr.param_null_space is None
    tr.train_task(0, make_loader(0))
    metrics = tr.train_task(1, make_loader(1))
    assert metrics["proj_params_projected"] == DEPTH          # out_proj.weight only
    assert metrics["proj_params_skipped"] == N_PROJECTED - DEPTH


# ── settings ─────────────────────────────────────────────────────────────────

def test_null_space_settings_are_checked_when_the_trainer_is_built():
    with pytest.raises(ValueError, match="training.null_space"):
        make_trainer(null_space="params")
    with pytest.raises(ValueError, match="null_eta"):
        make_trainer(null_eta=1.5)
    tiny = MambaBackbone(model=TinyDefocus(embed_dim=D), image_size=64)
    with pytest.raises(ValueError, match="null_space: feature"):
        make_trainer(backbone=tiny)
