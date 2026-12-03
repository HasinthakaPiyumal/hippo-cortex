"""
Tests for Phase-2 replay through the shared head (Trainer._replay_loss).

OWNER: Praveen Dedigama

CPU only: a TinyDefocus stand-in with a shared head (as in tests/models/test_backbone_vim.py),
the real SWRGenerator / StatsBuffer / NullSpaceProjector, and the real Phase 3, so task 1
replays states generated from what consolidation stored for task 0.
"""
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.cl.stats_buffer import StatsBuffer
from hippocortex.models.backbone import MambaBackbone
from hippocortex.models.fake_defocus import TinyDefocus
from hippocortex.models.swr_generator import SWRGenerator
from hippocortex.training.trainer import Trainer

D = 32
PER_TASK = 5
N_TOTAL = 20
BATCH = 8


def make_trainer(**training) -> Trainer:
    torch.manual_seed(0)
    bb = MambaBackbone(model=TinyDefocus(embed_dim=D, depth=2), image_size=64,
                       head_mode="shared", n_classes_total=N_TOTAL)
    # Head lr 1e-2, as the experiment config (2e-4 × 50). Adam moves every weight by about
    # its lr per step whatever the gradient, so with a far larger head lr (e.g. 0.1) no loss
    # can hold the head that precisely and the drift tests below become seed-dependent.
    t = dict(lr=1e-2, head_lr_scale=1.0, weight_decay=0.0, head_weight_decay=0.0,
             betas=[0.9, 0.999], epochs_warmup=0, epochs_joint=1, epochs_consolidation=2,
             grad_clip=1.0, kl_weight=1e-3, use_amp=False, consolidate=True,
             cvae_lr=1e-3, cvae_batch_size=8, replay_samples=16,
             null_space="feature")  # TinyDefocus has no IntermReaders for the param null space
    t.update(training)
    cfg = OmegaConf.create({"dataset": {"n_classes_per_task": PER_TASK}, "training": t})
    swr = SWRGenerator(hidden_dim=D, latent_dim=8, n_tasks=4)
    return Trainer(bb, swr, NullSpaceProjector(rank_budget=8), StatsBuffer(), cfg)


def make_loader(task: int, n: int = 32) -> DataLoader:
    g = torch.Generator().manual_seed(1000 + task)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, PER_TASK, (n,), generator=g)  # local labels, as the real loader
    return DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=False)


def at_task_1(**training) -> Trainer:
    """Task 0 trained and consolidated; task 1 started (teacher taken, nothing trained yet)."""
    tr = make_trainer(**training)
    tr.train_task(0, make_loader(0))
    tr._start_task(1)
    return tr


def nudge(head: torch.nn.Linear) -> None:
    """Move the head away from its teacher, so the replay loss is not zero."""
    with torch.no_grad():
        head.weight.add_(0.5 * torch.randn(head.weight.shape, generator=torch.Generator().manual_seed(3)))


def probe_states(tr: Trainer, n: int = 128) -> torch.Tensor:
    """Fixed generated states of task 0, the same in every run."""
    torch.manual_seed(7)
    with torch.no_grad():
        return tr.swr_gen.sample(0, n, tr.buffer.get_stats(0), tr.device)


def drift_after_task_1(**training) -> dict[str, float]:
    """
    Train task 0, then task 1 with the given replay settings; measure on fixed generated
    task-0 states how the head's outputs for task 0's classes moved during task 1.
    """
    tr = make_trainer(**training)
    tr.train_task(0, make_loader(0))
    h = probe_states(tr)
    with torch.no_grad():
        before = tr.backbone.shared_head(h)[:, : 2 * PER_TASK].clone()
    torch.manual_seed(50)
    metrics = tr.train_task(1, make_loader(1))
    with torch.no_grad():
        after = tr.backbone.shared_head(h)[:, : 2 * PER_TASK]

    old_b, old_a = before[:, :PER_TASK], after[:, :PER_TASK]
    centre = lambda z: z - z.mean(dim=1, keepdim=True)  # noqa: E731
    mass = lambda z: F.softmax(z, dim=-1)[:, :PER_TASK].sum(dim=1).mean().item()  # noqa: E731
    return {
        # old logits relative to each other (what a KL over the old classes protects)
        "relative": (centre(old_a) - centre(old_b)).norm(dim=1).mean().item(),
        # raw old logits
        "raw": (old_a - old_b).norm(dim=1).mean().item(),
        # how much of the probability over the seen classes moves from old to new classes
        "old_mass_drop": mass(before) - mass(after),
        "replay_loss": metrics["replay_loss"],
        "replay_elbo": metrics["replay_elbo"],
    }


# ── the teacher ──────────────────────────────────────────────────────────────

def test_teacher_is_a_frozen_copy_of_the_head_from_the_start_of_the_task():
    tr = make_trainer(epochs_warmup=1)
    tr.train_task(0, make_loader(0))
    assert tr.old_head is None                       # task 0: nothing to protect

    head_at_start = {k: v.clone() for k, v in tr.backbone.shared_head.state_dict().items()}
    tr.train_task(1, make_loader(1))

    teacher = tr.old_head
    assert teacher is not tr.backbone.shared_head
    assert not any(p.requires_grad for p in teacher.parameters())
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, head_at_start[k]), f"teacher {k} is not the head from the task's start"
    assert not torch.equal(tr.backbone.shared_head.weight, teacher.weight), "the head never trained"


def test_with_train_first_task_false_task_1_learns_from_the_checkpoint_head():
    tr = make_trainer(train_first_task=False)
    checkpoint_head = tr.backbone.shared_head.weight.detach().clone()
    tr.train_task(0, make_loader(0))
    tr._start_task(1)
    assert torch.equal(tr.old_head.weight, checkpoint_head)


# ── the loss ─────────────────────────────────────────────────────────────────

def test_replay_loss_is_zero_while_the_head_equals_its_teacher():
    tr = at_task_1()
    loss, elbo = tr._replay_loss(1, BATCH)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    assert elbo > 0                                    # the generator ELBO is still reported

    nudge(tr.backbone.shared_head)
    loss, _ = tr._replay_loss(1, BATCH)
    assert loss.item() > 1e-3


@pytest.mark.parametrize("kd_classes, n_classes", [("old", PER_TASK), ("seen", 2 * PER_TASK)])
def test_replay_loss_is_the_weighted_softened_kl_from_teacher_to_head(kd_classes, n_classes):
    """KL(teacher ‖ head) over the first n_classes columns, at temperature T, times T² · weight."""
    T, w = 3.0, 0.5
    tr = at_task_1(replay_temperature=T, replay_weight=w, replay_kd_classes=kd_classes)
    nudge(tr.backbone.shared_head)
    sampled = []
    real_sample = tr.swr_gen.sample

    def spy(*args, **kwargs):
        sampled.append(real_sample(*args, **kwargs))
        return sampled[-1]

    tr.swr_gen.sample = spy
    loss, _ = tr._replay_loss(1, BATCH)

    h = torch.cat(sampled)
    with torch.no_grad():
        p = F.softmax(tr.old_head(h)[:, :n_classes] / T, dim=-1)
        q = F.softmax(tr.backbone.shared_head(h)[:, :n_classes] / T, dim=-1)
    expected = w * T * T * (p * (p.log() - q.log())).sum(dim=1).mean()
    assert h.shape == (BATCH, D)                       # one past task, n = batch size
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-4, atol=1e-6)


def test_old_mode_ignores_a_shift_shared_by_all_old_logits_and_seen_mode_does_not():
    """Why replay_kd_classes: seen exists: the current task's CE lowers all old logits together."""
    for kd_classes, shift_is_seen in (("old", False), ("seen", True)):
        tr = at_task_1(replay_kd_classes=kd_classes)
        with torch.no_grad():
            tr.backbone.shared_head.bias[:PER_TASK] -= 5.0   # every old logit drops by 5
        loss, _ = tr._replay_loss(1, BATCH)
        if shift_is_seen:
            assert loss.item() > 1.0, kd_classes
        else:
            assert loss.item() == pytest.approx(0.0, abs=1e-5), kd_classes


def test_replay_gradient_reaches_the_shared_head_only():
    tr = at_task_1()
    nudge(tr.backbone.shared_head)
    tr.optimizer.zero_grad(set_to_none=True)
    tr.swr_optimizer.zero_grad(set_to_none=True)

    loss, _ = tr._replay_loss(1, BATCH)
    loss.backward()

    assert tr.backbone.shared_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in tr.backbone.model.parameters()), "gradient reached the backbone"
    assert all(p.grad is None for p in tr.swr_gen.parameters()), "gradient reached the generator"
    assert all(p.grad is None for p in tr.old_head.parameters()), "gradient reached the teacher"


def test_replay_weight_zero_disables_it():
    tr = at_task_1(replay_weight=0.0)
    nudge(tr.backbone.shared_head)
    loss, elbo = tr._replay_loss(1, BATCH)
    assert loss.item() == 0.0 and not loss.requires_grad
    assert elbo > 0                                    # still logged

    metrics = tr.train_task(1, make_loader(1))
    assert metrics["replay_loss"] == 0.0 and metrics["replay_elbo"] > 0


def test_replay_settings_are_checked_when_the_trainer_is_built():
    with pytest.raises(ValueError, match="replay_kd_classes"):
        make_trainer(replay_kd_classes="all")
    with pytest.raises(ValueError, match="replay_temperature"):
        make_trainer(replay_temperature=0.0)
    with pytest.raises(ValueError, match="replay_weight"):
        make_trainer(replay_weight=-1.0)


# ── what replay protects ─────────────────────────────────────────────────────

def test_old_classes_logits_on_replayed_states_drift_less_with_replay():
    """
    Default (replay_kd_classes: old). Measured relative to each other (mean removed): a KL
    over the old classes cannot see a shift they all share, see the next test.
    """
    without = drift_after_task_1(epochs_joint=3, replay_weight=0.0)
    with_replay = drift_after_task_1(epochs_joint=3, replay_weight=1.0)

    assert with_replay["replay_loss"] > 0 and with_replay["replay_elbo"] > 0
    assert without["replay_loss"] == 0.0
    assert with_replay["relative"] < 0.5 * without["relative"]


def test_seen_mode_also_keeps_old_classes_competitive_with_the_new_ones():
    """
    The current task's CE lowers all old logits together. "old" keeps their relative
    order but not their level, so on old states the probability still moves to the new
    classes as much as without replay. "seen" also keeps the level: the old logits stay
    put and keep their share.
    """
    without = drift_after_task_1(epochs_joint=3, replay_weight=0.0)
    old = drift_after_task_1(epochs_joint=3, replay_kd_classes="old")
    seen = drift_after_task_1(epochs_joint=3, replay_kd_classes="seen")

    assert old["old_mass_drop"] > 0.9 * without["old_mass_drop"]   # the gap "seen" closes
    assert seen["raw"] < 0.25 * without["raw"]
    assert seen["old_mass_drop"] < 0.5 * old["old_mass_drop"]
    assert seen["old_mass_drop"] < 0.5 * without["old_mass_drop"]
