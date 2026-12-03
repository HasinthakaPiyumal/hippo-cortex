"""
Trainer — orchestrates the 3-phase continual learning loop.

OWNER: Hasinthaka Piyumal

Three phases per task:
  1. Warmup:        Supervised CE on current task only.
                    No replay, no projection. ← IMPLEMENTED
  2. Joint:         CE on current task + replay through the shared head: on SWR-generated
                    hidden states of earlier tasks, the head is distilled from its frozen
                    copy taken at the start of the task. The backbone is protected by
                    null-space projection (training.null_space, see below). ← IMPLEMENTED
  3. Consolidation: Collect the task's hidden states, fine-tune the SWR generator on them
                    plus replay of earlier tasks, then update StatsBuffer and
                    NullSpaceProjector (consolidate()); with null_space: param, also add the
                    task to the per-parameter null space. No backbone update. ← IMPLEMENTED
                    training.consolidate: false skips it (tests that stub it).

Heads: with a shared head (backbone head_mode="shared", the Inf-SSM protocol) the CE runs
over every class seen so far, with the loader's local labels shifted by
backbone.label_offset(task_id); with per-task heads the offset is 0. training.train_first_task
= false skips Phases 1-2 for task 0, whose weights come from the task-0 checkpoint.

evaluate() fills one row of the acc_matrix after each task completes. By default it is
class-incremental, as in Mamba-CL: the heads of all tasks seen so far are joined into one
and the prediction is the argmax over every seen class. mode="task_il" scores a task with
its own head only (the task identity is given), which is easier and not comparable.

Phase 2 notes
-------------
* Null-space projection, training.null_space:
  - "param" (default, Mamba-CL as in baselines/inf-ssm/mamba_cl.py): every trainable
    backbone parameter (x_proj_*, A_log, A_b_log, out_proj.weight) gets its own null space
    from the covariance of its own input over all tasks so far (ParamNullSpace, extended
    in consolidate() after every task). The optimizer UPDATE is projected: the parameters
    are copied before the step, and after it each change is replaced by its projection.
    Projecting the gradient instead would not be enough: Adam rescales every element and
    can move it out of the null space again. training.null_eta weighs the projection.
  - "feature": the older NullSpaceProjector, one basis U of shape (d_model, k) built from
    the backbone's pre-logits features. It can only project a gradient that has a
    d_model-sized axis: out_proj.weight (d_model, d_inner), on that output axis. x_proj_*,
    A_log and A_b_log have no such axis and are SKIPPED (one-time warning; counts are
    returned in the metrics). The gradient is projected, before AdamW.
  With null_space: param, Phase 1 (warmup) updates are projected as well, as Mamba-CL
  projects every epoch of a task (feature mode leaves Phase 1 unprojected). Heads are never projected: per-task heads only
  produce their own task's logits, and a shared head's old columns are protected by the
  replay term below instead.
* Replay term (_replay_loss). With a shared head the current task's CE lowers the old
  classes' logits. Past hidden states come from the SWR generator, i.e. they live in the
  output space of the backbone: they cannot train the backbone, but they can train the
  head. On them the shared head is distilled from old_head, its frozen copy from the start
  of the task: replay_weight * T² * KL(softmax(old_head(h)/T) ‖ softmax(head(h)/T)) over
  the old classes (training.replay_kd_classes: old) or also the current task's classes
  (seen). Per-task heads are frozen once their task ends, so they get no replay term. The
  generator's ELBO on the same states is logged (replay_elbo), not trained.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader

from hippocortex.models.backbone import MambaBackbone
from hippocortex.models.swr_generator import SWRGenerator
from hippocortex.cl.stats_buffer import StatsBuffer
from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.cl.param_null_space import ParamNullSpace
from hippocortex.cl.consolidation import collect_hidden_states, consolidate as run_consolidation
from hippocortex.utils.logging import get_logger

_log = get_logger(__name__)

EVAL_MODES = ("class_il", "task_il")
REPLAY_KD_CLASSES = ("old", "seen")
NULL_SPACE_MODES = ("param", "feature")


def _make_grad_scaler(enabled: bool) -> torch.amp.GradScaler:
    """
    torch.amp.GradScaler("cuda") (torch >= 2.3). torch.cuda.amp.GradScaler is deprecated
    there; it is only used on older torch, e.g. 2.2.2, the last release for Intel macOS,
    where the CPU tests run with the scaler disabled.
    """
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    """
    Continual learning trainer for HippoCortex Stage 1.

    Usage
    -----
    trainer = Trainer(backbone, swr_gen, projector, buffer, cfg)
    for task_id in range(cfg.dataset.n_tasks):
        metrics = trainer.train_task(task_id, train_loaders[task_id])
        acc = trainer.evaluate(task_id, val_loaders[task_id])
    """

    def __init__(
        self,
        backbone: MambaBackbone,
        swr_gen: SWRGenerator,
        projector: NullSpaceProjector,
        buffer: StatsBuffer,
        cfg: DictConfig,
    ) -> None:
        self.backbone = backbone
        self.swr_gen = swr_gen
        self.projector = projector
        self.buffer = buffer
        self.cfg = cfg

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone.to(self.device)
        self.swr_gen.to(self.device)

        # fp16 autocast + GradScaler (as Mamba-CL --use_amp); the T4 has no usable bf16.
        self.use_amp = self.device.type == "cuda" and bool(cfg.training.get("use_amp", True))
        self.scaler = _make_grad_scaler(enabled=self.use_amp)

        # Checked here so a typo fails before training, not after the first task.
        self.eval_mode = (cfg.get("eval") or {}).get("mode", "class_il")
        if self.eval_mode not in EVAL_MODES:
            raise ValueError(f"eval.mode must be one of {EVAL_MODES}, got {self.eval_mode!r}")

        # Null-space protection of the backbone in Phase 2 (see the module docstring).
        self.null_space = str(cfg.training.get("null_space", "param"))
        if self.null_space not in NULL_SPACE_MODES:
            raise ValueError(
                f"training.null_space must be one of {NULL_SPACE_MODES}, got {self.null_space!r}"
            )
        self.param_null_space: ParamNullSpace | None = None
        if self.null_space == "param":
            eta = float(cfg.training.get("null_eta", 0.95))
            self.param_null_space = ParamNullSpace(self.backbone.model, eta=eta)

        # Phase 2 replay through the shared head (see _replay_loss).
        t = cfg.training
        self.replay_weight = float(t.get("replay_weight", 1.0))
        self.replay_temperature = float(t.get("replay_temperature", 2.0))
        self.replay_kd_classes = str(t.get("replay_kd_classes", "old"))
        if self.replay_kd_classes not in REPLAY_KD_CLASSES:
            raise ValueError(
                f"training.replay_kd_classes must be one of {REPLAY_KD_CLASSES}, "
                f"got {self.replay_kd_classes!r}"
            )
        if self.replay_weight < 0 or self.replay_temperature <= 0:
            raise ValueError(
                "training.replay_weight must be >= 0 and training.replay_temperature > 0, "
                f"got {self.replay_weight} and {self.replay_temperature}"
            )
        # Teacher for replay: frozen copy of the shared head from the start of the current
        # task (set in _start_task; None for task 0 and for per-task heads).
        self.old_head: nn.Linear | None = None

        # Rebuilt for every task (see _build_optimizer). swr_gen is trained inside
        # consolidate() during the sleep phase, with swr_optimizer below.
        self.optimizer: torch.optim.Optimizer | None = None
        # The generator keeps one optimizer across tasks: it is the same model all along.
        self.swr_optimizer = torch.optim.Adam(
            self.swr_gen.parameters(),
            lr=float(cfg.training.get("cvae_lr", 3e-4)),
            weight_decay=float(cfg.training.get("cvae_weight_decay", 0.0)),
        )
        self._criterion = nn.CrossEntropyLoss()
        self._warned_skipped_projection = False

        _log.info(
            "Trainer initialised | device=%s | amp=%s | eval=%s | null_space=%s | lr=%s | "
            "epochs_warmup=%d | epochs_joint=%d",
            self.device,
            self.use_amp,
            self.eval_mode,
            self.null_space,
            cfg.training.lr,
            cfg.training.epochs_warmup,
            cfg.training.epochs_joint,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train_task(
        self, task_id: int, loader: DataLoader, collect_loader: DataLoader | None = None
    ) -> dict[str, float]:
        """
        Run all three phases for one task.

        Args:
            task_id:        Integer task index (0-based).
            loader:         Training DataLoader for this task.
                            Labels must be remapped to [0, n_classes_per_task) by the loader.
            collect_loader: The task's train images with the eval transform, from which
                            consolidation builds the per-parameter null space (Mamba-CL reads
                            them without augmentation). None = ``loader``.

        Returns:
            Dict with keys: "task_id", "loss_warmup", "loss_joint",
            "loss_consolidation", "replay_loss" (the weighted replay term added to the
            Phase-2 loss), "replay_elbo" (the generator's ELBO on the replayed states,
            logged only), plus "proj_params_projected" and "proj_params_skipped"
            (parameters whose update / gradient was or was not projected).
        """
        self._start_task(task_id)

        if task_id == 0 and not self.cfg.training.get("train_first_task", True):
            # The backbone (and shared head) come from a checkpoint already trained on task
            # 0, as in the Inf-SSM protocol: only the sleep phase runs for task 0.
            _log.info("Task 0 | training skipped (training.train_first_task=false)")
            warmup_loss = 0.0
            joint = {
                "loss_joint": 0.0,
                "replay_loss": 0.0,
                "replay_elbo": 0.0,
                "proj_params_projected": 0,
                "proj_params_skipped": 0,
            }
        else:
            # ── Phase 1: Warmup ────────────────────────────────────────
            # Supervised cross-entropy on the current task. No replay, no projection.
            warmup_loss = self._run_warmup(task_id, loader)
            _log.info("Task %d | warmup done | avg_loss=%.4f", task_id, warmup_loss)

            # ── Phase 2: Joint ─────────────────────────────────────────
            # CE on the current task + replay term, gradients projected, clipped, stepped.
            # Task 0 (or any task with an empty buffer) has no replay and, until the first
            # consolidation, no projection basis either.
            joint = self._run_joint(task_id, loader)
            _log.info(
                "Task %d | joint done | avg_loss=%.4f | replay=%.4f | replay_elbo=%.4f | "
                "projected=%d skipped=%d",
                task_id,
                joint["loss_joint"],
                joint["replay_loss"],
                joint["replay_elbo"],
                joint["proj_params_projected"],
                joint["proj_params_skipped"],
            )

        # ── Phase 3: Consolidation ─────────────────────────────────────
        # Sleep: fine-tune the generator on this task + replay, store (µ, σ²), extend U.
        consolidation_loss = 0.0
        if self.cfg.training.get("consolidate", True):
            consolidation_loss = self.consolidate(task_id, loader, collect_loader)
            _log.info(
                "Task %d | consolidation done | elbo=%.4f | buffer tasks=%s | projector rank=%d",
                task_id,
                consolidation_loss,
                self.buffer.task_ids(),
                self.projector.current_rank,
            )

        return {
            "task_id": float(task_id),
            "loss_warmup": warmup_loss,
            "loss_joint": joint["loss_joint"],
            "loss_consolidation": consolidation_loss,
            "replay_loss": joint["replay_loss"],
            "replay_elbo": joint["replay_elbo"],
            "proj_params_projected": joint["proj_params_projected"],
            "proj_params_skipped": joint["proj_params_skipped"],
        }

    def evaluate(self, task_id: int, loader: DataLoader, mode: str | None = None) -> float:
        """
        Top-1 accuracy on one task's eval loader.

        Args:
            task_id: Task the loader belongs to.
            loader:  Eval DataLoader for this task.
                     Labels must be remapped to [0, n_classes_per_task).
            mode:    "class_il" (default, from cfg.eval.mode): the heads of all tasks
                     seen so far are joined and the argmax runs over every seen class,
                     with labels shifted to global indices, as Mamba-CL evaluates.
                     "task_il": only head ``task_id`` is used (task identity given).

        Returns:
            Top-1 accuracy in [0, 1].
        """
        mode = self.eval_mode if mode is None else mode
        if mode not in EVAL_MODES:
            raise ValueError(f"mode must be one of {EVAL_MODES}, got {mode!r}")
        offset = self.backbone.class_offset(task_id) if mode == "class_il" else 0

        was_training = self.backbone.training
        self.backbone.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                with self._autocast():
                    if mode == "class_il":
                        logits = self.backbone.joined_logits(self.backbone.extract_hidden(images))
                    else:
                        logits = self.backbone.task_logits(
                            self.backbone.extract_hidden(images), task_id
                        )
                preds = logits.argmax(dim=-1)
                correct += (preds == labels + offset).sum().item()
                total += labels.size(0)

        self.backbone.train(was_training)
        acc = correct / max(total, 1)
        _log.info("Task %d | %s top-1 acc=%.4f (%d/%d)", task_id, mode, acc, correct, total)
        return acc

    def consolidate(
        self, task_id: int, loader: DataLoader, collect_loader: DataLoader | None = None
    ) -> float:
        """
        Phase 3 for ``task_id``: collect the task's hidden states from ``loader`` and run
        hippocortex.cl.consolidation.consolidate (CVAE fine-tune with replay of earlier
        tasks, then StatsBuffer and NullSpaceProjector updates). With null_space: param, the
        task's parameter inputs over ``collect_loader`` (default ``loader``) are then added to
        the per-parameter null space, for every task including task 0.

        Returns:
            Mean ELBO of the CVAE fine-tune, for logging.
        """
        t = self.cfg.training
        hidden = collect_hidden_states(self.backbone, loader, self.device, autocast=self._autocast)
        elbo = run_consolidation(
            self.swr_gen,
            self.projector,
            self.buffer,
            task_id,
            self.swr_optimizer,
            hidden,
            n_samples=int(t.get("replay_samples", 512)),
            epochs=int(t.get("epochs_consolidation", 3)),
            batch_size=int(t.get("cvae_batch_size", 256)),
            beta=float(t.get("kl_weight", 1.0)),
        )
        if self.param_null_space is not None:
            ns = self.param_null_space
            ns.collect(self.backbone, loader if collect_loader is None else collect_loader)
            ns.update()
            dims = sorted(ns.null_dims.values())
            _log.info(
                "Task %d | per-parameter null space: %d parameters, null dims min %d / median %d "
                "/ max %d",
                task_id,
                len(dims),
                dims[0],
                dims[len(dims) // 2],
                dims[-1],
            )
        return elbo

    # ------------------------------------------------------------------
    # Task setup
    # ------------------------------------------------------------------

    def _autocast(self) -> torch.autocast:
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp)

    def _start_task(self, task_id: int) -> None:
        """Add the task's head, keep the replay teacher, then build an optimizer with the head."""
        self.backbone.set_task_head(self.cfg.dataset.n_classes_per_task, task_id=task_id)
        self.backbone.to(self.device)
        self.old_head = self._snapshot_head(task_id)
        self.optimizer = self._build_optimizer(task_id)
        self.backbone.train()

    def _snapshot_head(self, task_id: int) -> nn.Linear | None:
        """
        Teacher for replay: a frozen copy of the shared head as it is when task ``task_id``
        starts, i.e. after task_id - 1 (with train_first_task=false, task 1 gets the task-0
        checkpoint's head). None for task 0 and for per-task heads, which need no replay.
        """
        if task_id == 0 or self.backbone.head_mode != "shared":
            return None
        head = copy.deepcopy(self.backbone.shared_head)
        head.requires_grad_(False)
        return head.eval()

    def _build_optimizer(self, task_id: int) -> torch.optim.Optimizer:
        """
        Fresh AdamW per task, as Mamba-CL does: trainable backbone parameters plus the
        CURRENT task's head only (earlier heads are frozen). Building it after
        set_task_head() is what puts the new head's parameters in the optimizer.
        """
        t = self.cfg.training
        lr = float(t.lr)
        groups = [
            {"params": self.backbone.backbone_parameters(), "lr": lr},
            {
                "params": self.backbone.head_parameters(task_id),
                "lr": lr * float(t.get("head_lr_scale", 1.0)),
                # A shared head keeps the old tasks' columns: weight decay would erase them
                # (the shared-head Mamba-CL baseline runs with head weight decay 0).
                "weight_decay": float(t.get("head_weight_decay", t.get("weight_decay", 0.01))),
            },
        ]
        return torch.optim.AdamW(
            groups,
            lr=lr,
            betas=tuple(t.get("betas", (0.9, 0.999))),
            weight_decay=float(t.get("weight_decay", 0.01)),
        )

    # ------------------------------------------------------------------
    # Phase 1
    # ------------------------------------------------------------------

    def _run_warmup(self, task_id: int, loader: DataLoader) -> float:
        epochs = int(self.cfg.training.epochs_warmup)
        loss_sum = 0.0
        offset = self.backbone.label_offset(task_id)  # shared head: global labels

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_steps = 0

            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast():
                    logits, _hidden = self.backbone(images, task_id=task_id)
                    loss = self._criterion(logits.float(), labels + offset)
                self.scaler.scale(loss).backward()
                # param: protect the backbone in Phase 1 too (Mamba-CL projects every epoch);
                # without it the warmup epochs move the backbone with no protection at all
                before = self._snapshot_projected() if self.param_null_space is not None else None
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if before is not None:
                    self._project_updates(before)

                epoch_loss += loss.item()
                epoch_steps += 1

            loss_sum += epoch_loss / max(epoch_steps, 1)
            _log.debug(
                "Task %d | warmup epoch %d/%d | loss=%.4f",
                task_id,
                epoch + 1,
                epochs,
                epoch_loss / max(epoch_steps, 1),
            )

        return loss_sum / max(epochs, 1)

    # ------------------------------------------------------------------
    # Phase 2
    # ------------------------------------------------------------------

    def _run_joint(self, task_id: int, loader: DataLoader) -> dict[str, float]:
        epochs = int(self.cfg.training.epochs_joint)
        loss_sum = 0.0
        replay_sum = 0.0
        elbo_sum = 0.0
        projected = 0
        skipped = 0

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_replay = 0.0
            epoch_elbo = 0.0
            epoch_steps = 0

            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                total, replay, elbo, projected, skipped = self._joint_step(task_id, images, labels)
                epoch_loss += total
                epoch_replay += replay
                epoch_elbo += elbo
                epoch_steps += 1

            loss_sum += epoch_loss / max(epoch_steps, 1)
            replay_sum += epoch_replay / max(epoch_steps, 1)
            elbo_sum += epoch_elbo / max(epoch_steps, 1)
            _log.debug(
                "Task %d | joint epoch %d/%d | loss=%.4f | replay=%.4f | replay_elbo=%.4f",
                task_id,
                epoch + 1,
                epochs,
                epoch_loss / max(epoch_steps, 1),
                epoch_replay / max(epoch_steps, 1),
                epoch_elbo / max(epoch_steps, 1),
            )

        return {
            "loss_joint": loss_sum / max(epochs, 1),
            "replay_loss": replay_sum / max(epochs, 1),
            "replay_elbo": elbo_sum / max(epochs, 1),
            "proj_params_projected": float(projected),
            "proj_params_skipped": float(skipped),
        }

    def _joint_step(
        self, task_id: int, images: Tensor, labels: Tensor
    ) -> tuple[float, float, float, int, int]:
        """
        One Phase-2 batch: CE + replay -> backward -> unscale -> project -> clip -> step.

        Returns:
            (total_loss, replay_loss, replay_elbo, n_params_projected, n_params_skipped)
        """
        self.optimizer.zero_grad(set_to_none=True)

        with self._autocast():
            logits, _hidden = self.backbone(images, task_id=task_id)
            ce_loss = self._criterion(logits.float(), labels + self.backbone.label_offset(task_id))

        replay_loss, replay_elbo = self._replay_loss(task_id, n_samples=images.shape[0])
        total_loss = ce_loss + replay_loss

        self.scaler.scale(total_loss).backward()
        # Gradients must be in true scale before they are projected and clipped.
        self.scaler.unscale_(self.optimizer)

        if self.param_null_space is None:
            n_projected, n_skipped = self._project_gradients()  # feature: the gradient

        grad_clip = self.cfg.training.get("grad_clip")
        if grad_clip is not None:
            params = [p for p in self.backbone.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip))

        # param: the update is projected, so keep the parameters from before the step.
        before = self._snapshot_projected() if self.param_null_space is not None else None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if before is not None:
            n_projected, n_skipped = self._project_updates(before)

        return total_loss.item(), replay_loss.item(), replay_elbo, n_projected, n_skipped

    def _replay_loss(self, task_id: int, n_samples: int) -> tuple[Tensor, float]:
        """
        Replay through the shared head for one Phase-2 batch.

        For every earlier task in the buffer, ``n_samples`` hidden states are generated
        under no_grad, so nothing flows into the generator (it is trained in consolidate()).
        The states do not depend on the backbone either, so the gradient reaches the shared
        head only. On them the head is distilled from old_head, its frozen copy from the
        start of this task:

            loss = replay_weight · T² · KL( softmax(old_head(h)[:, :K] / T) ‖ softmax(head(h)[:, :K] / T) )

        with T = training.replay_temperature and K from training.replay_kd_classes:
          "old":  the classes seen before this task, class_offset(task_id).
          "seen": also the current task's classes. A softmax over the old classes alone
                  does not change when all old logits move together, which is how the
                  current task's CE lowers them; with the new classes' columns included,
                  the teacher also keeps the new classes as unlikely on old states as
                  they were when the task started.
        T² keeps the gradient on the scale of the CE (the softened KL shrinks it by ~T²).

        The loss is zero with no earlier task in the buffer, with per-task heads (frozen
        once their task ends: nothing to protect) and with replay_weight 0.

        Returns:
            (loss, elbo): loss is added to the CE. elbo is the generator's mean ELBO on the
            same states (beta = training.kl_weight), computed without gradient: a monitored
            value of the generator's health, not a training signal.
        """
        zero = torch.zeros((), device=self.device)
        past = [t for t in self.buffer.task_ids() if t < task_id]
        if not past:
            return zero, 0.0

        beta = float(self.cfg.training.get("kl_weight", 1.0))
        states, elbos = [], []
        with torch.no_grad():
            for t in past:
                h = self.swr_gen.sample(t, n_samples, self.buffer.get_stats(t), self.device)
                recon, mu_q, logvar_q = self.swr_gen(h, t)
                elbos.append(SWRGenerator.elbo_loss(recon, h, mu_q, logvar_q, beta=beta))
                states.append(h)
        elbo = torch.stack(elbos).mean().item()

        if self.old_head is None or self.replay_weight == 0.0:
            return zero, elbo

        k = self.backbone.class_offset(task_id)
        if self.replay_kd_classes == "seen":
            k += int(self.cfg.dataset.n_classes_per_task)
        h = torch.cat(states)
        T = self.replay_temperature
        with torch.no_grad():
            teacher = F.log_softmax(self.old_head(h)[:, :k] / T, dim=-1)
        student = F.log_softmax(self.backbone.shared_head(h)[:, :k] / T, dim=-1)
        kd = F.kl_div(student, teacher, reduction="batchmean", log_target=True) * (T * T)
        return self.replay_weight * kd, elbo

    def _snapshot_projected(self) -> list[tuple[str, nn.Parameter, Tensor]]:
        """null_space: param. (name, parameter, copy) of every parameter with a projection."""
        proj = self.param_null_space.proj
        return [
            (n, p, p.detach().clone())
            for n, p in self.backbone.model.named_parameters()
            if p.requires_grad and n in proj
        ]

    @torch.no_grad()
    def _project_updates(self, before: list[tuple[str, nn.Parameter, Tensor]]) -> tuple[int, int]:
        """
        null_space: param. Replace the change each parameter just received from the optimizer
        (AdamW's decoupled weight decay included) by its projection, as
        baselines/inf-ssm/mamba_cl.py does. Before the first consolidation there is no null
        space yet and nothing is touched.

        Returns:
            (n_projected, n_skipped): skipped = trainable backbone parameters with no null
            space of their own (none on Vim-small or De-focus base).
        """
        ns = self.param_null_space
        for name, p, p0 in before:
            p.copy_(p0 + ns.project(name, p - p0))
        if not ns.proj:
            return 0, 0

        skipped = [
            n for n, p in self.backbone.model.named_parameters() if p.requires_grad and n not in ns.proj
        ]
        if skipped and not self._warned_skipped_projection:
            self._warned_skipped_projection = True
            _log.warning(
                "Per-parameter null space: %d trainable parameters have no IntermReader "
                "(they train unprojected), e.g. %s. This warning is shown once.",
                len(skipped),
                skipped[:3],
            )
        return len(before), len(skipped)

    def _project_gradients(self) -> tuple[int, int]:
        """
        null_space: feature. Project the backbone's p.grad through the feature
        NullSpaceProjector where its shape allows.

        Only backbone parameters (self.backbone.model) are considered; task heads are not
        projected (see the module docstring). NullSpaceProjector.project() acts on the LAST
        axis of its input and raises if that axis is not d_model, so per parameter:
          * grad.shape[-1] == d_model              -> project(grad)          (none in Vim-small)
          * 2-D grad with grad.shape[0] == d_model -> project(grad.T).T      (out_proj.weight)
          * otherwise                              -> skipped, left unprojected.
        With no basis yet (before the first consolidation) nothing is touched.

        Returns:
            (n_projected, n_skipped)
        """
        d_model = self.projector.feature_dim
        if d_model is None:
            return 0, 0

        projected = 0
        skipped: list[str] = []
        for name, p in self.backbone.model.named_parameters():
            g = p.grad
            if g is None or not p.requires_grad:
                continue
            if g.shape[-1] == d_model:
                p.grad = self.projector.project(g)
            elif g.ndim == 2 and g.shape[0] == d_model:
                p.grad = self.projector.project(g.T).T.contiguous()
            else:
                skipped.append(name)
                continue
            projected += 1

        if skipped and not self._warned_skipped_projection:
            self._warned_skipped_projection = True
            _log.warning(
                "Null-space projection skipped for %d parameters with no axis of size %d "
                "(they train unprojected), e.g. %s. This warning is shown once.",
                len(skipped),
                d_model,
                skipped[:3],
            )
        return projected, len(skipped)
