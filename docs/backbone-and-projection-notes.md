# Stage 1 backbone and projection notes

This note covers the image classification and continual learning path in Stage 1.

## Backbone variants and trainable parameters

`MambaBackbone` wraps a feature encoder and either a shared classifier or one classifier per
task. Vim-small is the default Mamba-CL / Inf-SSM compatible encoder and returns 384-dimensional
features. `defocus_base` wraps the De-focus Mamba-Base encoder and returns 768-dimensional
features. `TinyDefocus` is a small CPU stand-in used for tests and smoke runs; it is not a
selective-scan implementation and has no `IntermReader` hooks.

The wrapper freezes all encoder parameters except names matching `x_proj`, `out_proj.weight`,
`A_log`, and `A_b_log`. This corresponds to the Mamba-CL training string, with the backward Vim
direction's `A_b_log` included explicitly. The active task head is trained separately. On Vim,
checkpoint loading happens before `reload_params()`, which splits `x_proj` into the step, B, and C
projections used by the forward pass. Constructing the real De-focus base requires
`mamba-ssm==1.2.2` and `causal-conv1d` with the CUDA path available; CPU diagnostics should inject
`TinyDefocus` instead.

## Two projection levels

### Feature projection

`NullSpaceProjector.update(H)` computes an SVD of hidden states `H` with shape `(N, d)`, chooses
the smallest leading set explaining about 99% of squared singular-value energy, then combines
those directions with its previous basis and orthonormalizes with QR. The basis `U` has shape
`(d, k)` and is clipped to the configured rank budget. `project(G)` removes the protected feature
component: `G - (G U) U^T`. This projector acts on the final feature axis of its input.

### Per-parameter projection

`ParamNullSpace.collect` attaches forward hooks to each `IntermReader` input and accumulates an
uncentred covariance for that reader across tasks. `update()` takes an SVD of each covariance,
finds null directions using `adaptive_threshold`, and makes the projector
`P = eta * (N / ||N||_F) + (1 - eta) * I`, where `N = V_null^T V_null`. Training applies `P` to
the optimizer's parameter change after the step. Projecting the gradient before Adam is not
equivalent because Adam rescales coordinates.

`READER_SIDE` determines the multiplication axis. Step, B, C, and output readers project on the
right (`update @ P`) because their reader inputs span the parameter's input axis. The A reader
projects on the left (`P @ update`) because its input is arranged along the output/channel axis.
If a projection shape fails, inspect the reader's `module_name`, the parameter shape, and this
side mapping together.

`adaptive_threshold` uses a second-difference knee in the descending singular spectrum; at 128 or
more values it smooths the spectrum first. The chosen index and following directions are treated
as the null space. As `||N||_F = sqrt(k)` for a rank-`k` orthogonal projector, the `k` null-space
directions are scaled by `1 - eta + eta / sqrt(k)` and the protected directions by `1 - eta`. Thus
larger `eta` suppresses movement in the protected directions more strongly, while the normalized
null component is also scaled; it is not an unscaled identity on the null directions.

## Shared-head logit replay

The shared classifier sees only classes registered through the current task during the awake
cross-entropy step. At task start, the trainer snapshots `old_head`. Replay samples hidden states
from earlier tasks' generator statistics under `no_grad`, then distills the current shared head
against that frozen snapshot. The KL is multiplied by `T^2` and the configured replay weight.
`replay_kd_classes="old"` uses only classes seen before the task; `"seen"` also includes the
current task's columns, preserving the teacher's low probability for new classes on old states.
Replay is absent on task zero, with per-task heads, or when replay weight is zero. Warmup (Phase 1)
already runs the cross-entropy over every seen class, so it lowers the old classes' logits, but it
has no replay term. The teacher is snapshotted before warmup and only the joint phase distils back
toward it, so a longer warmup lets the old columns drift for longer before replay acts. With
`null_space: param` the warmup's backbone updates are projected as well.

## Persistent continual-learning memory

| Method | Persistent state | Main use |
|---|---|---|
| Mamba-CL `ParamNullSpace` | Per-parameter input covariances, then their projectors | Protects directions of each trainable parameter's observed inputs |
| Inf-SSM | A frozen previous model | Reference outputs / model preservation for the next task |
| PPCA replay (`LowRankStats`) | Per-class mean, top eigenvectors and eigenvalues, residual diagonal | Generates feature samples for shared-head retraining without retaining images or raw features |

These memories preserve different objects: parameter-input statistics, a full previous network,
and compact per-class feature distributions, respectively.

## Common failure modes and checks

- **Unexpected backbone gradients:** print trainable parameter names and compare them with the
  `x_proj*`, `out_proj.weight`, `A_log`, `A_b_log`, and active head patterns.
- **Missing or silent projection readers:** check that `reload_params()` ran after checkpoint
  loading and that each reader hook fired during `collect()`.
- **Projection dimension mismatch:** compare the reader covariance dimension with the parameter
  input axis (right projection) or channel/output axis (left projection).
- **Unstable knee or empty spectrum:** inspect the singular values, covariance scale, and the
  resulting null dimension before changing `eta`; the knee is spectrum-dependent.
- **Unexpected update shrinkage:** measure update norms before and after projection and account
  for the `sqrt(k)` normalization in the null term.
- **Replay loss is zero:** check that an earlier task exists in the buffer, the head is shared,
  replay weight is nonzero, and the old head snapshot was made at task start.
- **Poor old-class logits after replay:** verify the `old` versus `seen` class slice and
  temperature, then check replay sample counts and warmup/joint phase configuration.
- **Sleep covariance reconstruction error:** check feature count versus requested PPCA rank,
  covariance normalization, and that features are finite and have the configured dimension.

For local measurements without datasets or downloads, run
`python scripts/profile_projection_and_sleep.py --quick` (under a minute on a two-core laptop CPU).
TinyDefocus has no `IntermReader`s, so quick mode runs `ParamNullSpace.collect()` and `update()` on
a randomly initialised two-block, 32-d Vim-small, and extrapolates `update()` to Vim-small's 216
matrices from one timed 768-d SVD. Without `--quick` both use a full Vim-small at 224 px.
