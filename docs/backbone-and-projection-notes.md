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
direction's `A_b_log` included explicitly. The active task head is trained separately. Checkpoint
loading happens before `reload_params()`, which splits `x_proj` into the step, B, and C projections
used by the forward pass and attaches the `IntermReader`s. Per Vim-small block:

| Parameter (forward / backward scan) | Shape | Reader | `P` side |
|---|---|---|---|
| `x_proj_step` / `x_proj_b_step` | (24, 768) | `interm_reader_step` | right |
| `x_proj_B` / `x_proj_b_B` | (16, 768) | `interm_reader_B` | right |
| `x_proj_C` / `x_proj_b_C` | (16, 768) | `interm_reader_C` | right |
| `A_log` / `A_b_log` | (768, 16) | `interm_reader_A` | left |
| `out_proj.weight` | (384, 768) | `interm_reader_out` | right |

That is 405,504 trainable parameters and 9 readers per block, so 9,732,096 of the encoder's 25.4 M
parameters and 216 readers over 24 blocks. A De-focus base block has one scan direction and the
same five kinds. Constructing the real De-focus base requires `mamba-ssm==1.2.2` and
`causal-conv1d==1.4.0` (CUDA; both built against the installed torch, so they are installed after
it, outside `requirements.txt`), because its mixer asserts the fast path. Vim-small does not: on
CPU tensors, or without those packages, `vim_mamba.py` falls back to a pure-PyTorch selective scan
and causal convolution, which is exact but slow. CPU diagnostics use `TinyDefocus` or a few-block
Vim-small.

## Two projection levels

### Feature projection

`NullSpaceProjector.update(H)` computes an SVD of hidden states `H` with shape `(N, d)`, chooses
the smallest leading set explaining about 99% of squared singular-value energy, then combines
those directions with its previous basis and orthonormalizes with QR. The basis `U` has shape
`(d, k)` and is clipped to the configured rank budget. `project(G)` removes the protected feature
component: `G - (G U) U^T`. This projector acts on the final feature axis of its input.

QR keeps the old basis's columns first, so once `k` reaches the budget no new direction is
admitted and later tasks are unprotected at this level. With `training.null_space: feature` the
trainer projects the gradient before AdamW, and only `out_proj.weight` has a `d_model` axis to
project (through its transpose); `x_proj*`, `A_log` and `A_b_log` are skipped with a one-time
warning.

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

Readers are identity modules that store the `id()` of the parameter they protect
(`dst_param_id`) and their kind (`module_name`). The step and C readers wrap the conv output `u`,
shape `(B, L, d_inner)`, just before `x_proj_step` / `x_proj_C`, and the out reader wraps the scan
output before `out_proj`. The A and B readers are not on the forward path: the mixer calls them on
the side, A with the step size `delta` `(B, d_inner, L)` and B with `delta @ u`
`(B, d_inner, d_inner)`, and only while `x_proj_B.weight.requires_grad` is false. `collect()`
therefore freezes every parameter and runs in eval mode, and raises "IntermReaders that never
fired" if a reader stayed silent. `batch_cov` flattens A's input as `(b d) l` and the others as
`(b l) d`, so every covariance is `d_inner x d_inner`: on Vim-small, 216 matrices of 768 x 768,
510 MB in float32, and as much again for the projectors.

`adaptive_threshold` uses a second-difference knee in the descending singular spectrum; at 128 or
more values it smooths the spectrum first. The chosen index and following directions are treated
as the null space. As `||N||_F = sqrt(k)` for a rank-`k` orthogonal projector, the `k` null-space
directions are scaled by `1 - eta + eta / sqrt(k)` and the protected directions by `1 - eta`. Thus
larger `eta` suppresses movement in the protected directions more strongly, while the normalized
null component is also scaled; it is not an unscaled identity on the null directions.

For a Gaussian update of a parameter with `n` input directions, projection keeps
`sqrt((k a^2 + (n - k) b^2) / n)` of its norm, with `a = 1 - eta + eta / sqrt(k)` and
`b = 1 - eta`. With a large null space this is mostly a learning-rate cut: at `eta = 0.95` with
`k = 672` of `n = 768`, `a = 0.087` and `b = 0.05`, so the update keeps about 8% of its norm and a
null direction moves only 1.7 times as far as a protected one. 95% of the kept energy lies in the
null space only because it has seven times as many directions. The profiler's eta table compares
this prediction with `ParamNullSpace.project`.

## Shared-head logit replay

The shared classifier sees only classes registered through the current task during the awake
cross-entropy step. At task start, the trainer snapshots it as a frozen `old_head`. In each joint
step, for every earlier task in the buffer, replay draws as many hidden states as the batch has
images from the SWR generator, conditioned on that task's `StatsBuffer` statistics, under
`no_grad`. The states do not depend on the backbone, so only the shared head gets a gradient:
`replay_weight * T^2 * KL(softmax(old_head(h)[:, :K] / T) || softmax(head(h)[:, :K] / T))`, with
`T = replay_temperature` (default 2; `T^2` keeps the gradient on the cross-entropy's scale).
`replay_kd_classes="old"` sets `K` to the classes seen before the task. A softmax over those alone
does not change when all old logits drop together, which is how the current task's cross-entropy
lowers them; `"seen"` also includes the current task's columns, so the teacher keeps the new
classes as unlikely on old states as they were at task start.

Replay is absent on task zero, with per-task heads, or when replay weight is zero. Warmup (Phase 1)
already runs the cross-entropy over every seen class, so it lowers the old classes' logits, but it
has no replay term. The teacher is snapshotted before warmup and only the joint phase distils back
toward it, so a longer warmup lets the old columns drift for longer before replay acts. With
`null_space: param` the warmup's backbone updates are projected as well.

## Persistent continual-learning memory

| Method | Persistent state | Size on Vim-small | Main use |
|---|---|---|---|
| Mamba-CL `ParamNullSpace` | Per-parameter input covariances, summed over tasks, then their projectors | 216 matrices of 768 x 768: 510 MB float32, plus 510 MB of projectors; constant in the number of tasks | Protects directions of each trainable parameter's observed inputs |
| Inf-SSM | A frozen previous model | One copy of the network (25.4 M encoder parameters, ~102 MB float32), plus one extra forward pass per training step | Penalises the Grassmann distance between the current and old per-token (A, C) observability subspaces |
| PPCA replay (`LowRankStats`) | Per-class mean, top eigenvectors and eigenvalues, residual diagonal | 27,712 bytes per class at rank 16 and 384-d: 2.8 MB for 100 classes, linear in classes | Generates feature samples for shared-head retraining without retaining images or raw features |

These memories preserve different objects: parameter-input statistics, a full previous network,
and compact per-class feature distributions, respectively. HippoCortex keeps the first in its
trainer (`null_space: param`, the default) and the third in its sleep phase.

## Common failure modes and checks

- **Unexpected backbone gradients:** print trainable parameter names and compare them with the
  `x_proj*`, `out_proj.weight`, `A_log`, `A_b_log`, and active head patterns.
- **Missing or silent projection readers:** check that `reload_params()` ran after checkpoint
  loading (it attaches the readers). "IntermReaders that never fired" from `collect()` usually
  means the A and B readers saw a trainable `x_proj_B`; they fire only with every parameter frozen.
- **Feature projector stops growing:** `current_rank == rank_budget` after an early task means
  later tasks add no protected directions.
- **Projection dimension mismatch:** compare the reader covariance dimension with the parameter
  input axis (right projection) or channel/output axis (left projection).
- **Unstable knee or empty spectrum:** inspect the singular values, covariance scale, and the
  resulting null dimension before changing `eta`; the knee is spectrum-dependent.
- **Unexpected update shrinkage:** measure update norms before and after projection and compare
  them with the kept fraction above; at `eta = 0.95` the effective learning rate can be an order
  of magnitude below the configured one.
- **Replay loss is zero:** check that an earlier task exists in the buffer, the head is shared,
  replay weight is nonzero, and the old head snapshot was made at task start.
- **Poor old-class logits after replay:** verify the `old` versus `seen` class slice and
  temperature, then check replay sample counts and warmup/joint phase configuration.
- **Sleep covariance reconstruction error:** check feature count versus requested PPCA rank,
  covariance normalization (`LowRankStats` divides by `N`, `torch.cov` by `N - 1`), and that
  features are finite and have the configured dimension.

For local measurements without datasets or downloads, run
`python scripts/profile_projection_and_sleep.py --quick` (under a minute on a two-core laptop CPU).
TinyDefocus has no `IntermReader`s, so quick mode runs `ParamNullSpace.collect()` and `update()` on
a randomly initialised two-block, 32-d Vim-small. From one timed 768-d SVD it extrapolates the SVD
time of `update()` on Vim-small's 216 matrices; that is a lower bound, as `update()` also finds each
knee and builds each projector (on a two-core CPU, 31 s of SVDs against 53 s for the real call).
Without `--quick` both use a full Vim-small at 224 px.
