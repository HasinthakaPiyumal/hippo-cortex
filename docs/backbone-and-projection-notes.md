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
