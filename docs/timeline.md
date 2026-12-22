# Timeline

Copied from the proposal; update this as reality shifts. Use this as the source of truth for "what month are we in and what should be happening".

| Month | Phase                                                                                             |
| ----- | ------------------------------------------------------------------------------------------------- |
| 1–3   | **Stage 1** — SWR generator + null-space projector on Mamba; benchmark on Split-CIFAR100 and ImageNet-R; paper submission. |
| 4–5   | **Stage 2a** — Hybrid Mamba-Transformer architecture design and training on vision datasets.      |
| 6–7   | **Stage 2b** — Simulator validation in Mujoco / Isaac Sim Go2 environment; sequential task curriculum. |
| 8–9   | **Stage 2c** — Go2 Edu deployment at WSO2 Colombo; real-world sequential task experiments.         |
| 10    | **Stage 2d** — Analysis, second paper submission, open-source release.                             |

## Deliverables

| Stage   | Deliverable                                                                                              |
| ------- | -------------------------------------------------------------------------------------------------------- |
| Stage 1 | ~8–10% accuracy gain over Mamba-CL; ~4% over Inf-SSM on Split-CIFAR100.                                   |
| Stage 1 | Peer-reviewed publication: HippoCortex SWR replay on Mamba SSM.                                          |
| Stage 2 | Hybrid Mamba-Transformer continual learning architecture.                                                |
| Stage 2 | Deploy continual learning model to Go2 Edu.                                                              |
| Stage 2 | Second peer-reviewed publication on embodied continual learning.                                         |

## Tracking

Add notes here (or in `lit-review/meetings/` / `lit-review/daily/`) as milestones slip or re-order. Don't silently edit the table above — strike through and annotate so the history of how the plan evolved is legible.

- **2026-12-22.** Stage 1 is done, about three months later than planned. The method changed from per-task statistics with a CVAE generator to per-class PPCA traces, a drift map and a sleep phase that retrains a copy of the head. Final results: CIFAR-100 62.3 → 74.7 AA over Mamba-CL (Inf-SSM's protocol), 80.0 → 83.7 (Mamba-CL's protocol), ImageNet-R 68.8 → 73.1, Caltech-256 72.3 → 87.9 (one seed), and Inf-SSM on ImageNet-R 32.0 → 56.6. The Stage 1 target "~8–10% over Mamba-CL" was met only in Inf-SSM's protocol. Paper and thesis are written. Stage 2 (Jetson Orin NX, Go2 Edu) has not started.
