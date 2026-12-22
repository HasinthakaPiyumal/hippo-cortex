# HippoCortex

**Sleep-Phase Replay of Class Traces for Continual Learning in Vision State Space Models**

*Group 07, B.Sc. Hons. Software Engineering, University of Kelaniya. Supervised by Dr. Nalin Warnajith.*

---

## Overview

In class-incremental learning a model learns new classes in tasks and, at test time, must pick the right class among all classes seen so far, with no task label. We study this with Vision Mamba (Vim-small, 26M parameters) and no stored images.

The two existing Mamba methods keep the backbone stable: Mamba-CL projects gradients into the null space of earlier tasks, and Inf-SSM regularises the state of the SSM. Mamba-CL keeps 96.5% accuracy on CIFAR-100 when told the task but only 62.3% when not told, so most of the forgetting is in the shared classifier.

**HippoCortex** adds a short sleep phase after each task and leaves the learner itself unchanged:

1. **Trace.** For every new class, store a rank-16 PPCA summary of its features: a mean, 16 main directions and their sizes, and one leftover variance per feature (27.7 KB per class, 2.8 MB for 100 classes).
2. **Drift map.** Fit an affine map from the previous backbone's features to the current one's on the current task's images (ridge regression towards the identity, closed form) and move every stored trace with it: `mu -> A mu + b`, `Sigma -> A^T Sigma A`.
3. **Sleep.** Sample 200 features per class from all traces and retrain a copy of the classifier on them (200 Adam steps, a few seconds per task). Predictions use this copy.

The idea is borrowed loosely from the hippocampus replaying recent experience to the neocortex during sleep.

## Results (Stage 1)

Final average accuracy (AA, %) and forgetting (FM, points) after the last task, 10 tasks, Vim-small from ImageNet weights. Mean of seeds 0, 10 and 100 unless marked.

| Setting | Learner | Learner alone | + sleep, stale traces | + sleep, drift map (HippoCortex) |
|---|---|---|---|---|
| CIFAR-100, Inf-SSM's protocol | Mamba-CL | 62.3 / 34.4 | 74.2 / 21.8 | **74.7 / 10.8** |
| CIFAR-100, Mamba-CL's own protocol | Mamba-CL | 80.0 / 8.6 | 83.3 / 10.2 | **83.7 / 7.0** |
| ImageNet-R | Mamba-CL | 68.8 / 13.5 | 72.7 / 10.8 | **73.1 / 2.7** |
| Caltech-256 (seed 0) | Mamba-CL | 72.3 / 23.4 | 85.9 / 8.1 | **87.9 / 2.7** |
| ImageNet-R | Inf-SSM | 32.0 / 49.6 | 23.2 / 62.8 | **56.6 / 15.0** |

What we learned:

- Sleep works as a plug-in on both learners.
- The drift map's value grows with how far the backbone drifts. With Mamba-CL, stale traces give almost the same AA and the map mainly halves forgetting. With Inf-SSM, which trains all weights, stale traces are worse than no sleep and the map adds 33 points.
- The map costs the newest task (58.2% against 90.1% with stale traces on CIFAR-100), and on 20 tasks stale replay ends with higher AA.
- On CIFAR-100 a frozen ImageNet Vim-small with the same sleep head reaches 74.0%, within 0.7 points. On ImageNet-R and Caltech-256 continual training pays off.

The paper and the thesis (`docs/thesis/`) give all tables, the statistical tests and the limitations. Results are logged in W&B (`hippocortex-stage1`).

## Status

| Stage | State |
|---|---|
| Stage 1: method, benchmarks, paper | Done: all runs finished, paper and thesis written |
| Stage 2: Jetson Orin NX and Unitree Go2 Edu | Not started; no on-device timing yet |

---

## Team

| Member | ID |
|---|---|
| Hasinthaka Piyumal | SE/2021/036 |
| Praveen Dedigama | SE/2021/031 |
| Induwara Mihisara | SE/2021/025 |
| Thagya Kavindi | SE/2021/062 |

**Supervisor:** Dr. Nalin Warnajith, Software Engineering Teaching Unit, Faculty of Science, University of Kelaniya.
**Hardware:** Stage 2 hardware access (Unitree Go2 Edu at WSO2 Colombo) approved via the WSO2 Call for Proposals on Unitree Go2 Edu Robot-based Projects.

---

## Environment Requirements

Before touching a single `pip install`, read this. Getting these wrong is the most common reason setup fails completely.

### Operating system

> **Windows users: you must use WSL2.**

`mamba-ssm` and `causal-conv1d` both build CUDA C++ extensions. Their build scripts use Linux-style paths internally. On native Windows, the NVCC compiler expands those paths with backslashes inside preprocessor macros and the build crashes with `"#" not expected here` — this is an unfixed upstream bug with no workaround on Windows.

**Do all of the following steps inside WSL2 (Ubuntu 22.04 recommended).** Your Windows files are accessible at `/mnt/c/` inside WSL2 so nothing is lost.

If you have not set up WSL2 yet:
```
# In Windows PowerShell (run as Administrator)
wsl --install
# Restart, then open Ubuntu from the Start menu
```

macOS and Linux users can follow the same steps natively.

### Python version — 3.11 exactly

| Python | Status |
|---|---|
| 3.10.x | Works but not tested |
| **3.11.x** | ✅ Use this |
| 3.12+ | ❌ Broken — `distutils` was removed in 3.12; `mamba-ssm`'s CUDA builder crashes at install |
| 3.13+ | ❌ Broken for the same reason |

Check before creating your venv:
```bash
python3.11 --version   # must print Python 3.11.x
```

If 3.11 is not available in WSL:
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3.11-dev
```

### CUDA version

`mamba-ssm` requires a real NVIDIA GPU with CUDA 12.x. CPU-only machines cannot run training.

```bash
nvcc --version      # check CUDA compiler version
nvidia-smi          # check driver and CUDA runtime version
```

CUDA 12.1 or 12.2 are both confirmed to work.

### mamba-ssm version — 1.2.2, do not upgrade

Mamba 2 (≥ 2.0.0) eliminates the `x_proj` parameter that HippoCortex's null-space projector targets. Upgrading silently breaks projection — no error at import, only when training starts.

---

## Installation

Follow these steps in order. **Do not skip steps or reorder them.** `mamba-ssm` and `causal-conv1d` both import `torch` at build time — if torch is not already installed when you install them, the build fails immediately.

### Step 1 — Open WSL2 and navigate to the project

```bash
# In WSL2 terminal
cd /mnt/d/researches/hippo-cortex    # adjust path to match your Windows drive/folder
```

### Step 2 — Create a Python 3.11 virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` at the start of your prompt. **You must run `source .venv/bin/activate` every time you open a new WSL2 terminal.**

Verify you are using the right Python:
```bash
python --version   # must print Python 3.11.x
which python       # must point to .venv/bin/python, NOT a Windows path
```

### Step 3 — Install PyTorch with CUDA 12.1

```bash
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu121
```

Verify before continuing:
```bash
python -c "import torch; print(torch.__version__, '| CUDA:', torch.cuda.is_available())"
# Expected: 2.3.1+cu121 | CUDA: True
```

Do not continue to the next step if CUDA shows False.

### Step 4 — Install causal-conv1d from pre-built wheel

`causal-conv1d` must be installed from a pre-built wheel — the source build is broken on Linux when using the default GCC/CUDA combination. Download and install the wheel directly:

```bash
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu122torch2.3cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```

If that URL fails (cxx11abi mismatch), try the FALSE variant:
```bash
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu122torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

Verify:
```bash
python -c "import causal_conv1d; print('causal_conv1d OK')"
```

### Step 5 — Install mamba-ssm from pre-built wheel

Same approach — use the pre-built wheel:

```bash
pip install https://github.com/state-spaces/mamba/releases/download/v1.2.2/mamba_ssm-1.2.2+cu122torch2.3cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```

If that fails, try the FALSE variant:
```bash
pip install https://github.com/state-spaces/mamba/releases/download/v1.2.2/mamba_ssm-1.2.2+cu122torch2.3cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
```

Verify — version must be exactly 1.2.2:
```bash
python -c "import mamba_ssm; print(mamba_ssm.__version__)"
# Expected: 1.2.2
```

### Step 6 — Install remaining dependencies

```bash
pip install -r requirements.txt
```

### Step 7 — Install the package in editable mode

```bash
pip install -e .
```

This makes `import hippocortex` work from any directory without needing to set `PYTHONPATH`.

### Step 8 — Verify the full install

Run all three checks:

```bash
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import mamba_ssm; print('mamba-ssm:', mamba_ssm.__version__)"
python -c "import hippocortex; print('hippocortex:', hippocortex.__version__)"
```

Expected output:
```
PyTorch: 2.3.1+cu121 | CUDA: True
mamba-ssm: 1.2.2
hippocortex: 0.1.0
```

### Step 9 — Log in to Weights & Biases

```bash
wandb login
# Paste your API key from https://wandb.ai/authorize
```

All experiment runs log to the `hippocortex-stage1` project automatically.

---

## Download Datasets

```bash
# CIFAR-100 (~170 MB)
python scripts/download_datasets.py --dataset cifar100 --root data/cifar100

# ImageNet-R (~430 MB)
python scripts/download_datasets.py --dataset imagenet_r --root data/imagenet_r
```

> `data/` is gitignored — do not commit datasets.

---

## Running Tests

```bash
# All tests
pytest

# One module at a time
pytest tests/cl/
pytest tests/models/
pytest tests/utils/test_metrics.py

# With verbose output
pytest -v
```

Tests that require a downloaded dataset are marked `@pytest.mark.skip` by default. Remove the decorator once the dataset is present and run `pytest tests/data/ -v`.

---

## Running Experiments

All Stage 1 results come from one harness, `baselines/inf-ssm/train_eval.py`, run on Kaggle (two T4 GPUs). It follows Inf-SSM's official protocol (shared head, AdamW, best epoch on held-out images) and adds Mamba-CL and HippoCortex:

| `--cl_method` | What it trains |
|---|---|
| `reg` | Inf-SSM (default) |
| `seq` | sequential fine-tuning, the lower bound |
| `mamba_cl` | Mamba-CL's null-space projection under this protocol |
| `hippocortex` | Mamba-CL as the awake learner, plus the sleep phase after every task |

`--sleep true` adds the same sleep phase to any other learner (this is how Inf-SSM + sleep was run). `--sleep_variants` picks the sleep heads trained side by side on one backbone. `class_lowrank` is the stale-trace head, `class_lowrank_sdc` the SDC-style head and `class_lowrank_ldc` the drift map (HippoCortex). `--optim mamba_cl` switches to Mamba-CL's own optimisation.

```bash
cd baselines/inf-ssm
# HippoCortex, CIFAR-100, 10 tasks, seed 0, task 0 trained from ImageNet weights
python train_eval.py -d cifar100 -dr ../../data/cifar100 -t 10 -e 40 -b 128 --seed 0 --finetune vim_small_in1k --full_run \
    --cl_method hippocortex --optim mamba_cl --null_eta 0.95 \
    --sleep_variants class_lowrank class_lowrank_sdc class_lowrank_ldc \
    --ckpt_dir ./checkpoints --data_parallel true --grad_ckpt true
```

The Kaggle notebooks in `notebooks/kaggle/` hold every run as a preset (pick `RUN`, attach the `HF_TOKEN` and `WANDB_API_KEY` secrets, Run All):

| Notebook | Runs |
|---|---|
| `2026-12-13_stage1_final_runs.ipynb` | main HippoCortex runs (CIFAR-100, ImageNet-R, no projection, 20 tasks), Inf-SSM seeds |
| `2026-12-09_mamba_cl_original_sleep.ipynb` | sleep on Mamba-CL's own code and protocol |
| `2026-12-21_plugin_runs.ipynb` | Inf-SSM + sleep, Caltech-256 |
| `2026-12-21_posthoc_baselines.ipynb` | frozen backbone, NCM, FeCAM, extra sleep on saved checkpoints |
| `2026-12-16_oracle_and_trace_diagnostics.ipynb` | oracle and trace-width diagnostics |

Checkpoints are mirrored to Hugging Face so a run can resume on another account. No run may start from a task-0 checkpoint: every run trains task 0 itself (`--full_run`).

---

## Package Layout

```
baselines/
  inf-ssm/        harness used for every Stage 1 result (train_eval.py), Inf-SSM, Mamba-CL port,
                  Caltech-256 / ImageNet-R / CIFAR-100 loaders, post-hoc baselines, trace diagnostics
  mamba-cl/       Mamba-CL's own code and protocol, with the sleep phase added (utils/hippo_sleep.py)
hippocortex/
  cl/sleep.py     the sleep phase: PPCA traces, drift map, SDC-style shifts, head copies
  cl/             also the earlier per-task stats buffer, null-space projector and CVAE replay (first design)
  models/, data/, training/, utils/
                  first-design trainer, backbone wrapper, loaders, metrics, W&B logging
experiments/      first-design configs and runners (stage1_*), Stage 2 placeholders (stage2*)
notebooks/kaggle/ one notebook per batch of runs, dated
scripts/          dataset download and splits, feature extraction, early experiments
tests/            pytest suite (CPU)
docs/             architecture notes, hardware notes, timeline, thesis (LaTeX)
wandb-runs/       W&B export script and run index
```

The first design (one Gaussian per task and a CVAE generator, `experiments/stage1_*/run.py`) did worse than no replay and was replaced by the per-class traces; its code is kept for the record.

---

## Troubleshooting

**`"#" not expected here` during causal-conv1d install**  
You are on native Windows, not WSL2. Source builds of `causal-conv1d` and `mamba-ssm` are broken on Windows due to a NVCC path-escaping bug. Switch to WSL2 and use the pre-built wheels in Steps 4 and 5.

**`ModuleNotFoundError: No module named 'torch'` during mamba-ssm or causal-conv1d install**  
PyTorch is not installed yet, or you are in the wrong virtual environment. Run `which python` — if the path is under `/mnt/c/` or points to a Windows `.venv`, you activated the Windows venv inside WSL2. Run `deactivate`, then `source .venv/bin/activate` from the repo root inside WSL2.

**`which python` shows a path under `/mnt/c/` inside WSL2**  
You activated the Windows `.venv` inside WSL2. They are incompatible. Deactivate and re-activate the Linux venv:
```bash
deactivate
cd /mnt/d/researches/hippo-cortex   # adjust to your path
source .venv/bin/activate
which python    # must now show /mnt/d/.../hippo-cortex/.venv/bin/python
```

**`BackendUnavailable: Cannot import 'setuptools.backends.legacy'` on `pip install -e .`**  
Your `pyproject.toml` has the wrong build backend. Open it and change:
```toml
build-backend = "setuptools.backends.legacy:build"   # wrong
```
to:
```toml
build-backend = "setuptools.build_meta"              # correct
```

**`python --version` shows 3.12 or 3.13`**  
Install Python 3.11 in WSL2:
```bash
sudo apt update && sudo apt install python3.11 python3.11-venv python3.11-dev
```
Then recreate the venv with `python3.11 -m venv .venv`.

**`nvcc was not found` / `bare_metal_version is not defined`**  
The CUDA Toolkit (which provides `nvcc`) is not installed. In WSL2:
```bash
sudo apt install nvidia-cuda-toolkit
```
Or install CUDA Toolkit 12.1 from [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads) selecting Linux → x86_64 → WSL-Ubuntu.

**`CUDA: False` when PyTorch is installed**  
You installed CPU-only PyTorch. Reinstall with the CUDA index URL from Step 3.

**`mamba_ssm.__version__` prints `2.x.x`**  
Wrong version installed. Force reinstall:
```bash
pip install mamba-ssm==1.2.2 --force-reinstall
```

**`ImportError: cannot import name 'hippocortex'`**  
Editable install is missing. From the repo root with the venv active:
```bash
pip install -e .
```

**`wandb: ERROR Not logged in`**  
```bash
wandb login   # paste API key from https://wandb.ai/authorize
```

**Tests fail with `NotImplementedError`**  
That module stub was never implemented (some first-design and Stage 2 modules are placeholders).

---

## References

- Buzsáki, G. (2015). Hippocampal sharp wave-ripple: A cognitive biomarker for episodic memory and planning. *Hippocampus*, 25(10), 1073–1188.
- Cheng, D. et al. (2024). Mamba-CL: Optimizing selective state space model in null space for continual learning. *arXiv:2411.15469*.
- De Lange, M. et al. (2022). A continual learning survey: Defying forgetting in classification tasks. *IEEE TPAMI*, 44(7), 3366–3385.
- Gu, A., & Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752*.
- Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*, 114(13), 3521–3526.
- Lee, I. N. et al. (2025). Exemplar-free continual learning for state space models. *arXiv:2505.18604*.
- McClelland, J. L. et al. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*, 102(3), 419–457.
- Rebuffi, S.-A. et al. (2017). iCaRL: Incremental classifier and representation learning. *CVPR*.
- Saha, G. et al. (2021). Gradient projection memory for continual learning. *ICLR*.
- Shin, H. et al. (2017). Continual learning with deep generative replay. *NeurIPS*.
- Sohn, K. et al. (2015). Learning structured output representation using deep conditional generative models. *NeurIPS*.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
