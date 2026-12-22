"""Inf-SSM baseline: class-incremental training and evaluation of Vim-small.

Follows vim/main.py + vim/cl_methods/inf_ssm.py of the official code
(https://github.com/isaacNingLee/Inf-SSM, CVPR 2026), with three additions for Kaggle:
resumable checkpoints mirrored to Hugging Face, nn.DataParallel over all visible GPUs, and
optional per-block gradient checkpointing to fit Vim-small in 16 GB.

Protocol (as in the official scripts):
- Task 0 is not trained: training starts from a Vim-small checkpoint already fine-tuned on task 0
  (`--finetune hf` downloads the authors' one, seed 0 only). `--full_run` trains task 0 too,
  e.g. from the ImageNet Vim-small weights (`--finetune vim_small_in1k`).
- Each task t >= 1: fresh AdamW + cosine schedule, 40 epochs, logits restricted to the task's
  classes, loss = soft-target CE (mixup/cutmix) + Inf-SSM penalty against the model after task t-1.
  After each epoch the current-task val accuracy is measured; the best epoch is reloaded at the end.
- The base LR is multiplied by --task_lr_scaling at every task boundary, task 0 included.
- After each task: class-incremental (and task-incremental) test accuracy on all tasks so far.
  AA = mean accuracy after the last task, AIA = mean of AA over tasks, FM = mean forgetting.

`--cl_method seq` drops the penalty (sequential fine-tuning). `--cl_method mamba_cl` replaces it with
Mamba-CL's null-space projection (mamba_cl.py), so Mamba-CL runs under this same protocol.
`--cl_method hippocortex` is HippoCortex: Mamba-CL's null-space projection for the backbone (awake) plus a sleep phase
after every task (hippocortex/cl/sleep.py) that stores a compressed per-class memory trace of the task's features and
replays generated features of every class seen so far into copies of the shared head. The training head is never
changed by the sleep, so its accuracy (the usual AA / FM / ...) is exactly Mamba-CL's; every sleep variant is reported
next to it as sleep/<variant>/AA etc. `--sleep true` adds the same sleep phase to any other --cl_method (e.g. seq).
`--optim mamba_cl` swaps in Mamba-CL's own optimisation (Adam lr 2e-4 with the head at x50 and no weight decay, 5e-5 elsewhere,
no per-task LR scaling, no warmup, LR x0.1 at 50%/80% of the epochs); the rest of the protocol is unchanged.
"""
import argparse
import json
import math
import os
import random
import sys
import uuid
from copy import deepcopy
from time import time as ttime

import numpy as np
import torch
import tqdm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from torch import nn, Tensor
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

import mamba_cl
from cl_datasets import build_cl_splits, build_transform
from inf_ssm import InfSSMForward
from mamba_vim import KERNEL_IMPORT_ERRORS, MODELS, load_finetune

CKPT_TASK, CKPT_EPOCH, CKPT_BEST = "task_end.pt", "epoch.pt", "task_best.pt"
RESULTS, WANDB_ID = "results.json", "wandb_id.txt"
NUM_CLASSES = {'cifar100': 100, 'imagenet_r': 200, 'caltech256': 250}

# Hyperparameters of the official launch scripts (vim/scripts/*.sh = paper Tables 12/13).
# Common to all: batch 128, 40 epochs, weight decay 0.1, drop path 0.
PRESETS = {
    ('cifar100', 10): dict(lr=1e-5, warmup_lr=1e-6, min_lr=1e-7, task_lr_scaling=0.5, reg_lambda=3e4, hf_dir='cifar100_10task'),
    ('cifar100', 5): dict(lr=1e-5, warmup_lr=1e-6, min_lr=1e-7, task_lr_scaling=0.5, reg_lambda=2e5, hf_dir='cifar100_5task'),
    ('imagenet_r', 10): dict(lr=5e-4, warmup_lr=1e-4, min_lr=1e-5, task_lr_scaling=0.25, reg_lambda=2.5e5, hf_dir='10task'),
    ('imagenet_r', 5): dict(lr=5e-4, warmup_lr=1e-4, min_lr=1e-5, task_lr_scaling=0.25, reg_lambda=1e6, hf_dir='5task'),
    ('caltech256', 10): dict(lr=1e-4, warmup_lr=1e-4, min_lr=1e-5, task_lr_scaling=0.5, reg_lambda=2.5e6, hf_dir='caltech256_10task'),
    ('caltech256', 5): dict(lr=1e-4, warmup_lr=1e-4, min_lr=1e-5, task_lr_scaling=0.5, reg_lambda=2.5e6, hf_dir='caltech256_5task'),
}
TASK0_HF_REPO = "ileening0022/Inf-SSM"  # the authors' task-0 checkpoints: <hf_dir>/task_0_checkpoint_seed_<seed>.pth
VIM_SMALL_IN1K = ("hustvl/Vim-small-midclstok", "vim_s_midclstok_80p5acc.pth")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # CPU only for smoke tests


def str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def get_args():
    p = argparse.ArgumentParser(description='Inf-SSM class-incremental learning on Vim')
    p.add_argument('-d', '--dataset', required=True, choices=tuple(NUM_CLASSES))
    p.add_argument('-dr', '--data_root', default='', help='CIFAR-100: dir holding cifar-100-python/ (fetched from the team Drive if missing); ImageNet-R / Caltech-256: the extracted image folder')
    p.add_argument('-t', '--num_tasks', type=int, default=10)
    p.add_argument('--random_class', action='store_true', help='shuffle the class order with --seed (official default: natural order)')
    p.add_argument('--seed', type=int, default=0, help='paper: 0, 10, 100')
    p.add_argument('-m', '--model', default='vim_small', choices=tuple(MODELS))
    p.add_argument('--depth', type=int, default=None, help='override the number of Vim blocks (smoke tests only)')
    p.add_argument('--finetune', default='hf', help="task-0 checkpoint path; 'hf' = the authors' one for this benchmark and seed; "
                                                   "'vim_small_in1k' = ImageNet Vim-small weights (use with --full_run); 'none' = random init")
    p.add_argument('--full_run', action='store_true', help='also train task 0 (with --cl_method seq semantics, no old model)')
    p.add_argument('--cl_method', default='reg', choices=('reg', 'seq', 'mamba_cl', 'hippocortex'),
                   help='reg = Inf-SSM, seq = plain sequential fine-tuning, mamba_cl = Mamba-CL null-space projection (mamba_cl.py), '
                        'hippocortex = mamba_cl + the sleep phase (hippocortex/cl/sleep.py)')
    p.add_argument('--reg_mode', default='inf_ssm', choices=('inf_ssm', 'mse'))
    p.add_argument('--reg_lambda', type=float, default=None, help='default: the paper value for this benchmark')
    p.add_argument('--null_eta', type=float, default=0.95, help='mamba_cl: weight of the null-space projection (Mamba-CL: 0.95, 0.90 for 10-split ImageNet-R)')
    # HippoCortex sleep phase (on by default with --cl_method hippocortex)
    p.add_argument('--sleep', type=str2bool, default=None, help='run the sleep phase after every task (default: only for hippocortex)')
    p.add_argument('--sleep_variants', nargs='+', default=['class_lowrank', 'class_gauss', 'class_cvae'],
                   help='memory traces, each with its own head copy: class_lowrank (main), class_gauss, class_cvae, '
                        'class_lowrank_sdc / class_lowrank_ldc (drift compensated: mean shift / linear map), '
                        'class_lowrank_ldc_scale / _strong / _strong_scale (LDC with the covariance only scaled '
                        '/ a stronger ridge / both), class_lowrank_ldc_mean (ablation: only the mean through the '
                        'map), class_lowrank_ldc_weak (weaker ridge), class_lowrank_ldc_resid / _resid_half (covariance '
                        'A^T C A + the residual covariance of the map, full / half); synaptic downscaling after sleep: '
                        'class_lowrank_wa / class_lowrank_ldc_wa (weight aligning of the rows of the newest task), '
                        'class_lowrank_ldc_shy (every seen row to the mean norm); '
                        'diagnostics: oracle_stale, oracle_current')
    p.add_argument('--sleep_sdc_scale', type=float, default=0.25,
                   help='class_lowrank_sdc: kernel bandwidth as a fraction of the median squared distance to a class mean')
    p.add_argument('--sleep_ldc_ridge', type=float, default=0.1,
                   help='class_lowrank_ldc: ridge toward the identity map, relative to the mean feature variance')
    p.add_argument('--sleep_ldc_strong_ridge', type=float, default=1.0,
                   help='class_lowrank_ldc_strong*: the stronger ridge toward the identity map')
    p.add_argument('--sleep_ldc_weak_ridge', type=float, default=0.01,
                   help='class_lowrank_ldc_weak: the weaker ridge toward the identity map')
    p.add_argument('--sleep_rank', type=int, default=16, help='class_lowrank: principal directions kept per class')
    p.add_argument('--sleep_samples', type=int, default=200, help='generated features per seen class at each sleep')
    p.add_argument('--sleep_steps', type=int, default=200, help='Adam steps on the head per sleep')
    p.add_argument('--sleep_lr', type=float, default=1e-3)
    p.add_argument('--sleep_cvae_epochs', type=int, default=10)
    # optimisation (None = the paper value for this benchmark)
    p.add_argument('--optim', default='inf_ssm', choices=('inf_ssm', 'mamba_cl'),
                   help="inf_ssm = the paper's AdamW/cosine settings; mamba_cl = Mamba-CL's: Adam, lr 2e-4 (--lr overrides), head LR "
                        "x --head_lr_scale, weight decay 5e-5, no per-task LR scaling or warmup, LR x0.1 at 50%%/80%% of the epochs")
    p.add_argument('--head_lr_scale', type=float, default=50, help='--optim mamba_cl: LR multiplier of the head (Mamba-CL: 50)')
    p.add_argument('-e', '--epochs', type=int, default=40)
    p.add_argument('-b', '--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--warmup_lr', type=float, default=None)
    p.add_argument('--min_lr', type=float, default=None)
    p.add_argument('--task_lr_scaling', type=float, default=None)
    p.add_argument('--weight_decay', type=float, default=0.1)
    p.add_argument('--opt', default='adamw')
    p.add_argument('--opt_eps', type=float, default=1e-8)
    p.add_argument('--clip_grad', type=float, default=None)
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--cooldown_epochs', type=int, default=10)
    p.add_argument('--decay_rate', type=float, default=0.1)
    p.add_argument('--drop_path', type=float, default=0.0)
    # augmentation (DeiT/Vim defaults)
    p.add_argument('--input_size', type=int, default=224)
    p.add_argument('--eval_crop_ratio', type=float, default=0.875)
    p.add_argument('--color_jitter', type=float, default=0.3)
    p.add_argument('--aa', default='rand-m9-mstd0.5-inc1')
    p.add_argument('--smoothing', type=float, default=0.1)
    p.add_argument('--train_interpolation', default='bicubic')
    p.add_argument('--reprob', type=float, default=0.25)
    p.add_argument('--remode', default='pixel')
    p.add_argument('--recount', type=int, default=1)
    p.add_argument('--mixup', type=float, default=0.8)
    p.add_argument('--cutmix', type=float, default=1.0)
    p.add_argument('--mixup_prob', type=float, default=1.0)
    p.add_argument('--mixup_switch_prob', type=float, default=0.5)
    p.add_argument('--mixup_mode', default='batch')
    # hardware
    p.add_argument('-jt', '--workers', type=int, default=8)
    p.add_argument('--use_amp', type=str2bool, default=False, help='fp16 autocast; the paper runs in fp32')
    p.add_argument('--data_parallel', type=str2bool, default=False, help='split each batch across all visible GPUs (nn.DataParallel)')
    p.add_argument('--micro_batch', type=int, default=0, help='run each batch in chunks of this size (summed over GPUs) with gradient '
                                                              'accumulation; same update as the full batch, less memory. 0 = off')
    p.add_argument('--grad_ckpt', type=str2bool, default=False, help='recompute each Vim block in backward: much less memory, ~30%% slower')
    # logging and checkpoints
    p.add_argument('--max_tasks', type=int, default=0, help='stop after this many tasks (short diagnostic runs); 0 = all')
    p.add_argument('--run_tag', default='', help='appended to the run name, e.g. to keep a diagnostic run apart from the main one')
    p.add_argument('--use_wandb', action='store_true')
    p.add_argument('--wandb_project', default='inf-ssm-baseline')
    p.add_argument('--progress_interval', type=float, default=0, help='seconds between tqdm progress updates; 0 disables the bars')
    p.add_argument('--ckpt_dir', default='', help='resumable checkpoints and results.json under <ckpt_dir>/<run_name>; empty disables')
    p.add_argument('--hf_repo', default='', help='Hugging Face repo id to mirror the checkpoints to (token from HF_TOKEN); needs --ckpt_dir')
    p.add_argument('--hf_sync_every', type=int, default=5, help='upload the mid-task checkpoint every N epochs (0 = only at task ends)')
    p.add_argument('--hf_squash', type=str2bool, default=False, help='squash the HF repo history after each task so storage keeps one copy per file')
    args = p.parse_args()

    if args.optim == 'mamba_cl':
        # Mamba-CL's train_eval.py defaults (Adam = its ModAdam without the projection; that is applied in train_one_epoch)
        args.lr = 2e-4 if args.lr is None else args.lr
        args.opt, args.weight_decay, args.task_lr_scaling, args.warmup_epochs = 'adam', 5e-5, 1.0, 0
    preset = PRESETS.get((args.dataset, args.num_tasks), {})
    if not preset and args.optim == 'mamba_cl' and args.cl_method != 'reg':
        # e.g. 20 tasks. Mamba-CL's optimiser settings do not depend on the split; only min_lr (the floor of its
        # schedule) comes from the preset, so the 10-task one is used. Inf-SSM ('reg') has no published lambda for
        # other splits: it still needs --reg_lambda and the LR flags
        preset = {**PRESETS[(args.dataset, 10)], 'reg_lambda': 0.0, 'hf_dir': None}
    for k in ('lr', 'warmup_lr', 'min_lr', 'task_lr_scaling', 'reg_lambda'):
        if getattr(args, k) is None:
            assert k in preset, f"no paper preset for {args.dataset} with {args.num_tasks} tasks: pass --{k}"
            setattr(args, k, preset[k])
    args.hf_dir = preset.get('hf_dir')
    if args.aa is not None and args.aa.lower() == 'none':
        args.aa = None
    args.sleep = True if args.cl_method == 'hippocortex' else bool(args.sleep)
    args.nb_classes = NUM_CLASSES[args.dataset]
    args.n_classes_per_task = args.nb_classes // args.num_tasks
    if args.mixup > 0 or args.cutmix > 0:
        assert args.batch_size % 2 == 0, "mixup/cutmix needs an even batch size"
    return args


def run_name(args) -> str:
    lam = {'reg': f"_lam{args.reg_lambda:g}", 'mamba_cl': f"_eta{args.null_eta:g}",
           'hippocortex': f"_eta{args.null_eta:g}"}.get(args.cl_method, "")
    if args.optim == 'mamba_cl':
        lam += f"_mclopt_lr{args.lr:g}_hwd0"  # _hwd0: no head weight decay (the run without it erased old tasks)
    if getattr(args, 'sleep', False) and args.cl_method != 'hippocortex':
        lam += "_sleep"
    if getattr(args, 'sleep', False):
        lam += f"_k{args.sleep_rank}"
    tag = f"_{args.run_tag}" if getattr(args, 'run_tag', '') else ""
    return f"inf_ssm_{args.cl_method}{lam}_{args.model}_{args.dataset}_t{args.num_tasks}_e{args.epochs}_seed_{args.seed}{tag}"


def uses_null_space(args) -> bool:
    return args.cl_method in ('mamba_cl', 'hippocortex')


def task_lr(args, t: int) -> float:
    # main.py does `args.lr *= task_lr_scaling` at the start of every task (task 0 included)
    return args.lr * args.task_lr_scaling ** (t + 1) if args.task_lr_scaling < 1.0 else args.lr


def resolve_checkpoint(args) -> str:
    from huggingface_hub import hf_hub_download
    if args.finetune == 'hf':
        assert args.hf_dir, f"no released task-0 checkpoint for {args.dataset} with {args.num_tasks} tasks"
        fn = f"{args.hf_dir}/task_0_checkpoint_seed_{args.seed}.pth"
        try:
            return hf_hub_download(TASK0_HF_REPO, fn)
        except Exception as e:
            raise SystemExit(f"could not download {TASK0_HF_REPO}/{fn} ({type(e).__name__}). The authors only released seed 0; "
                             f"for other seeds use --full_run --finetune vim_small_in1k") from e
    if args.finetune == 'vim_small_in1k':
        return hf_hub_download(*VIM_SMALL_IN1K)
    return None if args.finetune == 'none' else args.finetune


# ---------------------------------------------------------------- state, RNG, checkpoint files

class Run:
    args: argparse.Namespace
    run_dir: str | None = None
    hub = None
    g: torch.Generator
    accum: dict  # official accum_result: {'class_i_acc': [...], 'task_i_acc': [...], 'mean_class_acc': [...], ...}
    start_time: float
    resume_epoch: dict | None = None
    null_space: mamba_cl.NullSpace | None = None  # --cl_method mamba_cl / hippocortex
    sleep = None                                   # hippocortex.cl.sleep.SleepPhase with --sleep
    sleep_accum: dict                              # variant -> accum dict, same layout as accum

    def __init__(self) -> None:
        self.val_accum: dict = {}        # accum layout, end-of-task metrics on the validation split (eval transform)
        self.sleep_val_accum: dict = {}  # variant -> the same for each sleep head
        self.joint: dict | None = None   # --num_tasks 1 (joint training): joint_accuracy() on the test set


def rng_state(R: Run) -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, 'loader': R.g.get_state()}


def set_rng_state(R: Run, s: dict) -> None:
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])
    R.g.set_state(s['loader'])


def atomic_save(obj, path: str) -> None:
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def push(R: Run, filename: str, message: str) -> None:
    if R.hub is not None:
        R.hub.push(filename, message)


def acc_matrix(R: Run, n_tasks_done: int, accum: dict | None = None) -> list[list[float]]:
    """M[t][i] = class-incremental test accuracy on task i after training task t (i <= t)."""
    accum = R.accum if accum is None else accum
    return [[accum[f'class_{i}_acc'][t - i] for i in range(t + 1)] for t in range(n_tasks_done)]


def summary(R: Run, t: int, accum: dict) -> dict:
    """AA / AIA / FM / TIL after task t from one accum dict."""
    n = t + 1
    aa = accum['mean_class_acc']
    return {'AA': aa[t], 'AIA': sum(aa[:n]) / n, 'FM': forgetting(acc_matrix(R, n, accum), t),
            'TIL': accum['mean_task_acc'][t], 'acc_matrix': acc_matrix(R, n, accum)}


def forgetting(M: list[list[float]], t: int) -> float:
    """Official forgetting(): mean over tasks i < t of (best accuracy so far - accuracy now)."""
    if t == 0:
        return 0.0
    return sum(max(M[s][i] for s in range(i, t + 1)) - M[t][i] for i in range(t)) / t


def write_results(R: Run, t: int) -> None:
    n = t + 1
    M = acc_matrix(R, n)
    aa = R.accum['mean_class_acc']
    results = {
        'run_name': run_name(R.args),
        'tasks_done': n,
        'num_tasks': R.args.num_tasks,
        'finished': n == R.args.num_tasks,
        'avg_acc': aa[t],                      # AA (class-incremental), fraction
        'avg_inc_acc': sum(aa[:n]) / n,        # AIA
        'forgetting': forgetting(M, t),        # FM
        'avg_acc_per_task': aa[:n],
        'forgetting_per_task': [forgetting(M, s) for s in range(n)],
        'til_avg_acc_per_task': R.accum['mean_task_acc'][:n],
        'acc_matrix': M,
        'accum_result': R.accum,               # same layout as the official accum_result.json
        'elapsed_hours': (ttime() - R.start_time) / 3600,
        'args': vars(R.args),
    }
    if R.sleep is not None:
        results['sleep'] = {v: summary(R, t, acc) for v, acc in R.sleep_accum.items()}
        results['sleep_memory_bytes'] = R.sleep.memory_bytes()
    if R.joint is not None:
        results['joint'] = R.joint
    if len(R.val_accum.get('mean_class_acc', [])) == n:
        # the same metrics on the validation split (held out of training, eval transform): choose the head here, not on test
        results['val'] = {'plain': summary(R, t, R.val_accum),
                          **{v: summary(R, t, acc) for v, acc in R.sleep_val_accum.items()}}
    if R.run_dir is not None:
        with open(os.path.join(R.run_dir, RESULTS), 'w') as f:
            json.dump(results, f, indent=2, default=str)
    print(f":: ** Results of task [{n}/{R.args.num_tasks}]: [ AA {results['avg_acc']:>6.2%} | AIA {results['avg_inc_acc']:>6.2%} | "
          f"FM {results['forgetting']:>6.2%} | TIL {results['til_avg_acc_per_task'][-1]:>6.2%} ] **", flush=True)
    for v, sv in results.get('sleep', {}).items():
        print(f":: ** sleep {v:<14}: [ AA {sv['AA']:>6.2%} | AIA {sv['AIA']:>6.2%} | FM {sv['FM']:>6.2%} | TIL {sv['TIL']:>6.2%} ] **",
              flush=True)
    if R.joint is not None:
        print(f":: ** joint training: AA over {len(R.joint['group_acc'])} class groups {R.joint['AA']:>6.2%} | all test images {R.joint['acc']:>6.2%} **", flush=True)
    print(f":: ** Time so far: {results['elapsed_hours']:.2f} h **", flush=True)
    if R.args.use_wandb:
        import wandb
        wandb.log({'task': t, 'AA': results['avg_acc'], 'AIA': results['avg_inc_acc'], 'FM': results['forgetting'],
                   'TIL_AA': results['til_avg_acc_per_task'][-1],
                   **({'joint/AA': R.joint['AA'], 'joint/acc': R.joint['acc']} if R.joint is not None else {}),
                   **{f'test/class_{i}_acc': M[t][i] for i in range(n)},
                   **{f'sleep/{v}/{k}': sv[k] for v, sv in results.get('sleep', {}).items() for k in ('AA', 'AIA', 'FM', 'TIL')},
                   **{f'sleep/{v}/class_{i}_acc': sv['acc_matrix'][t][i] for v, sv in results.get('sleep', {}).items()
                      for i in range(n)},
                   **{(f'val_cil/{k}' if v == 'plain' else f'sleep/{v}/val_{k}'): sv[k]
                      for v, sv in results.get('val', {}).items() for k in ('AA', 'AIA', 'FM')}})


def save_task_checkpoint(R: Run, model: nn.Module, t: int) -> None:
    if R.run_dir is None:
        return
    atomic_save({'tasks_done': t + 1, 'model': model.state_dict(), 'accum': R.accum,
                 'elapsed': ttime() - R.start_time, 'rng': rng_state(R),
                 'null_space': R.null_space.state_dict() if R.null_space is not None else None,
                 'sleep': R.sleep.state_dict() if R.sleep is not None else None,
                 'sleep_accum': R.sleep_accum if R.sleep is not None else None,
                 'val_accum': R.val_accum, 'sleep_val_accum': R.sleep_val_accum}, os.path.join(R.run_dir, CKPT_TASK))
    for fn in (CKPT_EPOCH, CKPT_BEST):
        if os.path.exists(_p := os.path.join(R.run_dir, fn)):
            os.remove(_p)
    print(f":: checkpoint saved: {R.run_dir} (tasks done: {t + 1})", flush=True)
    push(R, CKPT_TASK, f"task {t + 1} done")
    push(R, RESULTS, f"results after task {t + 1}")
    if R.hub is not None:
        R.hub.squash_history()


def setup_checkpointing(R: Run, model: nn.Module) -> int:
    """Pull this run's files from the HF mirror if they are not on disk, then restore them. Returns the number of finished tasks."""
    args = R.args
    if not args.ckpt_dir:
        assert not args.hf_repo, "--hf_repo needs --ckpt_dir"
        return 0
    R.run_dir = os.path.join(args.ckpt_dir, run_name(args))
    os.makedirs(R.run_dir, exist_ok=True)
    if args.hf_repo:
        from hf_sync import HubMirror
        R.hub = HubMirror(args.hf_repo, run_name(args), args.ckpt_dir, squash=args.hf_squash)
        if pulled := R.hub.pull([CKPT_TASK, CKPT_EPOCH, CKPT_BEST, RESULTS, WANDB_ID]):
            print(f":: pulled {pulled} from hf://{args.hf_repo}/{run_name(args)}")

    tasks_done = 0
    if os.path.exists(_p := os.path.join(R.run_dir, CKPT_TASK)):
        ckpt = torch.load(_p, map_location='cpu', weights_only=False)
        tasks_done = ckpt['tasks_done']
        model.load_state_dict(ckpt['model'])
        R.accum = ckpt['accum']
        R.val_accum = ckpt.get('val_accum') or {}  # older checkpoints have no validation results
        R.sleep_val_accum = ckpt.get('sleep_val_accum') or {}
        R.start_time = ttime() - ckpt['elapsed']
        set_rng_state(R, ckpt['rng'])
        if R.null_space is not None:
            R.null_space.load_state_dict(ckpt['null_space'], DEVICE)
        if R.sleep is not None:
            assert ckpt.get('sleep') is not None, "checkpoint has no sleep state (was it written without --sleep?)"
            R.sleep.load_state_dict(ckpt['sleep'])
            R.sleep_accum = ckpt['sleep_accum']
        print(f":: resumed from {_p}: {tasks_done}/{args.num_tasks} tasks done", flush=True)

    if os.path.exists(_p := os.path.join(R.run_dir, CKPT_EPOCH)):
        ep = torch.load(_p, map_location='cpu', weights_only=False)
        if ep['task'] == tasks_done:  # an older one belongs to a task that already finished
            assert os.path.exists(os.path.join(R.run_dir, CKPT_BEST)), f"{CKPT_EPOCH} without {CKPT_BEST}"
            R.resume_epoch = ep
    return tasks_done


def init_wandb(R: Run) -> None:
    import wandb
    _id_path = os.path.join(R.run_dir, WANDB_ID) if R.run_dir else None
    if _id_path and os.path.exists(_id_path):
        with open(_id_path) as f:
            run_id = f.read().strip()
    else:
        run_id = uuid.uuid4().hex[:12]
    wandb.init(project=R.args.wandb_project, name=run_name(R.args), config=vars(R.args), id=run_id, resume='allow')
    if _id_path and not os.path.exists(_id_path):
        with open(_id_path, 'w') as f:
            f.write(run_id)
        push(R, WANDB_ID, "wandb run id")


# ---------------------------------------------------------------- train / eval

def gpu_mem_str() -> str:
    if DEVICE.type != 'cuda':
        return ""
    peaks = [torch.cuda.max_memory_allocated(i) / 2 ** 30 for i in range(torch.cuda.device_count())]
    return " peak_mem=" + "/".join(f"{p:.1f}" for p in peaks) + "GB"


def maybe_parallel(R: Run, module: nn.Module) -> nn.Module:
    # DataParallel only wraps the forward pass: parameters, optimizer and checkpoints stay on the plain model
    if R.args.data_parallel and torch.cuda.device_count() > 1:
        return nn.DataParallel(module)
    return module


def train_one_epoch(R: Run, t: int, epoch: int, model: nn.Module, old_net: nn.Module | None, loader: DataLoader,
                    optimizer, criterion, mixup_fn, scaler) -> dict:
    args = R.args
    model.train()
    fwd = maybe_parallel(R, InfSSMForward(model, old_net, args.reg_lambda, args.reg_mode))
    pc, ac = t * args.n_classes_per_task, (t + 1) * args.n_classes_per_task
    projected = R.null_space.params(model) if R.null_space is not None and t > 0 else []
    sums = dict(loss=0., reg_loss=0., correct=0, count=0, steps=0)

    for samples, targets in tqdm.tqdm(loader, total=len(loader), desc=f"Task [{t + 1}] epoch [{epoch + 1}] train", dynamic_ncols=True,
                                      disable=args.progress_interval <= 0, mininterval=args.progress_interval):
        samples = samples.to(DEVICE, non_blocking=True)
        targets = targets.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)
        else:
            targets = nn.functional.one_hot(targets, args.nb_classes).float() * (1 - args.smoothing) + args.smoothing / args.nb_classes

        targets = targets[:, pc:ac] / targets[:, pc:ac].sum(dim=1, keepdim=True)  # back to sum = 1

        # The batch is mixed as a whole (as in the official code), then optionally run in micro-batches. Both loss
        # terms are batch means, so weighting each chunk by its share gives exactly the full-batch gradient.
        loss_value, penalty_value, correct = 0., 0., 0
        mb = args.micro_batch or samples.shape[0]
        for xs, ts in zip(samples.split(mb), targets.split(mb)):
            w = xs.shape[0] / samples.shape[0]
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=args.use_amp):
                outputs, penalty = fwd(xs)
                penalty = penalty.mean()
                outputs = outputs[:, pc:ac]
                loss = criterion(outputs, ts) + penalty
            scaler.scale(loss * w).backward()
            loss_value += loss.item() * w
            penalty_value += penalty.item() * w
            correct += (outputs.detach().argmax(dim=1) == ts.argmax(dim=1)).sum().item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training", flush=True)
            sys.exit(1)
        if args.clip_grad is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        before = mamba_cl.NullSpace.snapshot(projected) if projected else None
        scaler.step(optimizer)
        scaler.update()
        if projected:
            mamba_cl.NullSpace.project_(projected, before)

        sums['correct'] += correct
        sums['count'] += samples.shape[0]
        sums['loss'] += loss_value
        sums['reg_loss'] += penalty_value
        sums['steps'] += 1

    n = max(sums['steps'], 1)
    return {'loss': sums['loss'] / n, 'reg_loss': sums['reg_loss'] / n, 'acc': sums['correct'] / max(sums['count'], 1),
            'lr': optimizer.param_groups[0]['lr']}


@torch.no_grad()
def cl_evaluate(R: Run, model: nn.Module, loader: DataLoader, task_id: int, current: bool = False) -> dict:
    """Official cl_evaluate: class-incremental accuracy over the logits of tasks 0..task_id (and task-incremental
    accuracy within each task's logits), per task. current=True evaluates only task_id (used on the val split)."""
    model.eval()
    fwd = maybe_parallel(R, model)
    cpt = R.args.n_classes_per_task
    result = {}
    for task in range(task_id if current else 0, task_id + 1):
        loader.dataset.set_task(task)
        cil, til = 0, 0
        for images, target in loader:
            images, target = images.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=R.args.use_amp):
                output = fwd(images)[:, :(task_id + 1) * cpt]
            cil += (output.argmax(dim=1) == target).sum().item()
            til += (output[:, task * cpt:(task + 1) * cpt].argmax(dim=1) + task * cpt == target).sum().item()
        result[f'class_{task}_acc'] = cil / len(loader.dataset)
        result[f'task_{task}_acc'] = til / len(loader.dataset)
    if not current:
        result['mean_class_acc'] = sum(result[f'class_{i}_acc'] for i in range(task_id + 1)) / (task_id + 1)
        result['mean_task_acc'] = sum(result[f'task_{i}_acc'] for i in range(task_id + 1)) / (task_id + 1)
    return result


@torch.no_grad()
def joint_accuracy(R: Run, model: nn.Module, loader: DataLoader, groups: int = 10) -> dict:
    """Test accuracy of a jointly trained model (--num_tasks 1), as the mean over `groups` equal class groups.

    With one task, cl_evaluate's AA is the accuracy over all test images, while a 10-task run's AA is the mean of ten
    per-task accuracies. The two differ when the tasks have different sizes (ImageNet-R). The groups here are the tasks
    of the 10-task run (natural class order), so 'AA' compares directly with its AA."""
    assert R.args.nb_classes % groups == 0, f"{R.args.nb_classes} classes do not split into {groups} groups"
    model.eval()
    fwd = maybe_parallel(R, model)
    per = R.args.nb_classes // groups
    hit, count = torch.zeros(groups), torch.zeros(groups)
    loader.dataset.set_task(0)
    for images, target in loader:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=R.args.use_amp):
            pred = fwd(images.to(DEVICE, non_blocking=True)).argmax(dim=1).cpu()
        g = target // per
        hit += torch.bincount(g[pred == target], minlength=groups)
        count += torch.bincount(g, minlength=groups)
    acc = hit / count.clamp_min(1)
    return {'AA': acc.mean().item(), 'acc': (hit.sum() / count.sum()).item(), 'group_acc': acc.tolist()}


def build_optimizer(args, model: nn.Module, lr: float):
    """Fresh optimizer + LR schedule for one task: the paper's AdamW/cosine, or Mamba-CL's with --optim mamba_cl."""
    if args.optim == 'mamba_cl':
        # as Mamba-CL's set_learning_rates: two groups, the head at x head_lr_scale. Unlike Mamba-CL the head gets no
        # weight decay: its rows for old classes get no CE gradient here (logits are sliced to the current task, one
        # shared head), so Adam's coupled L2 term alone would drive them to 0 at ~head lr per step and erase old tasks
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        groups = [{'params': [p for n, p in trainable if 'head' not in n], 'lr': lr},
                  {'params': [p for n, p in trainable if 'head' in n], 'lr': lr * args.head_lr_scale, 'weight_decay': 0.0}]
        optimizer = create_optimizer_v2(groups, opt=args.opt, lr=lr, weight_decay=args.weight_decay, eps=args.opt_eps)
        milestones = [int(0.5 * args.epochs), int(0.8 * args.epochs)]  # Mamba-CL's [5, 8] of 10 epochs
        scheduler, _ = create_scheduler_v2(optimizer, sched='multistep', num_epochs=args.epochs, decay_milestones=milestones,
                                           decay_rate=0.1, warmup_epochs=0, min_lr=args.min_lr)
    else:
        optimizer = create_optimizer_v2(model, opt=args.opt, lr=lr, weight_decay=args.weight_decay, eps=args.opt_eps)
        scheduler, _ = create_scheduler_v2(optimizer, sched='cosine', num_epochs=args.epochs, min_lr=args.min_lr, warmup_lr=args.warmup_lr,
                                           warmup_epochs=args.warmup_epochs, cooldown_epochs=args.cooldown_epochs, decay_rate=args.decay_rate)
    return optimizer, scheduler


class FeatureNet(nn.Module):
    """The pre-logits feature of either Vim (mamba_vim's forward_features also returns the SSM states)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        out = self.model.forward_features(x)
        return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def features(R: Run, model: nn.Module, dataset) -> tuple[Tensor, Tensor]:
    """Features and labels of a dataset (in its current task / partition), eval mode."""
    was_training = model.training
    model.eval()
    fwd = maybe_parallel(R, FeatureNet(model))
    # its own generator: the worker seeds must not come from the global RNG, so the sleep's feature passes leave the
    # training randomness (and therefore the training head) exactly as in a --cl_method mamba_cl run
    loader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=R.args.batch_size * 2,
                        num_workers=R.args.workers, pin_memory=True, generator=torch.Generator().manual_seed(0))
    xs, ys = [], []
    for images, target in loader:
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=R.args.use_amp):
            xs.append(fwd(images.to(DEVICE, non_blocking=True)).float())
        ys.append(target.to(DEVICE))
    model.train(was_training)
    return torch.cat(xs), torch.cat(ys)


def val_eval_loader(R: Run, ds_val) -> DataLoader:
    """The validation split with the eval transform, for the end-of-task class-incremental metrics. Its own generator:
    the extra passes must not draw from R.g, which the train loader uses."""
    ds = mamba_cl.eval_view(ds_val, build_transform(False, R.args))
    return DataLoader(ds, sampler=SequentialSampler(ds), batch_size=R.args.batch_size * 2, num_workers=R.args.workers,
                      pin_memory=True, generator=torch.Generator().manual_seed(0))


def build_sleep(args, model: nn.Module):
    """hippocortex.cl.sleep.SleepPhase sized for this model (the repo root is put on sys.path)."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    if root not in sys.path:
        sys.path.insert(0, root)
    from hippocortex.cl.sleep import SleepPhase
    return SleepPhase(feature_dim=model.head.in_features, n_classes=args.nb_classes, variants=tuple(args.sleep_variants),
                      rank=args.sleep_rank, samples_per_class=args.sleep_samples, steps=args.sleep_steps, lr=args.sleep_lr,
                      cvae_epochs=args.sleep_cvae_epochs, sdc_scale=args.sleep_sdc_scale,
                      ldc_ridge=getattr(args, 'sleep_ldc_ridge', 0.1),
                      ldc_strong_ridge=getattr(args, 'sleep_ldc_strong_ridge', 1.0),
                      ldc_weak_ridge=getattr(args, 'sleep_ldc_weak_ridge', 0.01), seed=args.seed, device=DEVICE)


def task_features(R: Run, model: nn.Module, train_dataset, t: int) -> tuple[Tensor, Tensor]:
    """Train features of task t with the eval transform (the sleep's view of the task)."""
    train_dataset.set_task(t)
    return features(R, model, mamba_cl.eval_view(train_dataset, build_transform(False, R.args)))


def run_sleep(R: Run, t: int, model: nn.Module, train_dataset, old_feats: Tensor | None = None) -> None:
    """After task t: the task's train features (eval transform) -> memory traces -> replay into every head copy.
    old_feats: the same images through the backbone before task t (class_lowrank_sdc / _ldc)."""
    _stimer = ttime()
    current = None
    if 'oracle_current' in R.sleep.variants:  # diagnostic: every seen class through the current backbone
        parts = [task_features(R, model, train_dataset, j) for j in range(t)]
    feats, labels = task_features(R, model, train_dataset, t)
    if 'oracle_current' in R.sleep.variants:
        parts.append((feats, labels))
        current = (torch.cat([f for f, _ in parts]), torch.cat([y for _, y in parts]))
    cpt = R.args.n_classes_per_task
    out = R.sleep.sleep(feats, labels, model.head, t * cpt, (t + 1) * cpt, old_feats=old_feats, current=current)
    print(f"Task [{t + 1}/{R.args.num_tasks}]:: sleep on {len(feats)} features took {ttime() - _stimer:.0f}s; final replay CE "
          + " ".join(f"{k}={v:.3f}" for k, v in out.items()), flush=True)
    if R.args.use_wandb:
        import wandb
        wandb.log({'task': t, **{(f'sleep/{k}/loss' if k in R.sleep.variants else f'sleep/{k}'): v for k, v in out.items()}})


@torch.no_grad()
def sleep_evaluate(R: Run, model: nn.Module, loader: DataLoader, task_id: int) -> dict[str, dict]:
    """cl_evaluate for every sleep head copy (one feature pass, each head applied to it)."""
    model.eval()
    fwd = maybe_parallel(R, FeatureNet(model))
    cpt = R.args.n_classes_per_task
    out = {v: {} for v in R.sleep.variants}
    for task in range(task_id + 1):
        loader.dataset.set_task(task)
        cil, til = {v: 0 for v in out}, {v: 0 for v in out}
        for images, target in loader:
            images, target = images.to(DEVICE, non_blocking=True), target.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=R.args.use_amp):
                feats = fwd(images).float()
            for v in out:
                output = R.sleep.logits(v, feats)[:, :(task_id + 1) * cpt]
                cil[v] += (output.argmax(dim=1) == target).sum().item()
                til[v] += (output[:, task * cpt:(task + 1) * cpt].argmax(dim=1) + task * cpt == target).sum().item()
        for v in out:
            out[v][f'class_{task}_acc'] = cil[v] / len(loader.dataset)
            out[v][f'task_{task}_acc'] = til[v] / len(loader.dataset)
    for v, r in out.items():
        r['mean_class_acc'] = sum(r[f'class_{i}_acc'] for i in range(task_id + 1)) / (task_id + 1)
        r['mean_task_acc'] = sum(r[f'task_{i}_acc'] for i in range(task_id + 1)) / (task_id + 1)
    return out


def validate(R: Run, model: nn.Module, loader: DataLoader, t: int) -> None:
    """End-of-task class-incremental accuracy on the validation split, for the training head and every sleep head."""
    if len(R.val_accum.get('mean_class_acc', [])) != t:
        return  # resumed from a checkpoint written before validation was added: the history would have holes
    for k, v in cl_evaluate(R, model, loader, t).items():
        R.val_accum.setdefault(k, []).append(v)
    if R.sleep is not None:
        for variant, res in sleep_evaluate(R, model, loader, t).items():
            for k, v in res.items():
                R.sleep_val_accum[variant].setdefault(k, []).append(v)


def train_one_task(R: Run, t: int, model: nn.Module, loader_train: DataLoader, loader_val: DataLoader, criterion, mixup_fn) -> None:
    args = R.args
    old_net = None
    if t > 0 and args.cl_method == 'reg':
        old_net = deepcopy(model).eval()  # the model after task t-1
        for p in old_net.parameters():
            p.requires_grad = False

    lr = task_lr(args, t)
    optimizer, scheduler = build_optimizer(args, model, lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp and DEVICE.type == 'cuda')
    loader_train.dataset.set_task(t)

    best_acc, best_epoch, start_epoch = -1.0, -1, 0  # official starts at 0; -1 just guarantees a saved best model
    best_path = os.path.join(R.run_dir, CKPT_BEST) if R.run_dir else None
    best_state = None  # used when checkpointing is off
    if (ep := R.resume_epoch) is not None and ep['task'] == t:
        model.load_state_dict(ep['model'])
        optimizer.load_state_dict(ep['optimizer'])
        if ep.get('scaler') is not None:
            scaler.load_state_dict(ep['scaler'])
        scheduler.step(ep['epoch'])
        set_rng_state(R, ep['rng'])
        best_acc, best_epoch, start_epoch = ep['best_acc'], ep['best_epoch'], ep['epoch'] + 1
        print(f"Task [{t + 1}/{args.num_tasks}]:: resumed after epoch {start_epoch} (best val {best_acc:.2%} at epoch {best_epoch + 1})", flush=True)
    R.resume_epoch = None
    if old_net is not None:
        method = f"Inf-SSM {args.reg_mode} lambda={args.reg_lambda:g}"
    elif R.null_space is not None and t > 0:
        method = f"Mamba-CL null-space projection eta={args.null_eta:g} on {len(R.null_space.params(model))} parameters"
    else:
        method = "no regularizer"
    print(f"Task [{t + 1}/{args.num_tasks}]:: {len(loader_train.dataset)} train images, base lr {lr:.3g}, {method}", flush=True)

    _ttimer = ttime()
    for epoch in range(start_epoch, args.epochs):
        _etimer = ttime()
        stats = train_one_epoch(R, t, epoch, model, old_net, loader_train, optimizer, criterion, mixup_fn, scaler)
        scheduler.step(epoch)
        val_acc = cl_evaluate(R, model, loader_val, t, current=True)[f'class_{t}_acc']
        improved = val_acc > best_acc
        if improved:
            best_acc, best_epoch = val_acc, epoch
            if best_path:
                atomic_save({'task': t, 'epoch': epoch, 'val_acc': val_acc, 'model': model.state_dict()}, best_path)
            else:
                best_state = deepcopy(model.state_dict())
        print(f"Task [{t + 1}/{args.num_tasks}] Epoch [{epoch + 1:>2}/{args.epochs}]:: loss={stats['loss']:.4f} reg={stats['reg_loss']:.4f} "
              f"train_acc={stats['acc']:6.2%} lr={stats['lr']:.3g} val_acc={val_acc:6.2%}{' *' if improved else ''} "
              f"time={ttime() - _etimer:.0f}s{gpu_mem_str()}", flush=True)
        if args.use_wandb:
            import wandb
            wandb.log({'task': t, 'epoch': epoch, 'train/loss': stats['loss'], 'train/reg_loss': stats['reg_loss'],
                       'train/acc': stats['acc'], 'lr': stats['lr'], 'val/acc': val_acc})
        if R.run_dir:
            atomic_save({'task': t, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'scaler': scaler.state_dict() if args.use_amp else None, 'best_acc': best_acc, 'best_epoch': best_epoch,
                         'rng': rng_state(R)}, os.path.join(R.run_dir, CKPT_EPOCH))
            if args.hf_sync_every > 0 and (epoch + 1) % args.hf_sync_every == 0 and epoch + 1 < args.epochs:
                push(R, CKPT_BEST, f"task {t + 1} best model")  # before epoch.pt, which refers to it
                push(R, CKPT_EPOCH, f"task {t + 1} epoch {epoch + 1}")

    best = torch.load(best_path, map_location='cpu', weights_only=False)['model'] if best_path else best_state
    model.load_state_dict(best)
    print(f"Task [{t + 1}/{args.num_tasks}]:: loaded best model from epoch {best_epoch + 1} (val {best_acc:.2%}); "
          f"training time {(ttime() - _ttimer) / 60:.1f} min", flush=True)


def main():
    args = get_args()
    R = Run()
    R.args = args
    R.accum = {}
    R.sleep_accum = {}
    R.val_accum, R.sleep_val_accum = {}, {}
    R.start_time = ttime()

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    R.g = torch.Generator()
    R.g.manual_seed(0)

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2 ** 32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    if DEVICE.type == 'cuda' and KERNEL_IMPORT_ERRORS:
        # the PyTorch reference scan is ~10x slower and needs several GB per layer: never train with it on a GPU
        raise SystemExit(f"mamba CUDA kernels unavailable: {KERNEL_IMPORT_ERRORS}")
    print(f":: run {run_name(args)}")
    print(f":: lr={args.lr:g} warmup_lr={args.warmup_lr:g} min_lr={args.min_lr:g} task_lr_scaling={args.task_lr_scaling:g} "
          f"reg_lambda={args.reg_lambda:g} batch={args.batch_size} micro_batch={args.micro_batch or args.batch_size} epochs={args.epochs} "
          f"amp={args.use_amp} grad_ckpt={args.grad_ckpt} optim={args.optim}"
          + (f" (adam, head lr x{args.head_lr_scale:g} wd 0, backbone wd {args.weight_decay:g}, multistep)" if args.optim == 'mamba_cl' else ""))
    if args.data_parallel:
        print(f":: data_parallel: batches split across {torch.cuda.device_count()} GPU(s)")

    partition_path = None
    if args.ckpt_dir:
        os.makedirs(_rd := os.path.join(args.ckpt_dir, run_name(args)), exist_ok=True)
        partition_path = os.path.join(_rd, 'partition.json')
    ds_train, ds_val, ds_test = build_cl_splits(args, R.g, partition_path)
    loader_kw = dict(num_workers=args.workers, pin_memory=True, worker_init_fn=seed_worker, generator=R.g)
    loader_train = DataLoader(ds_train, sampler=RandomSampler(ds_train), batch_size=args.batch_size, drop_last=True, **loader_kw)
    loader_val = DataLoader(ds_val, sampler=SequentialSampler(ds_val), batch_size=args.batch_size * 2, drop_last=False, **loader_kw)
    loader_test = DataLoader(ds_test, sampler=SequentialSampler(ds_test), batch_size=args.batch_size * 2, drop_last=False, **loader_kw)
    loader_val_eval = val_eval_loader(R, ds_val)

    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0:
        mixup_fn = Mixup(mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, prob=args.mixup_prob, switch_prob=args.mixup_switch_prob,
                         mode=args.mixup_mode, label_smoothing=args.smoothing, num_classes=args.nb_classes)
    criterion = SoftTargetCrossEntropy()

    model_kw = dict(num_classes=args.nb_classes, drop_path_rate=args.drop_path, img_size=args.input_size, grad_ckpt=args.grad_ckpt,
                    **({'depth': args.depth} if args.depth else {}))
    ckpt_path = resolve_checkpoint(args)
    assert ckpt_path is not None or args.full_run, "--finetune none starts from random weights, which needs --full_run"
    if uses_null_space(args):
        model = mamba_cl.build_model(args.model, ckpt_path, **model_kw)  # Mamba-CL's Vim: only its parameters + head train
    else:
        model = MODELS[args.model](**model_kw)
        if ckpt_path is not None:
            load_finetune(model, ckpt_path)
    model.to(DEVICE)
    if uses_null_space(args):
        R.null_space = mamba_cl.NullSpace(model, args.null_eta)
        print(f":: {args.cl_method}: {len(R.null_space.side)} null-space parameters, eta={args.null_eta:g}")
    if args.sleep:
        R.sleep = build_sleep(args, model)
        R.sleep_accum = {v: {} for v in R.sleep.variants}
        R.sleep_val_accum = {v: {} for v in R.sleep.variants}
        print(f":: sleep: variants {list(R.sleep.variants)}, rank {args.sleep_rank}, {args.sleep_samples} samples/class, "
              f"{args.sleep_steps} head steps at lr {args.sleep_lr:g}")
    print(f":: {args.model}: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trainable params "
          f"of {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    tasks_done = setup_checkpointing(R, model)
    if tasks_done == args.num_tasks:
        print(f":: all {tasks_done} tasks already done; results in {R.run_dir}/{RESULTS}")
    if args.use_wandb:
        init_wandb(R)

    last = min(args.num_tasks, args.max_tasks) if args.max_tasks > 0 else args.num_tasks
    for t in range(tasks_done, last):
        old_feats = None
        if R.sleep is not None and any(v.startswith(('class_lowrank_sdc', 'class_lowrank_ldc')) for v in R.sleep.variants) and t > 0:
            # before training task t the model is the end-of-task-(t-1) one, also after a mid-task resume
            # (setup_checkpointing loads task_end.pt; the epoch state is only loaded inside train_one_task)
            old_feats, _ = task_features(R, model, loader_train.dataset, t)
        if t > 0 or args.full_run:
            train_one_task(R, t, model, loader_train, loader_val, criterion, mixup_fn)
        if R.sleep is not None:
            run_sleep(R, t, model, loader_train.dataset, old_feats)
        result = cl_evaluate(R, model, loader_test, t)
        for k, v in result.items():
            R.accum.setdefault(k, []).append(v)
        if R.sleep is not None:
            for variant, res in sleep_evaluate(R, model, loader_test, t).items():
                for k, v in res.items():
                    R.sleep_accum[variant].setdefault(k, []).append(v)
        validate(R, model, loader_val_eval, t)
        if args.num_tasks == 1:
            R.joint = joint_accuracy(R, model, loader_test)
        print(f"Task [{t + 1}/{args.num_tasks}]:: test " + " ".join(f"T{i + 1}={result[f'class_{i}_acc']:.2%}" for i in range(t + 1)), flush=True)
        write_results(R, t)
        if R.null_space is not None and t + 1 < args.num_tasks:
            _ntimer = ttime()
            loader_train.dataset.set_task(t)
            R.null_space.collect(model, mamba_cl.eval_view(loader_train.dataset, build_transform(False, args)), args.batch_size * 2,
                                 args.workers, DEVICE, args.progress_interval)
            dims = sorted(R.null_space.null_dims.values())
            print(f"Task [{t + 1}/{args.num_tasks}]:: null-space update took {ttime() - _ntimer:.0f}s "
                  f"(null-space dims: min {dims[0]}, median {dims[len(dims) // 2]}, max {dims[-1]})", flush=True)
        save_task_checkpoint(R, model, t)

    if args.use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
