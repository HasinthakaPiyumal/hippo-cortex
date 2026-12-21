"""Class-statistics baselines next to the sleep heads, with no training of the backbone (Paper 1, issues A3 / A5 / A6 / A7).

    python posthoc_baselines.py {frozen|final} [--probe_steps N] [--extra_sleeps 1 4 9] <train_eval.py arguments>

frozen  The ImageNet Vim-small backbone, never trained ("Vim-fixed", as the "Mamba-fixed" baseline of Mamba-CL). Same
        task split as the runs; after each task, with the statistics of every class seen so far:
          awake          a linear head trained on the current task only (logits of its classes), rows kept for the
                         later tasks: what a frozen backbone gives without replay. A probe on cached features (eval
                         transform, no augmentation, --probe_steps Adam steps), not the runs' 40-epoch recipe
          ncm / ncm_cos  nearest class mean, Euclidean / cosine
          fecam          FeCAM's Mahalanobis classifier (Goswami et al., NeurIPS 2023), our implementation: each class's
                         covariance shrunk (gamma1 = gamma2 = 1) and normalised to a correlation matrix, distances
                         between L2-normalised features and means. No Tukey transform: Vim features are signed. Full
                         d x d covariance per class
          fecam_lowrank  the same with the covariance of the rank-k trace (the memory of the sleep traces)
          sleep          the class_lowrank sleep head (HippoCortex's sleep; a frozen backbone has no drift)
        AA / AIA / FM / TIL as in the runs, on test and on the validation split. Needs --finetune vim_small_in1k.
final   A finished --sleep run with the class_lowrank and class_lowrank_ldc heads (same arguments as the run; its
        task_end.pt is pulled from --hf_repo if it is not on disk). On the final backbone's features:
          ncm / ncm_cos / fecam   with the run's stale traces (class_lowrank) and with its drift-mapped ones
                                  (class_lowrank_ldc)
          plain / stale / ldc     the run's stored heads: must reproduce its results.json (test and val AA)
          extra sleeps            N more sleeps at the end (default 1, 4, 9: 2x, 5x, 10x the steps of the last one) of
                                  the stale head on its traces, the LDC head on its traces, and the LDC head on
                                  width-restored traces (mapped means; each old class's covariance scaled back to the
                                  width of its stale trace). Copies: the stored heads are not changed
          memory                  bytes of the sleep traces and of the Mamba-CL null-space state in the checkpoint
        Final accuracies only (the earlier backbones are not kept), on test and validation.

Writes posthoc_<mode>.json (frozen: <ckpt_dir>/frozen_<dataset>_t<tasks>_seed_<seed>/, final: next to the run's
checkpoints, also pushed to --hf_repo) and, with --use_wandb, a W&B run "posthoc_<mode>_<name>".
"""
import argparse
import copy
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F
from torch import nn, Tensor

import mamba_cl
import train_eval
from cl_datasets import build_cl_splits, build_transform
from mamba_vim import MODELS
from train_eval import DEVICE, Run, build_sleep, features, run_name, task_features, uses_null_space

STALE, MAPPED = "class_lowrank", "class_lowrank_ldc"


def parse() -> tuple[argparse.Namespace, argparse.Namespace]:
    """This script's own options; everything else goes to train_eval.get_args()."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    p.add_argument('mode', choices=('frozen', 'final'))
    p.add_argument('--probe_steps', type=int, default=1000, help='frozen: Adam steps (batch 256, lr 1e-3) of the awake head per task')
    p.add_argument('--extra_sleeps', type=int, nargs='+', default=[1, 4, 9], help='final: report after this many more sleeps')
    own, rest = p.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    return own, train_eval.get_args()


# ---------------------------------------------------------------- classifiers on class statistics

def fecam_precision(cov: Tensor, g1: float = 1.0, g2: float = 1.0) -> Tensor:
    """FeCAM: shrink the covariance (gamma1 x mean diagonal on the diagonal, gamma2 x mean off-diagonal off it),
    normalise it to a correlation matrix, and invert it."""
    cov = cov.double()
    d = cov.shape[0]
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    diag_mean = cov.diagonal().mean()
    off_mean = (cov.sum() - cov.diagonal().sum()) / (d * d - d)
    s = cov + g1 * diag_mean * eye + g2 * off_mean * (1 - eye)
    sd = s.diagonal().clamp_min(1e-12).sqrt()
    return torch.linalg.pinv(s / torch.outer(sd, sd)).float()


class GaussClassifiers:
    """Means and FeCAM precisions of the classes seen so far; logits = minus a distance."""

    def __init__(self, n_classes: int, dim: int) -> None:
        self.means = torch.zeros(n_classes, dim, device=DEVICE)
        self.prec: dict[str, Tensor] = {}  # name -> (n_classes, d, d)

    def set_class(self, c: int, mu: Tensor, covs: dict[str, Tensor]) -> None:
        self.means[c] = mu.to(DEVICE).float()
        for name, cov in covs.items():
            if name not in self.prec:
                self.prec[name] = torch.zeros(len(self.means), *cov.shape, device=DEVICE)
            self.prec[name][c] = fecam_precision(cov.to(DEVICE))

    @torch.no_grad()
    def logits(self, method: str, x: Tensor, hi: int) -> Tensor:
        x, mu = x.to(DEVICE).float(), self.means[:hi]
        if method == "ncm":
            return -torch.cdist(x, mu)
        if method == "ncm_cos":
            return F.normalize(x, dim=1) @ F.normalize(mu, dim=1).T
        x, mu, prec = F.normalize(x, dim=1), F.normalize(mu, dim=1), self.prec[method]
        out = torch.empty(len(x), hi, device=DEVICE)
        for c in range(hi):
            z = x - mu[c]
            out[:, c] = -((z @ prec[c]) * z).sum(1)
        return out


def population_cov(x: Tensor) -> Tensor:
    x = x.double()
    xc = x - x.mean(0)
    return (xc.T @ xc / len(x)).float()  # as LowRankStats.update


# ---------------------------------------------------------------- evaluation helpers

@torch.no_grad()
def accuracies(logits: Tensor, labels: Tensor, cpt: int, n_tasks: int) -> tuple[list[float], list[float]]:
    """Class-incremental and task-incremental accuracy per task 0..n_tasks-1 (logits over the seen classes)."""
    labels = labels.to(logits.device)
    tasks = labels // cpt
    pred = logits.argmax(1)
    within = logits.view(len(logits), n_tasks, cpt)[torch.arange(len(logits), device=logits.device), tasks].argmax(1) + tasks * cpt
    cil = [(pred[tasks == i] == labels[tasks == i]).float().mean().item() for i in range(n_tasks)]
    til = [(within[tasks == i] == labels[tasks == i]).float().mean().item() for i in range(n_tasks)]
    return cil, til


def add_task(accum: dict, cil: list[float], til: list[float]) -> None:
    """Append one task's results in the harness's accum layout (so train_eval.summary gives AA / AIA / FM / TIL)."""
    for i, (a, b) in enumerate(zip(cil, til)):
        accum.setdefault(f'class_{i}_acc', []).append(a)
        accum.setdefault(f'task_{i}_acc', []).append(b)
    accum.setdefault('mean_class_acc', []).append(statistics.mean(cil))
    accum.setdefault('mean_task_acc', []).append(statistics.mean(til))


def split_features(R: Run, model: nn.Module, ds, n_tasks: int) -> tuple[Tensor, Tensor]:
    xs, ys = [], []
    for t in range(n_tasks):
        ds.set_task(t)
        x, y = features(R, model, ds)
        xs.append(x)
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def eval_splits(R: Run, model: nn.Module, ds_val, ds_test) -> dict[str, tuple[Tensor, Tensor]]:
    """Test features, and validation features with the eval transform (the CIFAR val split carries the train one)."""
    n = R.args.num_tasks
    return {"test": split_features(R, model, ds_test, n),
            "val": split_features(R, model, mamba_cl.eval_view(ds_val, build_transform(False, R.args)), n)}


# ---------------------------------------------------------------- frozen backbone

def train_probe(x: Tensor, y: Tensor, lo: int, hi: int, steps: int, g: torch.Generator) -> nn.Linear:
    """A linear head on one task's features, CE over that task's classes only (the awake head of a frozen backbone)."""
    probe = nn.Linear(x.shape[1], hi - lo).to(DEVICE)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(x), (min(256, len(x)),), generator=g).to(DEVICE)
        loss = F.cross_entropy(probe(x[idx]), y[idx] - lo)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return probe


FROZEN_METHODS = ("awake", "ncm", "ncm_cos", "fecam", "fecam_lowrank", "sleep")


def run_frozen(R: Run, model: nn.Module, train_parts: list[tuple[Tensor, Tensor]],
               evals: dict[str, tuple[Tensor, Tensor]], probe_steps: int) -> dict:
    """Class-incremental over the tasks of train_parts (per-task train features) with a backbone that never changes."""
    args = R.args
    cpt, n_cls, dim = args.n_classes_per_task, args.nb_classes, train_parts[0][0].shape[1]
    sleep = build_sleep(argparse.Namespace(**{**vars(args), 'sleep_variants': [STALE]}), model)
    awake = nn.Linear(dim, n_cls).to(DEVICE)
    nn.init.zeros_(awake.weight)
    nn.init.zeros_(awake.bias)
    gauss = GaussClassifiers(n_cls, dim)
    g = torch.Generator().manual_seed(args.seed)
    accum = {split: {m: {} for m in FROZEN_METHODS} for split in evals}
    for t, (x, y) in enumerate(train_parts):
        x, y = x.to(DEVICE).float(), y.to(DEVICE).long()
        lo, hi = t * cpt, (t + 1) * cpt
        probe = train_probe(x, y, lo, hi, probe_steps, g)
        with torch.no_grad():
            awake.weight[lo:hi] = probe.weight
            awake.bias[lo:hi] = probe.bias
        sleep.sleep(x, y, awake, lo, hi)  # copies the awake rows of this task, then replays every seen class
        for c in range(lo, hi):
            xc = x[y == c]
            gauss.set_class(c, xc.mean(0), {"fecam": population_cov(xc), "fecam_lowrank": sleep.lowrank.covariance(c)})
        for split, (fx, fy) in evals.items():
            m = fy < hi
            fx, fy = fx[m].to(DEVICE).float(), fy[m]
            heads = {"awake": lambda z: awake(z)[:, :hi], "sleep": lambda z: sleep.logits(STALE, z)[:, :hi]}
            for name in FROZEN_METHODS:
                with torch.no_grad():
                    logits = heads[name](fx) if name in heads else gauss.logits(name, fx, hi)
                add_task(accum[split][name], *accuracies(logits, fy, cpt, t + 1))
        print(f"Task [{t + 1}/{len(train_parts)}]:: test AA " + " ".join(
            f"{m}={accum['test'][m]['mean_class_acc'][-1]:.2%}" for m in FROZEN_METHODS), flush=True)
    last = len(train_parts) - 1
    per_class = sleep.lowrank.memory_bytes() / n_cls
    return {"mode": "frozen", "dataset": args.dataset, "num_tasks": args.num_tasks, "seed": args.seed,
            "memory_bytes_per_class": {"awake": 0, "ncm": 4 * dim, "ncm_cos": 4 * dim, "fecam": 4 * (dim + dim * dim),
                                       "fecam_lowrank": per_class, "sleep": per_class},
            **{split: {m: train_eval.summary(R, last, acc) for m, acc in accum[split].items()} for split in evals}}


# ---------------------------------------------------------------- final checkpoint of a finished run

def width_restored(stale, mapped, classes: list[int]):
    """The mapped traces, with each listed class's covariance scaled to the trace width of its stale trace."""
    wr = copy.deepcopy(mapped)
    for c in classes:
        _, _, lam_s, res_s = stale.store[c]
        mu, _, lam_m, res_m = mapped.store[c]
        scale = (lam_s.sum() + res_s.sum()) / (lam_m.sum() + res_m.sum()).clamp_min(1e-12)
        wr.move(c, mu, scale.item())
    return wr


def extra_sleep_heads(sleep, head: nn.Linear, store, rounds: list[int], n_cls: int, g_state: Tensor) -> dict[int, nn.Linear]:
    """More sleeps of a copy of head on generated features of store (fresh samples each sleep, as the run does)."""
    sleep.g.set_state(g_state)  # every chain draws the same random numbers
    h, out = copy.deepcopy(head), {}
    for r in range(1, max(rounds) + 1):
        xs, ys = [], []
        for c in sleep.seen:
            xs.append(store.sample(c, sleep.samples_per_class, sleep.g))
            ys.append(torch.full((sleep.samples_per_class,), c, dtype=torch.long, device=sleep.device))
        sleep._train_head(h, torch.cat(xs), torch.cat(ys), n_cls)
        if r in rounds:
            out[r] = copy.deepcopy(h)
    return out


def final_acc(logits: Tensor, labels: Tensor, cpt: int, n_tasks: int) -> dict:
    cil, til = accuracies(logits, labels, cpt, n_tasks)
    return {"AA": statistics.mean(cil), "TIL": statistics.mean(til), "per_task": cil}


def run_final(R: Run, model: nn.Module, evals: dict[str, tuple[Tensor, Tensor]], extra_sleeps: list[int]) -> dict:
    args, sleep = R.args, R.sleep
    cpt, n_cls, n_tasks = args.n_classes_per_task, args.nb_classes, args.num_tasks
    stores = {"stale": sleep.lowrank, "mapped": sleep.ldc[MAPPED]}
    gauss = {}
    for name, st in stores.items():
        gauss[name] = GaussClassifiers(n_cls, model.head.in_features)
        for c in range(n_cls):
            gauss[name].set_class(c, st.store[c][0], {"fecam": st.covariance(c)})
    old = list(range((n_tasks - 1) * cpt))
    heads = {"plain": model.head.to(DEVICE), "stale": sleep.heads[STALE], "ldc": sleep.heads[MAPPED]}
    g_state = sleep.g.get_state()
    for name, h, st in (("stale", sleep.heads[STALE], stores["stale"]), ("ldc", sleep.heads[MAPPED], stores["mapped"]),
                        ("ldc_width", sleep.heads[MAPPED], width_restored(stores["stale"], stores["mapped"], old))):
        for r, hr in extra_sleep_heads(sleep, h, st, extra_sleeps, n_cls, g_state).items():
            heads[f"{name}_x{r + 1}"] = hr
    out = {"mode": "final", "run_name": run_name(args), "dataset": args.dataset, "seed": args.seed,
           "run_AA": {"plain": R.accum['mean_class_acc'][-1],
                      "stale": R.sleep_accum[STALE]['mean_class_acc'][-1], "ldc": R.sleep_accum[MAPPED]['mean_class_acc'][-1]},
           # older checkpoints have no validation results
           "run_val_AA": {k: acc['mean_class_acc'][-1] for k, acc in (("plain", R.val_accum),
                          ("stale", R.sleep_val_accum.get(STALE, {})), ("ldc", R.sleep_val_accum.get(MAPPED, {})))
                          if len(acc.get('mean_class_acc', [])) == n_tasks},
           "memory_bytes": {"traces": sleep.memory_bytes(),
                            "null_space": sum(c.numel() * c.element_size() for c in R.null_space.cov.values())
                            if R.null_space is not None else 0,
                            "backbone": sum(p.numel() * p.element_size() for p in model.parameters())}}
    for split, (fx, fy) in evals.items():
        fx = fx.to(DEVICE).float()
        res = {}
        with torch.no_grad():
            for name, h in heads.items():
                res[name] = final_acc(h(fx), fy, cpt, n_tasks)
            for st_name, gc in gauss.items():
                for m in ("ncm", "ncm_cos", "fecam"):
                    res[f"{m}_{st_name}"] = final_acc(gc.logits(m, fx, n_cls), fy, cpt, n_tasks)
        out[split] = res
    return out


# ---------------------------------------------------------------- report / main

def report(res: dict) -> None:
    name = res.get("run_name") or f"frozen {res['dataset']} {res['num_tasks']} tasks"
    print(f":: {name}\n{'method':<16} {'test AA':>8} {'val AA':>8} {'TIL':>8} {'first':>8} {'newest':>8}"
          + ("" if res["mode"] == "final" else f" {'AIA':>8} {'FM':>8} {'bytes/class':>12}"))
    for m, r in res["test"].items():
        per_task = r["per_task"] if res["mode"] == "final" else r["acc_matrix"][-1]
        line = f"{m:<16} {r['AA']:>8.2%} {res['val'][m]['AA']:>8.2%} {r['TIL']:>8.2%} {per_task[0]:>8.2%} {per_task[-1]:>8.2%}"
        if res["mode"] == "frozen":
            line += f" {r['AIA']:>8.2%} {r['FM']:>8.2%} {res['memory_bytes_per_class'][m]:>12,.0f}"
        print(line)
    if res["mode"] == "final":
        for split, key in (("test", "run_AA"), ("val", "run_val_AA")):
            for k, v in res[key].items():
                print(f":: check, stored {k} head, {split}: AA {res[split][k]['AA']:.2%} here, {v:.2%} in the run (should match)")
        mem = res["memory_bytes"]
        print(f":: memory (MB): stale trace {mem['traces'][STALE] / 2 ** 20:.2f}, LDC trace {mem['traces'][MAPPED] / 2 ** 20:.2f}, "
              f"null-space state {mem['null_space'] / 2 ** 20:.1f}, backbone {mem['backbone'] / 2 ** 20:.1f}")


def flat(res: dict) -> dict:
    out = {}
    for split in ("test", "val"):
        for m, r in res[split].items():
            out[f"{split}/{m}/AA"] = r["AA"]
            out[f"{split}/{m}/TIL"] = r["TIL"]
            for k in ("AIA", "FM"):
                if k in r:
                    out[f"{split}/{m}/{k}"] = r[k]
            per_task = r.get("per_task") or r["acc_matrix"][-1]
            out.update({f"{split}/{m}/task_{i + 1}": a for i, a in enumerate(per_task)})
    return out


def main() -> None:
    own, args = parse()
    R = Run()
    R.args, R.accum, R.sleep_accum, R.start_time = args, {}, {}, 0.0
    R.g = torch.Generator().manual_seed(0)
    ds_train, ds_val, ds_test = build_cl_splits(args, R.g)  # the same fixed split as the runs
    kw = dict(num_classes=args.nb_classes, drop_path_rate=0.0, img_size=args.input_size,
              **({'depth': args.depth} if args.depth else {}))  # as train_eval.main (--depth: smoke runs)
    if own.mode == "frozen":
        assert args.finetune == "vim_small_in1k", "the frozen baseline is the ImageNet Vim-small backbone: --finetune vim_small_in1k"
        model = mamba_cl.build_model(args.model, train_eval.resolve_checkpoint(args), **kw).to(DEVICE).eval()
        out_dir = os.path.join(args.ckpt_dir or ".", f"frozen_{args.dataset}_t{args.num_tasks}_seed_{args.seed}")
        os.makedirs(out_dir, exist_ok=True)
        cache = os.path.join(out_dir, "features.pt")  # the backbone never changes: a rerun only redoes the heads
        if os.path.exists(cache):
            feats = torch.load(cache, map_location="cpu")
        else:
            feats = {"train": [tuple(z.cpu() for z in task_features(R, model, ds_train, t)) for t in range(args.num_tasks)],
                     **{k: tuple(z.cpu() for z in v) for k, v in eval_splits(R, model, ds_val, ds_test).items()}}
            torch.save(feats, cache)
        res = run_frozen(R, model, feats["train"], {"test": feats["test"], "val": feats["val"]}, own.probe_steps)
        name = f"frozen_{args.dataset}_t{args.num_tasks}_seed_{args.seed}"
    else:
        assert args.sleep and {STALE, MAPPED} <= set(args.sleep_variants), f"needs a --sleep run with the {STALE} and {MAPPED} heads"
        model = (mamba_cl.build_model(args.model, None, **kw) if uses_null_space(args) else MODELS[args.model](**kw)).to(DEVICE)
        if uses_null_space(args):
            R.null_space = mamba_cl.NullSpace(model, args.null_eta)
        R.sleep = build_sleep(args, model)
        done = train_eval.setup_checkpointing(R, model)
        assert done == args.num_tasks, f"{run_name(args)}: checkpoint has {done}/{args.num_tasks} tasks; a finished run is needed"
        res = run_final(R, model, eval_splits(R, model, ds_val, ds_test), own.extra_sleeps)
        out_dir, name = R.run_dir, run_name(args)
    report(res)
    fn = f"posthoc_{own.mode}.json"
    with open(os.path.join(out_dir, fn), "w") as f:
        json.dump(res, f, indent=1)
    if own.mode == "final":
        train_eval.push(R, fn, "post-hoc baselines")
    if args.use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=f"posthoc_{own.mode}_{name}", config={**vars(args), **vars(own)},
                   job_type="baseline")
        wandb.summary.update(flat(res))
        wandb.finish()


if __name__ == "__main__":
    main()
