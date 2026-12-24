"""
Sleep-phase head experiment on frozen Vim-small features (CPU, minutes).

Usage:
    python scripts/sleep_head_experiment.py --feats out/vim_feats
    python scripts/sleep_head_experiment.py --feats out/vim_feats --samples-per-class 500 --sleep-steps 400

What it simulates
-----------------
The class-incremental protocol of the baselines, on the HEAD only: 10 tasks x 10 classes, one shared
100-way linear head, features from the frozen task-0 Vim-small (scripts/extract_vim_feats.py). The
backbone does not change here, so this isolates exactly what the sleep phase is meant to fix: the
shared head favouring the newest classes (Mamba-CL: TIL ~95% but CIL ~52%).

For each task t:
  1. Awake: train the head rows of task t on the task's real train features, with the CE over the
     task's own logits only (as train_eval.py: outputs[:, pc:ac]). Old rows get no gradient.
  2. Copy the new rows into every variant head.
  3. Sleep (per variant): replay features of every class seen so far and train the head rows of
     all seen classes with the CE over all seen logits. No real feature of an old task is used,
     except by "oracle".
  4. Evaluate every head class-incrementally on the real test features of tasks 0..t.

Variants (one head each, same awake training):
  none            no sleep (= the Mamba-CL head)
  class_gauss     per-class (mu, sigma^2) -> Gaussian samples, labelled by their class
  class_lowrank   per-class mean + the top --rank principal directions of the class covariance (and a
                  diagonal for the rest) -> Gaussian samples: rank x d more numbers per class
  class_cvae      per-class (mu, sigma^2) -> SWRGenerator conditioned on the class (HippoCortex);
                  the CVAE is fine-tuned each sleep on the new classes' real features plus its own
                  replay of the old classes (deep generative replay, as consolidate()).
                  SWRGenerator.sample: a rough draw from (mu, sigma^2) passed through encoder + decoder
  class_cvae_prior  the same CVAE, sampled the standard CVAE way: z ~ N(0, I) through the decoder with
                  the class embedding (the stats are then used only for the replay during fine-tuning)
  task_cvae       per-task (mu, sigma^2) -> SWRGenerator conditioned on the task (the original design);
                  samples have no class, so they are labelled by the head's own argmax within that
                  task's classes (its task-incremental prediction)
  oracle          the real train features of all seen classes (a feature replay buffer: upper bound)

Writes <feats>/sleep_head_experiment.json and prints AA / AIA / FM / TIL per variant.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hippocortex.cl.sleep import LowRankStats  # noqa: E402
from hippocortex.cl.stats_buffer import StatsBuffer  # noqa: E402
from hippocortex.models.swr_generator import SWRGenerator  # noqa: E402

VARIANTS = ("none", "class_gauss", "class_lowrank", "class_cvae", "class_cvae_prior", "task_cvae", "oracle")


def load(feats_dir: Path) -> tuple[dict, dict]:
    out = []
    for split in ("train", "test"):
        d = torch.load(feats_dir / f"{split}.pt", weights_only=True)
        out.append({"x": d["feats"].float(), "y": d["labels"].long()})
    return out[0], out[1]


def hold_out(train: dict, fraction: float, seed: int) -> tuple[dict, dict]:
    """Split off the same fraction of every class of the training features, to choose settings without the test set."""
    g = torch.Generator().manual_seed(1234 + seed)
    keep = torch.ones(len(train["y"]), dtype=torch.bool)
    for c in train["y"].unique().tolist():
        idx = (train["y"] == c).nonzero().squeeze(1)
        keep[idx[torch.randperm(len(idx), generator=g)[:int(len(idx) * fraction)]]] = False
    return {k: v[keep] for k, v in train.items()}, {k: v[~keep] for k, v in train.items()}


def train_rows(head: nn.Linear, x: torch.Tensor, y: torch.Tensor, lo: int, hi: int, *, epochs: int,
               steps: int | None, lr: float, batch: int, gen: torch.Generator) -> None:
    """CE over logits[:, lo:hi] with labels y - lo; only rows lo:hi of the head get a gradient."""
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    n = len(x)
    total = steps if steps is not None else epochs * max(1, n // batch)
    for s in range(total):
        idx = torch.randint(0, n, (min(batch, n),), generator=gen)
        logits = head(x[idx])[:, lo:hi]
        loss = F.cross_entropy(logits, y[idx] - lo)
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def evaluate(head: nn.Linear, test: dict, t: int, per_task: int) -> tuple[list[float], list[float]]:
    """Class-incremental and task-incremental accuracy of tasks 0..t."""
    hi = (t + 1) * per_task
    cil, til = [], []
    for j in range(t + 1):
        m = (test["y"] >= j * per_task) & (test["y"] < (j + 1) * per_task)
        logits = head(test["x"][m])
        y = test["y"][m]
        cil.append(float((logits[:, :hi].argmax(1) == y).float().mean()))
        lo_j = j * per_task
        til.append(float((logits[:, lo_j:lo_j + per_task].argmax(1) + lo_j == y).float().mean()))
    return cil, til


def train_cvae(gen_model: SWRGenerator, opt, x: torch.Tensor, cond: torch.Tensor, *, epochs: int,
               batch: int, beta: float, g: torch.Generator) -> float:
    gen_model.train()
    last = 0.0
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        tot, cnt = 0.0, 0
        for c in cond.unique().tolist():
            idx = perm[cond[perm] == c]
            for i in range(0, len(idx), batch):
                h = x[idx[i:i + batch]]
                recon, mu, logvar = gen_model(h, int(c))
                loss = SWRGenerator.elbo_loss(recon, h, mu, logvar, beta=beta)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(h)
                cnt += len(h)
        last = tot / max(cnt, 1)
    gen_model.eval()
    return last


@torch.no_grad()
def sample_prior(gen_model: SWRGenerator, keys: list[int], n: int, g: torch.Generator) -> dict[int, torch.Tensor]:
    """Standard CVAE sampling: z ~ N(0, I), decoded with the condition's embedding."""
    out = {}
    for k in keys:
        z = torch.randn(n, gen_model.latent_dim, generator=g)
        emb = gen_model.task_embedding(torch.full((n,), k, dtype=torch.long))
        out[k] = gen_model.decoder(torch.cat([z, emb], dim=1))
    return out


@torch.no_grad()
def sample_cvae(gen_model: SWRGenerator, buf: StatsBuffer, keys: list[int], n: int) -> dict[int, torch.Tensor]:
    return {k: gen_model.sample(k, n, buf.get_stats(k), torch.device("cpu")) for k in keys}


def run(args) -> dict:
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed)
    train, test = load(Path(args.feats))
    real_test = None
    if args.val_fraction > 0:  # every reported metric is then on the held-out training features
        real_test = test
        train, test = hold_out(train, args.val_fraction, args.seed)
    d = train["x"].shape[1]
    per_task, n_tasks = 10, 10
    n_classes = per_task * n_tasks

    torch.manual_seed(args.seed)
    awake_head = nn.Linear(d, n_classes)
    heads = {v: copy.deepcopy(awake_head) for v in args.variants}

    class_buf, task_buf = StatsBuffer(), StatsBuffer()
    lowrank = LowRankStats(args.rank)
    class_cvae = SWRGenerator(hidden_dim=d, latent_dim=args.latent_dim, n_tasks=n_classes)
    task_cvae = SWRGenerator(hidden_dim=d, latent_dim=args.latent_dim, n_tasks=n_tasks)
    opt_class = torch.optim.Adam(class_cvae.parameters(), lr=args.cvae_lr)
    opt_task = torch.optim.Adam(task_cvae.parameters(), lr=args.cvae_lr)

    acc = {v: {"cil": [], "til": []} for v in args.variants}
    t0 = time.time()
    for t in range(n_tasks):
        lo, hi = t * per_task, (t + 1) * per_task
        m = (train["y"] >= lo) & (train["y"] < hi)
        x_t, y_t = train["x"][m], train["y"][m]

        # 1. awake: current-task rows only
        train_rows(awake_head, x_t, y_t, lo, hi, epochs=args.awake_epochs, steps=None,
                   lr=args.head_lr, batch=args.batch, gen=g)

        # 2. copy the new rows into every variant head
        for h in heads.values():
            with torch.no_grad():
                h.weight[lo:hi] = awake_head.weight[lo:hi]
                h.bias[lo:hi] = awake_head.bias[lo:hi]

        # memory updates for the new task (statistics, generators)
        for c in range(lo, hi):
            class_buf.update(c, x_t[y_t == c])
            if "class_lowrank" in heads:
                lowrank.update(c, x_t[y_t == c])
        task_buf.update(t, x_t)
        if "class_cvae" in heads or "class_cvae_prior" in heads:
            old = list(range(lo))
            replay = sample_cvae(class_cvae, class_buf, old, args.cvae_replay_per_class) if old else {}
            xs = [x_t] + [replay[c] for c in old]
            cs = [y_t] + [torch.full((args.cvae_replay_per_class,), c) for c in old]
            train_cvae(class_cvae, opt_class, torch.cat(xs), torch.cat(cs), epochs=args.cvae_epochs,
                       batch=args.batch, beta=args.beta, g=g)
        if "task_cvae" in heads:
            old = list(range(t))
            replay = sample_cvae(task_cvae, task_buf, old, args.cvae_replay_per_class * per_task) if old else {}
            xs = [x_t] + [replay[k] for k in old]
            cs = [torch.full((len(x_t),), t)] + [torch.full((len(replay[k]),), k) for k in old]
            train_cvae(task_cvae, opt_task, torch.cat(xs), torch.cat(cs), epochs=args.cvae_epochs,
                       batch=args.batch, beta=args.beta, g=g)

        # 3. sleep: replay every seen class, train rows 0:hi
        n = args.samples_per_class
        for v, head in heads.items():
            if v == "none":
                continue
            if v == "class_gauss":
                xs = [class_buf.get_stats(c)[0] + class_buf.get_stats(c)[1].clamp_min(0).sqrt()
                      * torch.randn(n, d, generator=g) for c in range(hi)]
                ys = [torch.full((n,), c) for c in range(hi)]
            elif v == "class_lowrank":
                xs = [lowrank.sample(c, n, g) for c in range(hi)]
                ys = [torch.full((n,), c) for c in range(hi)]
            elif v in ("class_cvae", "class_cvae_prior"):
                s = (sample_cvae(class_cvae, class_buf, list(range(hi)), n) if v == "class_cvae"
                     else sample_prior(class_cvae, list(range(hi)), n, g))
                xs, ys = [s[c] for c in range(hi)], [torch.full((n,), c) for c in range(hi)]
            elif v == "task_cvae":
                s = sample_cvae(task_cvae, task_buf, list(range(t + 1)), n * per_task)
                xs, ys = [], []
                with torch.no_grad():
                    for k in range(t + 1):
                        k_lo = k * per_task
                        pseudo = head(s[k])[:, k_lo:k_lo + per_task].argmax(1) + k_lo
                        xs.append(s[k])
                        ys.append(pseudo)
            else:  # oracle: real features of every seen class
                mm = train["y"] < hi
                xs, ys = [train["x"][mm]], [train["y"][mm]]
            train_rows(head, torch.cat(xs), torch.cat(ys), 0, hi, epochs=0, steps=args.sleep_steps,
                       lr=args.sleep_lr, batch=args.batch, gen=g)

        # 4. evaluate
        for v, head in heads.items():
            cil, til = evaluate(head, test, t, per_task)
            acc[v]["cil"].append(cil)
            acc[v]["til"].append(til)
        line = " ".join(f"{v}={np.mean(acc[v]['cil'][-1]):.3f}" for v in heads)
        print(f"task {t}: CIL {line}  ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    for v in heads:
        rows = acc[v]["cil"]
        aa = float(np.mean(rows[-1]))
        aia = float(np.mean([np.mean(r) for r in rows]))
        fm = float(np.mean([max(rows[i][j] for i in range(j, n_tasks - 1)) - rows[-1][j]
                            for j in range(n_tasks - 1)]))
        til = float(np.mean(acc[v]["til"][-1]))
        summary[v] = {"AA": aa, "AIA": aia, "FM": fm, "TIL": til}
        if real_test is not None:
            summary[v]["test_AA"] = float(np.mean(evaluate(heads[v], real_test, n_tasks - 1, per_task)[0]))
    memory = {
        "class_stats_bytes": class_buf.memory_bytes(),
        "task_stats_bytes": task_buf.memory_bytes(),
        "lowrank_stats_bytes": lowrank.memory_bytes(),
        "cvae_params": sum(p.numel() for p in class_cvae.parameters()),
        "oracle_feature_bytes": int((train["y"] < n_classes).sum()) * d * 2,  # float16 features
    }
    return {"summary": summary, "acc": acc, "memory": memory, "settings": vars(args),
            "seconds": time.time() - t0}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", default="out/vim_feats")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--awake-epochs", type=int, default=5)
    ap.add_argument("--head-lr", type=float, default=1e-2, help="awake head lr (2e-4 x 50, as Mamba-CL)")
    ap.add_argument("--samples-per-class", type=int, default=200)
    ap.add_argument("--sleep-steps", type=int, default=200)
    ap.add_argument("--sleep-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16, help="principal directions per class (class_lowrank)")
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--cvae-epochs", type=int, default=10)
    ap.add_argument("--cvae-lr", type=float, default=3e-4)
    ap.add_argument("--cvae-replay-per-class", type=int, default=100)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.0,
                    help="hold out this part of each class's training features and report the metrics on it")
    ap.add_argument("--out", default=None, help="default: <feats>/sleep_head_experiment.json")
    args = ap.parse_args(argv)

    result = run(args)
    out = Path(args.out) if args.out else Path(args.feats) / "sleep_head_experiment.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{'variant':<12} {'AA':>7} {'AIA':>7} {'FM':>7} {'TIL':>7}")
    for v, s in result["summary"].items():
        print(f"{v:<12} {s['AA']:>7.2%} {s['AIA']:>7.2%} {s['FM']:>7.2%} {s['TIL']:>7.2%}")
    mem = result["memory"]
    print(f"\nmemory: class stats {mem['class_stats_bytes'] / 1024:.0f} KB, low-rank stats "
          f"{mem['lowrank_stats_bytes'] / 2**20:.2f} MB, task stats "
          f"{mem['task_stats_bytes'] / 1024:.0f} KB, CVAE {mem['cvae_params'] / 1e6:.2f}M params, "
          f"oracle feature buffer {mem['oracle_feature_bytes'] / 2**20:.1f} MB; {result['seconds']:.0f}s")
    return result


if __name__ == "__main__":
    main()
