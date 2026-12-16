"""Stored class traces against the final backbone of a finished --cl_method hippocortex run. No training of the backbone.

Pass the same arguments as the run (train_eval.py's parser); its task_end.pt is pulled from --hf_repo if it is not on disk.

1. Traces: for every class, the trace tr(C) of the real training features under the final backbone ("true"), of the
   never-moved trace ("stale", class_lowrank) and of the drift-mapped trace ("mapped", class_lowrank_ldc), and the
   distance of each stored mean to the true mean. Every training image of the class is used (eval transform).
   The last task's traces were taken with this very backbone, so there stale = mapped = true: a check of the pipeline.
2. How much is left at the end: the stored class_lowrank_ldc head gets one more sleep (same steps and LR), once on its
   own traces ("ldc_again", the control for the extra steps) and once on the real current features ("oracle_current").
   ldc (no extra sleep) must reproduce the AA in the run's results.json.

Writes trace_diag.json next to the run's checkpoints and, with --use_wandb, a separate W&B run "trace_diag_<run name>"
(the training run's own W&B history is not touched).
"""
import copy
import json
import os
import statistics

import torch

import mamba_cl
import train_eval
from train_eval import DEVICE, Run, build_cl_splits, build_sleep, features, get_args, run_name, task_features

STALE, MAPPED = "class_lowrank", "class_lowrank_ldc"
OUT = "trace_diag.json"


def trace_rows(sleep, feats: torch.Tensor, labels: torch.Tensor, n_per_task: int) -> list[dict]:
    """One row per class present in labels: tr(C) and mean distance of the stored traces, against the real features."""
    rows = []
    for c in sorted(labels.unique().tolist()):
        x = feats[labels == c].double()
        mu = x.mean(0)
        true = (x - mu).pow(2).sum(1).mean().item()  # population covariance, as LowRankStats.update
        row = {"class": c, "task": c // n_per_task + 1, "n": len(x), "true": true}
        for name, st in (("stale", sleep.lowrank), ("mapped", sleep.ldc[MAPPED])):
            m, _, lam, resid = st.store[c]
            row[name] = (lam.sum() + resid.sum()).item()
            row[f"{name}_mean_dist"] = (m.double() - mu).norm().item()
        row["ratio"] = true / max(row["mapped"], 1e-12)
        rows.append(row)
    return rows


def extra_sleep_heads(sleep, feats: torch.Tensor, labels: torch.Tensor, hi: int) -> dict[str, torch.nn.Linear]:
    heads = {"ldc": sleep.heads[MAPPED]}
    for name, (x, y) in (("ldc_again", sleep.replay(MAPPED)), ("oracle_current", (feats.float(), labels.long()))):
        heads[name] = copy.deepcopy(sleep.heads[MAPPED])
        sleep._train_head(heads[name], x, y, hi)
    return heads


@torch.no_grad()
def task_accuracies(heads: dict, feats: torch.Tensor, labels: torch.Tensor, n_per_task: int) -> dict[str, list[float]]:
    tasks = labels // n_per_task
    out = {}
    for name, h in heads.items():
        ok = (h(feats.float()).argmax(1) == labels).float()
        out[name] = [ok[tasks == t].mean().item() for t in sorted(tasks.unique().tolist())]
    return out


def diagnose(R: Run, model, ds_train, ds_test) -> dict:
    args, cpt = R.args, R.args.n_classes_per_task
    parts = [task_features(R, model, ds_train, t) for t in range(args.num_tasks)]
    feats, labels = torch.cat([f for f, _ in parts]), torch.cat([y for _, y in parts])
    rows = trace_rows(R.sleep, feats, labels, cpt)
    test = []
    for t in range(args.num_tasks):
        ds_test.set_task(t)
        test.append(features(R, model, ds_test))
    acc = task_accuracies(extra_sleep_heads(R.sleep, feats, labels, args.nb_classes),
                          torch.cat([f for f, _ in test]), torch.cat([y for _, y in test]), cpt)
    return {"run_name": run_name(args), "seed": args.seed, "classes": rows,
            "final": {k: {"AA": statistics.mean(v), "per_task": v} for k, v in acc.items()},
            "run_ldc_AA": R.sleep_accum[MAPPED]["mean_class_acc"][-1]}


def report(res: dict) -> None:
    print(f":: {res['run_name']}\n{'task':>4} {'true':>8} {'stale':>8} {'mapped':>8} {'true/mapped':>12}   (median over the task's classes)")
    for t in sorted({r["task"] for r in res["classes"]}):
        rs = [r for r in res["classes"] if r["task"] == t]
        med = {k: statistics.median(r[k] for r in rs) for k in ("true", "stale", "mapped", "ratio")}
        print(f"{t:>4} {med['true']:>8.2f} {med['stale']:>8.2f} {med['mapped']:>8.2f} {med['ratio']:>11.2f}x")
    last = max(r["task"] for r in res["classes"])
    worst = max(abs(r[k] / r["true"] - 1) for r in res["classes"] if r["task"] == last for k in ("stale", "mapped"))
    print(f":: check, last task: stored vs recomputed trace differ by at most {worst:.2%} (should be about 0)")
    print(f":: check, LDC head: AA {res['final']['ldc']['AA']:.2%} here, {res['run_ldc_AA']:.2%} in the run (should match)")
    for k in ("ldc_again", "oracle_current"):
        print(f":: one more sleep, {k:<14}: AA {res['final'][k]['AA']:.2%} | newest task {res['final'][k]['per_task'][-1]:.2%}")


def log_wandb(args, res: dict) -> None:
    import wandb
    wandb.init(project=args.wandb_project, name=f"trace_diag_{res['run_name']}", config=vars(args), job_type="diagnostic")
    for r in res["classes"]:
        wandb.log({f"trace/{k}": v for k, v in r.items()})
    wandb.summary.update({**{f"final/{k}/AA": v["AA"] for k, v in res["final"].items()},
                          **{f"final/{k}/task_{i + 1}": a for k, v in res["final"].items() for i, a in enumerate(v["per_task"])},
                          "final/run_ldc_AA": res["run_ldc_AA"]})
    wandb.finish()


def main() -> None:
    args = get_args()
    assert {STALE, MAPPED} <= set(args.sleep_variants or ()), f"the run needs the {STALE} and {MAPPED} heads"
    R = Run()
    R.args, R.accum, R.sleep_accum, R.start_time = args, {}, {}, 0.0
    R.g = torch.Generator().manual_seed(0)
    ds_train, _, ds_test = build_cl_splits(args, R.g)  # the same fixed split as the run
    model = mamba_cl.build_model(args.model, None, num_classes=args.nb_classes, drop_path_rate=args.drop_path,
                                 img_size=args.input_size).to(DEVICE)
    R.sleep = build_sleep(args, model)
    done = train_eval.setup_checkpointing(R, model)
    assert done == args.num_tasks, f"{run_name(args)}: checkpoint has {done}/{args.num_tasks} tasks; a finished run is needed"
    res = diagnose(R, model, ds_train, ds_test)
    report(res)
    with open(os.path.join(R.run_dir, OUT), "w") as f:
        json.dump(res, f, indent=1)
    train_eval.push(R, OUT, "trace diagnostics")
    if args.use_wandb:
        log_wandb(args, res)


if __name__ == "__main__":
    main()
