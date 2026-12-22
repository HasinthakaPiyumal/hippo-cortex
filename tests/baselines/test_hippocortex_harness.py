"""CPU tests for --cl_method hippocortex in baselines/inf-ssm/train_eval.py (null-space awake + sleep phase).

The sleep must never change the training head (so the plain AA stays Mamba-CL's), every head copy is evaluated
class-incrementally, and the sleep state must survive a task checkpoint.
"""
import argparse
import os
import sys

import pytest
import torch
from torch.utils.data import Dataset

pytest.importorskip("timm")
pytest.importorskip("scipy")

INF_SSM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../baselines/inf-ssm"))
if INF_SSM_DIR not in sys.path:
    sys.path.insert(0, INF_SSM_DIR)
import mamba_cl  # noqa: E402
import train_eval  # noqa: E402

N_CLASSES, PER = 4, 2
VARIANTS = ["class_lowrank", "class_gauss", "class_cvae"]


class SeqImages(Dataset):
    """A tiny class-incremental dataset with the set_task() / transform interface of cl_datasets."""

    transform = None

    def __init__(self, n_per_class=6, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.targets = torch.arange(N_CLASSES).repeat_interleave(n_per_class)
        self.images = torch.randn(len(self.targets), 3, 32, 32, generator=g) + self.targets.view(-1, 1, 1, 1).float()
        self.idx = list(range(len(self.targets)))

    def set_task(self, t):
        self.idx = [i for i, y in enumerate(self.targets.tolist()) if t * PER <= y < (t + 1) * PER]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.images[self.idx[i]], int(self.targets[self.idx[i]])


def tiny_model(seed=0):
    torch.manual_seed(seed)
    vim, _ = mamba_cl.load_vim_module()
    model = vim.VisionMamba(patch_size=16, embed_dim=32, img_size=32, depth=2, num_classes=N_CLASSES, drop_path_rate=0.)
    model.reload_params()
    return model


def make_run(tmp_path=None):
    R = train_eval.Run()
    R.args = argparse.Namespace(
        batch_size=4, workers=0, use_amp=False, data_parallel=False, n_classes_per_task=PER, num_tasks=N_CLASSES // PER,
        nb_classes=N_CLASSES, sleep_variants=VARIANTS, sleep_rank=4, sleep_samples=10, sleep_steps=20, sleep_lr=1e-2,
        sleep_cvae_epochs=1, sleep_sdc_scale=0.25, seed=0, use_wandb=False, input_size=32, eval_crop_ratio=0.875, dataset='cifar100',
        ckpt_dir=str(tmp_path) if tmp_path else '', hf_repo='', cl_method='hippocortex', null_eta=0.95, optim='mamba_cl',
        lr=2e-4, model='vim_small', epochs=1, reg_lambda=0.)
    R.args.sleep = True
    R.accum, R.sleep_accum = {}, {v: {} for v in VARIANTS}
    R.g = torch.Generator().manual_seed(0)
    R.start_time = 0.0
    return R


def run_task(R, model, t, train, test):
    train_eval.run_sleep(R, t, model, train)
    for k, v in train_eval.cl_evaluate(R, model, _loader(test), t).items():
        R.accum.setdefault(k, []).append(v)
    for variant, res in train_eval.sleep_evaluate(R, model, _loader(test), t).items():
        for k, v in res.items():
            R.sleep_accum[variant].setdefault(k, []).append(v)


def _loader(ds):
    return torch.utils.data.DataLoader(ds, batch_size=4)


def test_hippocortex_args_and_run_names(monkeypatch):
    base = ["train_eval.py", "-d", "cifar100", "-t", "10", "--optim", "mamba_cl"]
    monkeypatch.setattr(sys, "argv", base + ["--cl_method", "hippocortex"])
    args = train_eval.get_args()
    assert args.sleep and train_eval.uses_null_space(args)
    assert train_eval.run_name(args).startswith("inf_ssm_hippocortex_eta0.95_mclopt_lr0.0002_hwd0_k16_")
    monkeypatch.setattr(sys, "argv", base + ["--cl_method", "mamba_cl"])
    args = train_eval.get_args()
    assert not args.sleep and train_eval.run_name(args) == \
        "inf_ssm_mamba_cl_eta0.95_mclopt_lr0.0002_hwd0_vim_small_cifar100_t10_e40_seed_0"  # unchanged: old runs resume
    monkeypatch.setattr(sys, "argv", base + ["--cl_method", "seq", "--sleep", "true"])
    args = train_eval.get_args()
    assert args.sleep and not train_eval.uses_null_space(args) and "_seq_mclopt_lr0.0002_hwd0_sleep_k16_" in train_eval.run_name(args)


def test_sleep_leaves_the_training_head_and_reports_every_variant():
    R = make_run()
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    head = {k: v.clone() for k, v in model.head.state_dict().items()}
    train, test = SeqImages(), SeqImages(seed=1)
    for t in range(2):
        run_task(R, model, t, train, test)
    for k, v in model.head.state_dict().items():
        assert torch.equal(v, head[k]), "the sleep changed the training head"
    for v in VARIANTS:
        res = train_eval.summary(R, 1, R.sleep_accum[v])
        assert 0 <= res['AA'] <= 1 and len(res['acc_matrix']) == 2 and len(res['acc_matrix'][1]) == 2
    assert R.sleep.seen == list(range(N_CLASSES))


def test_features_match_the_head_input():
    R = make_run()
    model = tiny_model().eval()
    ds = SeqImages()
    ds.set_task(0)
    feats, labels = train_eval.features(R, model, ds)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    with torch.no_grad():
        torch.testing.assert_close(model.head(feats), model(x), rtol=1e-4, atol=1e-5)
    assert labels.tolist() == [ds[i][1] for i in range(len(ds))]


def test_sleep_state_survives_the_task_checkpoint(tmp_path, monkeypatch):
    R = make_run(tmp_path)
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test = SeqImages(), SeqImages(seed=1)
    run_task(R, model, 0, train, test)
    R.run_dir = str(tmp_path / "run")
    os.makedirs(R.run_dir)
    train_eval.save_task_checkpoint(R, model, 0)

    R2 = make_run(tmp_path)
    model2 = tiny_model(seed=5)
    R2.sleep = train_eval.build_sleep(R2.args, model2)
    monkeypatch.setattr(train_eval, "run_name", lambda args: "run")
    assert train_eval.setup_checkpointing(R2, model2) == 1
    assert R2.sleep_accum == R.sleep_accum
    for v in VARIANTS:
        torch.testing.assert_close(R2.sleep.heads[v].weight, R.sleep.heads[v].weight)
    assert R2.sleep.seen == R.sleep.seen


def test_feature_passes_leave_the_global_rng_alone():
    """The sleep's feature passes must not draw from the global RNG, or the training head would differ from mamba_cl."""
    R = make_run()
    R.args.workers = 1  # a worker DataLoader draws its base seed from its generator
    model = tiny_model()
    ds = SeqImages()
    ds.set_task(0)
    torch.manual_seed(3)
    expected = torch.rand(3)
    torch.manual_seed(3)
    train_eval.features(R, model, ds)
    assert torch.equal(torch.rand(3), expected)


def test_sdc_and_oracles_through_the_harness():
    R = make_run()
    R.args.sleep_variants = ["class_lowrank_sdc", "class_lowrank_ldc", "class_lowrank_ldc_strong_scale",
                              "class_lowrank_ldc_mean", "class_lowrank_ldc_weak", "class_lowrank_ldc_wa",
                              "class_lowrank_ldc_shy", "class_lowrank_ldc_resid", "oracle_stale", "oracle_current"]
    R.sleep_accum = {v: {} for v in R.args.sleep_variants}
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test = SeqImages(), SeqImages(seed=1)
    train_eval.run_sleep(R, 0, model, train)
    old, _ = train_eval.task_features(R, model, train, 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "out_proj" in n:
                p.add_(0.05)  # "train" task 1: the backbone moves
    train_eval.run_sleep(R, 1, model, train, old_feats=old)
    assert R.sleep.seen == list(range(N_CLASSES))
    # SDC moved the task-0 means away from where task-0's features were when it was learned (oracle_stale keeps those)
    stale_mean = R.sleep.stale[0].mean(0)
    assert (R.sleep.lowrank_sdc.store[0][0] - stale_mean).norm() > 1e-4
    assert (R.sleep.lowrank_ldc.store[0][0] - stale_mean).norm() > 1e-4  # LDC moved them too
    assert (R.sleep.ldc["class_lowrank_ldc_strong_scale"].store[0][0] - stale_mean).norm() > 1e-4
    for v in ("class_lowrank_ldc_mean", "class_lowrank_ldc_weak", "class_lowrank_ldc_resid"):
        assert (R.sleep.ldc[v].store[0][0] - stale_mean).norm() > 1e-4, v
    norms = {v: R.sleep.heads[v].weight[:N_CLASSES].norm(dim=1) for v in ("class_lowrank_ldc_wa", "class_lowrank_ldc_shy")}
    torch.testing.assert_close(norms["class_lowrank_ldc_shy"], norms["class_lowrank_ldc_shy"].mean().expand(N_CLASSES))
    torch.testing.assert_close(norms["class_lowrank_ldc_wa"][PER:].mean(), norms["class_lowrank_ldc_wa"][:PER].mean())
    res = train_eval.sleep_evaluate(R, model, _loader(test), 1)
    assert set(res) == set(R.args.sleep_variants)
    for variant, r in res.items():
        assert 0 <= r["mean_class_acc"] <= 1, variant


def test_run_tag_and_max_tasks(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_eval.py", "-d", "cifar100", "-t", "10", "--optim", "mamba_cl",
                                      "--cl_method", "hippocortex", "--run_tag", "diag", "--max_tasks", "3"])
    args = train_eval.get_args()
    assert args.sleep_ldc_ridge == 0.1 and args.sleep_ldc_strong_ridge == 1.0 and args.sleep_ldc_weak_ridge == 0.01 and args.max_tasks == 3 and train_eval.run_name(args).endswith("_seed_0_diag")


FINAL_HEADS = ["class_lowrank", "class_lowrank_sdc", "class_lowrank_ldc", "class_lowrank_ldc_mean",
               "class_lowrank_ldc_weak", "class_lowrank_ldc_resid", "class_lowrank_ldc_resid_half",
               "class_lowrank_wa", "class_lowrank_ldc_wa", "class_lowrank_ldc_shy"]


def test_eta_zero_is_no_projection():
    """--null_eta 0 (the noproj ablation): P = I, so the projected update is the optimiser's own update."""
    model = mamba_cl.build_model("vim_small", None, num_classes=N_CLASSES, img_size=32, depth=2, embed_dim=32, patch_size=16) \
        if False else None  # build_model needs a checkpoint path; use the tiny model with readers instead
    model = tiny_model()
    ns = mamba_cl.NullSpace(model, 0.0)
    ds = SeqImages()
    ds.set_task(0)
    ns.collect(model, ds, 4, 0, torch.device("cpu"))
    for name, P in ns.proj.items():
        torch.testing.assert_close(P, torch.eye(P.shape[0]), msg=name)
    plist = ns.params(model)
    assert plist, "no projected parameters are trained"
    before = mamba_cl.NullSpace.snapshot(plist)
    with torch.no_grad():
        for p, _, _ in plist:
            p.add_(torch.randn_like(p) * 0.01)
    moved = [p.detach().clone() for p, _, _ in plist]
    mamba_cl.NullSpace.project_(plist, before)
    for (p, _, _), m in zip(plist, moved):
        torch.testing.assert_close(p, m)


def test_final_run_heads_survive_the_checkpoint(tmp_path, monkeypatch):
    """The ten sleep heads of the Stage 1 final-runs notebook: two sleeps with drift, checkpoint, resume."""
    R = make_run(tmp_path)
    R.args.sleep_variants = FINAL_HEADS
    R.sleep_accum = {v: {} for v in FINAL_HEADS}
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test = SeqImages(), SeqImages(seed=1)
    run_task(R, model, 0, train, test)
    old, _ = train_eval.task_features(R, model, train, 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "out_proj" in n:
                p.add_(0.05)
    train_eval.run_sleep(R, 1, model, train, old_feats=old)
    res = train_eval.sleep_evaluate(R, model, _loader(test), 1)
    assert set(res) == set(FINAL_HEADS)
    R.run_dir = str(tmp_path / "run")
    os.makedirs(R.run_dir)
    train_eval.save_task_checkpoint(R, model, 1)

    R2 = make_run(tmp_path)
    R2.args.sleep_variants = FINAL_HEADS
    R2.sleep_accum = {v: {} for v in FINAL_HEADS}
    model2 = tiny_model(seed=5)
    R2.sleep = train_eval.build_sleep(R2.args, model2)
    monkeypatch.setattr(train_eval, "run_name", lambda args: "run")
    assert train_eval.setup_checkpointing(R2, model2) == 2
    for v in FINAL_HEADS:
        torch.testing.assert_close(R2.sleep.heads[v].weight, R.sleep.heads[v].weight)


def test_validation_metrics_for_every_head(tmp_path, monkeypatch):
    """End-of-task validation metrics: written to results.json for the training head and each sleep head, kept in
    the task checkpoint, and computed without drawing from the training generator R.g."""
    R = make_run(tmp_path)
    R.args.sleep_variants = FINAL_HEADS
    R.sleep_accum = {v: {} for v in FINAL_HEADS}
    R.sleep_val_accum = {v: {} for v in FINAL_HEADS}
    R.args.num_tasks = 2
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test, val = SeqImages(), SeqImages(seed=1), SeqImages(seed=2)
    R.run_dir = str(tmp_path / "run")
    os.makedirs(R.run_dir)
    for t in range(2):
        run_task(R, model, t, train, test)
        g_state = R.g.get_state()
        train_eval.validate(R, model, _loader(val), t)
        assert torch.equal(R.g.get_state(), g_state)
        train_eval.write_results(R, t)
    import json
    res = json.load(open(os.path.join(R.run_dir, train_eval.RESULTS)))
    assert set(res["val"]) == {"plain", *FINAL_HEADS}
    for v, r in res["val"].items():
        assert 0 <= r["AA"] <= 1 and len(r["acc_matrix"]) == 2, v
    train_eval.save_task_checkpoint(R, model, 1)
    R2 = make_run(tmp_path)
    R2.args.sleep_variants = FINAL_HEADS
    model2 = tiny_model(seed=5)
    R2.sleep = train_eval.build_sleep(R2.args, model2)
    monkeypatch.setattr(train_eval, "run_name", lambda args: "run")
    assert train_eval.setup_checkpointing(R2, model2) == 2
    assert R2.val_accum == R.val_accum and R2.sleep_val_accum == R.sleep_val_accum


def test_val_eval_loader_uses_the_eval_transform():
    R = make_run()
    R.args.input_size, R.args.eval_crop_ratio = 32, 0.875
    ds = SeqImages()
    loader = train_eval.val_eval_loader(R, ds)
    assert loader.dataset is not ds and loader.dataset.transform is not None
    assert loader.generator is not R.g


def test_twenty_tasks_without_a_paper_preset(monkeypatch):
    """20 tasks: the null-space methods take the 10-task schedule floor; Inf-SSM has no published lambda, so it is refused."""
    for dataset, per_task in (("cifar100", 5), ("imagenet_r", 10)):
        base = ["train_eval.py", "-d", dataset, "--optim", "mamba_cl", "--cl_method", "hippocortex", "--full_run",
                "--finetune", "vim_small_in1k"]
        monkeypatch.setattr(sys, "argv", base + ["-t", "20"])
        a20 = train_eval.get_args()
        monkeypatch.setattr(sys, "argv", base + ["-t", "10"])
        a10 = train_eval.get_args()
        assert a20.n_classes_per_task == per_task and "_t20_" in train_eval.run_name(a20)
        for k in ("lr", "warmup_lr", "min_lr", "task_lr_scaling", "opt", "weight_decay"):
            assert getattr(a20, k) == getattr(a10, k), k
        monkeypatch.setattr(sys, "argv", ["train_eval.py", "-d", dataset, "-t", "20", "--cl_method", "reg"])
        with pytest.raises(AssertionError, match="no paper preset"):
            train_eval.get_args()


def test_final_runs_notebook_presets(monkeypatch):
    """Every RUN of the final-runs notebook builds a command the harness accepts, with its own run name and HF repo."""
    import json
    path = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-13_stage1_final_runs.ipynb")
    with open(path, encoding="utf-8") as f:
        cell = "".join(json.load(f)["cells"][1]["source"])
    head = 'RUN = "cifar_s0_v2"'
    assert head in cell
    ns = {}
    exec(cell, ns)
    names, repos = {}, set()
    for run in ns["PRESETS"]:
        c = {}
        exec(cell.replace(head, f'RUN = "{run}"'), c)
        monkeypatch.setattr(sys, "argv", [
            "train_eval.py", "-d", c["DATASET"], "-t", str(c["TASKS"]), "-e", str(c["EPOCHS"]), "-b", str(c["BATCH"]),
            "--seed", str(c["SEED"]), "--cl_method", c["CL_METHOD"], "--finetune", c["FINETUNE"], "--full_run",
            "--null_eta", str(c["NULL_ETA"]), "--optim", c["OPTIM"], *c["EXTRA_ARGS"]])
        args = train_eval.get_args()
        names[run] = train_eval.run_name(args)
        repos.add(c["HF_REPO"])
        assert args.finetune == "vim_small_in1k" and args.sleep == (c["CL_METHOD"] == "hippocortex")
    assert len(set(names.values())) == len(names) == len(repos)
    # started on Kaggle before the 20-task presets were added: the name must not change, or the run would not resume
    assert names["cifar_s100_v2"] == "inf_ssm_hippocortex_eta0.95_mclopt_lr0.0002_hwd0_k16_vim_small_cifar100_t10_e40_seed_100_v2"
    assert "_t20_" in names["cifar_t20_s0"] and "_t20_" in names["inr_t20_s0"]


def test_trace_diagnostics(tmp_path):
    """trace_diag.py after two tasks with drift: the newest task's traces match its real features, old stale ones do
    not, and the stored LDC head gives the accuracy the run reported."""
    import trace_diag
    R = make_run(tmp_path)
    R.args.run_tag = ""
    R.args.sleep_variants = FINAL_HEADS
    R.sleep_accum = {v: {} for v in FINAL_HEADS}
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test = SeqImages(), SeqImages(seed=1)
    run_task(R, model, 0, train, test)
    old, _ = train_eval.task_features(R, model, train, 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "out_proj" in n:
                p.add_(0.05)
    train_eval.run_sleep(R, 1, model, train, old_feats=old)
    for variant, res in train_eval.sleep_evaluate(R, model, _loader(test), 1).items():
        for k, v in res.items():
            R.sleep_accum[variant].setdefault(k, []).append(v)
    before = R.sleep.heads["class_lowrank_ldc"].weight.clone()
    out = trace_diag.diagnose(R, model, train, test)
    trace_diag.report(out)
    assert [r["class"] for r in out["classes"]] == list(range(N_CLASSES)) and out["classes"][0]["n"] == 6
    for r in out["classes"]:
        if r["task"] == 2:
            assert r["stale"] == pytest.approx(r["true"], rel=1e-3) and r["mapped"] == pytest.approx(r["true"], rel=1e-3)
            assert r["stale_mean_dist"] < 1e-3
        else:
            assert r["stale_mean_dist"] > 1e-2
    assert out["final"]["ldc"]["AA"] == pytest.approx(out["run_ldc_AA"])
    assert torch.equal(R.sleep.heads["class_lowrank_ldc"].weight, before)  # the extra sleeps train copies


def test_diagnostics_notebook_commands(monkeypatch):
    """Part 1 must rebuild the names of the finished runs; part 2 must be a fresh run from ImageNet weights."""
    import json
    path = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-16_oracle_and_trace_diagnostics.ipynb")
    with open(path, encoding="utf-8") as f:
        ns = {}
        exec("".join(json.load(f)["cells"][1]["source"]), ns)

    def parse(cmd):
        monkeypatch.setattr(sys, "argv", cmd)
        return train_eval.get_args()
    for run, seed in ns["TRACE_SEEDS"].items():
        args = parse(ns["TRACE_CMDS"][run])
        assert train_eval.run_name(args) == f"inf_ssm_hippocortex_eta0.95_mclopt_lr0.0002_hwd0_k16_vim_small_cifar100_t10_e40_seed_{seed}_v2"
        assert args.hf_repo == f"hasinthakapiyumal/hippocortex-final-cifar-s{seed}-v2" and args.sleep_variants == FINAL_HEADS
    args = parse(ns["ORACLE_CMD"])
    assert train_eval.run_name(args).endswith("_seed_0_oracle") and args.max_tasks == 3
    assert args.full_run and args.finetune == "vim_small_in1k" and "oracle_current" in args.sleep_variants


# ---------------------------------------------------------------- 2026-12-21: plug-in runs and post-hoc baselines

PLUGIN_NB = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-21_plugin_runs.ipynb")
FINAL_NB = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-13_stage1_final_runs.ipynb")
POSTHOC_NB = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-21_posthoc_baselines.ipynb")


def _config_cell(path):
    import json
    with open(path, encoding="utf-8") as f:
        return "".join(json.load(f)["cells"][1]["source"])


def _preset(monkeypatch, path, run):
    """(harness args, HF repo) of one RUN of a run notebook, as its run cell builds the command."""
    cell = _config_cell(path)
    head = next(line for line in cell.splitlines() if line.startswith("RUN = "))
    c = {}
    exec(cell.replace(head, f'RUN = "{run}"'), c)
    monkeypatch.setattr(sys, "argv", [
        "train_eval.py", "-d", c["DATASET"], "-t", str(c["TASKS"]), "-e", str(c["EPOCHS"]), "-b", str(c["BATCH"]),
        "--seed", str(c["SEED"]), "--cl_method", c["CL_METHOD"], "--finetune", c["FINETUNE"], "--full_run",
        "--null_eta", str(c["NULL_ETA"]), "--optim", c["OPTIM"], *[str(x) for x in c["EXTRA_ARGS"]]])
    return train_eval.get_args(), c["HF_REPO"], c


def test_plugin_runs_notebook_presets(monkeypatch):
    """Every RUN of the plug-in notebook: a sleep run with the final runs' heads, a new run name and its own HF repo; the
    Inf-SSM ones keep Inf-SSM's settings (the training head is the Inf-SSM baseline)."""
    ns = {}
    exec(_config_cell(PLUGIN_NB), ns)
    old_names = {train_eval.run_name(_preset(monkeypatch, FINAL_NB, r)[0]) for r in ("inr_infssm_s10", "inr_infssm_s100")}
    names, repos = {}, set()
    for run in ns["PRESETS"]:
        args, repo, c = _preset(monkeypatch, PLUGIN_NB, run)
        names[run] = train_eval.run_name(args)
        repos.add(repo)
        assert args.sleep and args.sleep_variants == FINAL_HEADS and args.full_run and args.finetune == "vim_small_in1k"
        assert args.epochs == 40 and args.batch_size == 128 and args.run_tag == "full"
        if args.cl_method == "reg":
            assert args.optim == "inf_ssm" and not train_eval.uses_null_space(args) and "_reg_lam" in names[run]
            assert "_sleep_k16_" in names[run] and args.reg_lambda == train_eval.PRESETS[(args.dataset, 10)]["reg_lambda"]
        else:
            assert train_eval.uses_null_space(args) and args.null_eta == 0.95 and args.optim == "mamba_cl"
        assert c["HF_SYNC_EVERY"] == (20 if args.dataset == "cifar100" else 0)
    assert len(set(names.values())) == len(names) == len(repos)
    assert not set(names.values()) & old_names  # the Inf-SSM-only ImageNet-R runs are not resumed or overwritten
    assert names["inr_infssm_sleep_s0"] == "inf_ssm_reg_lam250000_sleep_k16_vim_small_imagenet_r_t10_e40_seed_0_full"
    assert names["cal_s0"] == "inf_ssm_hippocortex_eta0.95_mclopt_lr0.0002_hwd0_k16_vim_small_caltech256_t10_e40_seed_0_full"


def test_posthoc_notebook_commands(monkeypatch):
    """Part 2 must rebuild the run name and HF repo of each finished run exactly as its own notebook made them."""
    import posthoc_baselines
    ns = {}
    exec(_config_cell(POSTHOC_NB), ns)
    assert set(ns["FINAL_CMDS"]) == set(ns["FINAL_RUNS"]) and set(ns["FINAL_RUNS"]) <= set(ns["RUNS"])
    for run in ns["RUNS"]:  # every run it knows, also the ones not in FINAL_RUNS yet
        cmd = ns["final_cmd"](run)
        monkeypatch.setattr(sys, "argv", list(cmd))
        own, args = posthoc_baselines.parse()
        src = FINAL_NB if run.startswith(("cifar_s", "inr_s100")) else PLUGIN_NB
        want, repo, _ = _preset(monkeypatch, src, run)
        assert own.mode == "final" and train_eval.run_name(args) == train_eval.run_name(want), run
        assert args.hf_repo == repo and args.sleep and args.sleep_variants == want.sleep_variants == FINAL_HEADS, run
    for d in ("cifar100", "imagenet_r", "caltech256"):
        monkeypatch.setattr(sys, "argv", ns["frozen_cmd"](d))
        own, args = posthoc_baselines.parse()
        assert own.mode == "frozen" and args.finetune == "vim_small_in1k" and args.dataset == d and args.num_tasks == 10
        assert own.extra_sleeps == [1, 4, 9] and own.probe_steps == 1000


def test_posthoc_parse_keeps_harness_args(monkeypatch):
    import posthoc_baselines
    monkeypatch.setattr(sys, "argv", ["posthoc_baselines.py", "final", "--extra_sleeps", "2", "3", "-d", "cifar100",
                                      "--seed", "10", "--progress_interval", "60"])
    own, args = posthoc_baselines.parse()
    assert own.mode == "final" and own.extra_sleeps == [2, 3] and args.seed == 10 and args.progress_interval == 60


def test_fecam_and_ncm_on_gaussians():
    import posthoc_baselines as pb
    cov = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    s = cov + 1.5 * torch.eye(2) + 0.5 * (1 - torch.eye(2))  # mean diagonal 1.5, mean off-diagonal 0.5
    sd = s.diagonal().sqrt()
    torch.testing.assert_close(pb.fecam_precision(cov), torch.linalg.inv(s / torch.outer(sd, sd)))
    g = torch.Generator().manual_seed(0)
    d, n = 16, 100
    means = torch.randn(3, d, generator=g) * 3
    x = torch.cat([means[c] + torch.randn(n, d, generator=g) for c in range(3)])
    y = torch.arange(3).repeat_interleave(n)
    gc = pb.GaussClassifiers(3, d)
    for c in range(3):
        gc.set_class(c, x[y == c].mean(0), {"fecam": pb.population_cov(x[y == c])})
    for m in ("ncm", "ncm_cos", "fecam"):
        assert (gc.logits(m, x, 3).argmax(1).cpu() == y).float().mean() > 0.95, m
    assert gc.logits("ncm", x, 2).shape == (3 * n, 2)


def test_posthoc_accuracies():
    import posthoc_baselines as pb
    logits = torch.tensor([[5., 0, 0, 0], [0, 5., 0, 0], [0, 0, 1., 2.], [3., 0, 0, 1.]])
    labels = torch.tensor([0, 0, 3, 3])
    cil, til = pb.accuracies(logits, labels, cpt=2, n_tasks=2)
    assert cil == [0.5, 0.5] and til == [0.5, 1.0]


def test_posthoc_frozen_baselines():
    """Frozen backbone: every method gets a full accuracy matrix, and the sleep keeps the awake rows of the newest task."""
    import posthoc_baselines as pb
    R = make_run()
    model = tiny_model().eval()
    train = SeqImages()
    parts = [train_eval.task_features(R, model, train, t) for t in range(2)]
    evals = {"test": pb.split_features(R, model, SeqImages(seed=1), 2), "val": pb.split_features(R, model, SeqImages(seed=2), 2)}
    res = pb.run_frozen(R, model, parts, evals, probe_steps=30)
    for split in ("test", "val"):
        assert set(res[split]) == set(pb.FROZEN_METHODS)
        for m, r in res[split].items():
            assert 0 <= r["AA"] <= 1 and 0 <= r["TIL"] <= 1, m
            assert len(r["acc_matrix"]) == 2 and len(r["acc_matrix"][1]) == 2, m
    mem = res["memory_bytes_per_class"]
    assert mem["fecam"] > mem["sleep"] > mem["ncm"] > 0 == mem["awake"]
    pb.report({**res, "mode": "frozen"})
    assert set(pb.flat(res)) >= {"test/fecam/AA", "val/sleep/FM", "test/awake/task_2"}


def test_posthoc_final_baselines(tmp_path):
    """Final checkpoint after two tasks with drift: the stored heads give the run's accuracies, the extra sleeps train
    copies, and the width-restored traces have the mapped means and the stale widths."""
    import posthoc_baselines as pb
    R = make_run(tmp_path)
    R.args.run_tag = ""
    R.args.sleep_variants = FINAL_HEADS
    R.sleep_accum = {v: {} for v in FINAL_HEADS}
    model = tiny_model()
    R.sleep = train_eval.build_sleep(R.args, model)
    train, test = SeqImages(), SeqImages(seed=1)
    run_task(R, model, 0, train, test)
    old, _ = train_eval.task_features(R, model, train, 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "out_proj" in n:
                p.add_(0.05)
    train_eval.run_sleep(R, 1, model, train, old_feats=old)
    for k, v in train_eval.cl_evaluate(R, model, _loader(test), 1).items():
        R.accum.setdefault(k, []).append(v)
    for variant, res in train_eval.sleep_evaluate(R, model, _loader(test), 1).items():
        for k, v in res.items():
            R.sleep_accum[variant].setdefault(k, []).append(v)
    before = {v: h.weight.clone() for v, h in R.sleep.heads.items()}
    stale, mapped = R.sleep.lowrank, R.sleep.ldc["class_lowrank_ldc"]
    wr = pb.width_restored(stale, mapped, [0, 1])
    for c in (0, 1):
        width = {k: (st.store[c][2].sum() + st.store[c][3].sum()).item() for k, st in (("stale", stale), ("wr", wr))}
        assert width["wr"] == pytest.approx(width["stale"], rel=1e-4)
        torch.testing.assert_close(wr.store[c][0], mapped.store[c][0])
    assert wr.store[2][2].sum() == mapped.store[2][2].sum()  # the newest task is left alone

    out = pb.run_final(R, model, {"test": pb.split_features(R, model, test, 2), "val": pb.split_features(R, model, SeqImages(seed=2), 2)},
                       [1, 2])
    pb.report(out)
    for k in ("plain", "stale", "ldc"):
        assert out["test"][k]["AA"] == pytest.approx(out["run_AA"][k]), k
    assert set(out["test"]) == {"plain", "stale", "ldc", "stale_x2", "stale_x3", "ldc_x2", "ldc_x3", "ldc_width_x2",
                                "ldc_width_x3", "ncm_stale", "ncm_cos_stale", "fecam_stale", "ncm_mapped",
                                "ncm_cos_mapped", "fecam_mapped"}
    assert out["memory_bytes"]["null_space"] == 0 and out["memory_bytes"]["traces"]["class_lowrank"] > 0
    for v, h in R.sleep.heads.items():
        assert torch.equal(h.weight, before[v]), v  # the extra sleeps train copies
    # the same random numbers for every chain: one more sleep of the LDC head is the same however often it is asked for
    g0 = R.sleep.g.get_state()
    again = pb.extra_sleep_heads(R.sleep, R.sleep.heads["class_lowrank_ldc"], mapped, [1], 4, g0)
    first = pb.extra_sleep_heads(R.sleep, R.sleep.heads["class_lowrank_ldc"], mapped, [1, 3], 4, g0)
    torch.testing.assert_close(again[1].weight, first[1].weight)


def test_plugin_run_cell_and_posthoc_cell(monkeypatch):
    """The command the plug-in notebook's run cell builds, and the post-hoc cell's command derived from it: the same run
    (name, checkpoint folder, HF repo), with and without the HF mirror."""
    import json
    import posthoc_baselines
    with open(PLUGIN_NB, encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"]]
    run_cell = next(c for c in cells if "train_eval.py" in c and "Popen" in c)
    posthoc_cell = next(c for c in cells if '"posthoc_baselines.py", "final"' in c)
    assert 'cmd[cmd.index("train_eval.py") + 1:]' in posthoc_cell
    build = run_cell[:run_cell.index('print(" ".join(cmd))')]
    for run in ("inr_infssm_sleep_s0", "cal_s0", "cifar_infssm_sleep_s0"):
        for mirror in (True, False):
            ns = {"PY": "python", "DATA": "/data"}
            exec(_config_cell(PLUGIN_NB).replace('RUN = "inr_infssm_sleep_s0"', f'RUN = "{run}"'), ns)
            if not mirror:
                ns["HF_REPO"] = ""
            exec(build, ns)
            cmd = ns["cmd"]
            monkeypatch.setattr(sys, "argv", cmd[cmd.index("train_eval.py"):])
            train = train_eval.get_args()
            monkeypatch.setattr(sys, "argv", ["posthoc_baselines.py", "final", *cmd[cmd.index("train_eval.py") + 1:]])
            own, post = posthoc_baselines.parse()
            assert own.mode == "final" and train_eval.run_name(post) == train_eval.run_name(train)
            assert post.ckpt_dir == train.ckpt_dir == ns["CKPT_DIR"] and post.hf_repo == train.hf_repo == ns["HF_REPO"]
            assert train.sleep and train.sleep_variants == FINAL_HEADS and train.full_run and train.epochs == 40
            assert (train.hf_repo != "") == mirror and ns["NEEDS_RESUME"] == (run == "cifar_infssm_sleep_s0")


# ---------------------------------------------------------------- 2026-12-22: SLCA-style head and joint training

SLCA_NB = os.path.join(INF_SSM_DIR, "../../notebooks/kaggle/2026-12-22_slca_and_joint_runs.ipynb")


def test_slca_and_joint_notebook_presets(monkeypatch):
    """The command of every RUN, as the notebook's run cell builds it."""
    import json
    with open(SLCA_NB, encoding="utf-8") as f:
        run_cell = next(c for c in ("".join(c["source"]) for c in json.load(f)["cells"]) if "Popen" in c)
    build = run_cell[:run_cell.index('print(" ".join(cmd))')]
    ns = {}
    exec(_config_cell(SLCA_NB), ns)
    names = set()
    for run in ns["PRESETS"]:
        c = {"PY": "python", "DATA": "/data"}
        exec(_config_cell(SLCA_NB).replace('RUN = "inr_slca_s0"', f'RUN = "{run}"'), c)
        exec(build, c)
        monkeypatch.setattr(sys, "argv", c["cmd"][c["cmd"].index("train_eval.py"):])
        args = train_eval.get_args()
        names.add(train_eval.run_name(args))
        assert args.full_run and args.finetune == "vim_small_in1k" and args.optim == "mamba_cl" and not args.hf_repo
        assert args.batch_size == 128 and args.lr == 2e-4 and train_eval.uses_null_space(args)
        if "slca" in run:
            # the settings of the final ImageNet-R runs, with other heads and another tag
            ref, _, _ = _preset(monkeypatch, FINAL_NB, "inr_s100")
            same = set(vars(args)) - {"seed", "run_tag", "sleep_variants", "hf_repo", "ckpt_dir", "data_root", "use_wandb",
                                      "wandb_project", "progress_interval", "workers", "data_parallel", "micro_batch"}
            assert {k: getattr(args, k) for k in same} == {k: getattr(ref, k) for k in same}
            assert args.sleep_variants == ["class_lowrank", "class_lowrank_ldc", "class_full"]
        else:
            assert args.num_tasks == 1 and args.n_classes_per_task == args.nb_classes and not args.sleep
            assert args.epochs == (20 if args.dataset == "cifar100" else 40)
    assert len(names) == 5 and all(n.endswith(("_slca", "_joint")) for n in names)


def test_joint_accuracy_is_the_mean_over_class_groups():
    """Unequal groups: AA weighs the groups equally, acc weighs the images equally."""
    class Labels(Dataset):
        y = [0] * 6 + [1] * 2 + [2] + [3]

        def set_task(self, t):
            assert t == 0

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            return torch.tensor([float(self.y[i])]), self.y[i]

    class Net(torch.nn.Module):
        def forward(self, x):  # right on classes 0, 1 and 2, wrong on class 3
            return torch.nn.functional.one_hot(x[:, 0].long().clamp(max=2), 4).float()

    R = make_run()
    R.args.num_tasks, R.args.n_classes_per_task = 1, N_CLASSES
    out = train_eval.joint_accuracy(R, Net(), _loader(Labels()), groups=2)
    assert out["group_acc"] == [1.0, 0.5] and out["AA"] == 0.75 and out["acc"] == pytest.approx(0.9)
