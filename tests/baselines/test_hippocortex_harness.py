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
        sleep_cvae_epochs=1, seed=0, use_wandb=False, input_size=32, eval_crop_ratio=0.875, dataset='cifar100',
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
