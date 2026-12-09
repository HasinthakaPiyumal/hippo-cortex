"""CPU tests for HippoCortex's sleep on Mamba-CL's original protocol (baselines/mamba-cl/utils/hippo_sleep.py)
and for latent replay into the upper Vim blocks (hippocortex/cl/latent_replay.py)."""
import argparse
import importlib
import importlib.util
import os
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

pytest.importorskip("timm")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
MCL_UTILS = os.path.join(ROOT, "baselines", "mamba-cl", "utils")


def _load(name="_mcl_utils_sleep_test"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(MCL_UTILS, "__init__.py"),
                                                      submodule_search_locations=[MCL_UTILS])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        spec.loader.exec_module(pkg)
    return (importlib.import_module(f"{name}.vim_mamba"), importlib.import_module(f"{name}.hippo_sleep"),
            importlib.import_module(f"{name}.misc"))


vim_mamba, hippo_sleep, misc = _load()
from hippocortex.cl.latent_replay import LatentReplay, ProtoTrace  # noqa: E402

CPT, TASKS, N_CLASSES = 2, 2, 4
TINY = dict(img_size=32, patch_size=16, depth=4, embed_dim=32, num_classes=CPT, drop_path_rate=0.)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = vim_mamba.VisionMamba(**TINY)
    m.reload_params()
    return m.eval()


class Images(Dataset):
    """Class c: noise around a class-specific pattern; labels are global."""

    def __init__(self, classes, n=12, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x, self.y = [], []
        for c in classes:
            base = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(100 + c)) * 2
            for _ in range(n):
                self.x.append(base + 0.3 * torch.randn(3, 32, 32, generator=g))
                self.y.append(c)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_args(**kw):
    p = argparse.ArgumentParser()
    hippo_sleep.add_args(p)
    a = p.parse_args([])
    a.eval_batch_size, a.eval_workers, a.use_amp, a.seed = 8, 0, False, 0
    a.sleep_steps, a.sleep_samples, a.latent_steps, a.latent_batch, a.latent_split, a.latent_rank = 30, 20, 20, 8, 2, 4
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def task_classes(t):
    return list(range(t * CPT, (t + 1) * CPT))


# ---------------------------------------------------------------- latent replay


def test_split_forward_matches_the_model():
    model = tiny_model()
    lr = LatentReplay(model, split=2, n_classes=N_CLASSES)
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        r = lr.lower(model, x)
        feats = lr.upper({"layers": model.layers[2:], "norm_f": model.norm_f}, r, lr.token_position(model))
        ref = model.forward_features(x)
    assert r.shape == (3, model.patch_embed.num_patches + 1, TINY["embed_dim"])
    torch.testing.assert_close(feats, ref, rtol=1e-4, atol=1e-5)


def test_split_must_leave_blocks_on_both_sides():
    model = tiny_model()
    for split in (0, TINY["depth"]):
        with pytest.raises(ValueError):
            LatentReplay(model, split=split, n_classes=N_CLASSES)
    with pytest.raises(ValueError):
        LatentReplay(model, split=2, n_classes=N_CLASSES, variants=("latent_nope",))


def test_task_latents_position_statistics():
    model = tiny_model()
    lr = LatentReplay(model, split=2, n_classes=N_CLASSES, new_per_class=5)
    ds = Images(task_classes(0), n=7)
    loader = torch.utils.data.DataLoader(ds, batch_size=4)  # batches mix classes and split them
    lat, lab, stats = lr.task_latents(model, loader)
    assert lab.tolist() == [0] * 5 + [1] * 5 and lat.dtype == torch.float16
    with torch.no_grad():
        full = lr.lower(model, torch.stack(ds.x)).double()
    y = torch.tensor(ds.y)
    for c in (0, 1):
        rc = full[y == c]
        mu, std = rc.mean(0), rc.std(0, unbiased=False)
        m, s, cov = stats[c]
        torch.testing.assert_close(m.double(), mu, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(s.double(), std, rtol=1e-3, atol=1e-5)
        # the standardised covariance comes from the kept latents (float16)
        z = ((lat[lab == c].double() - mu) / std).reshape(-1, mu.shape[-1])
        torch.testing.assert_close(cov.double(), z.T @ z / len(z), rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(lat[lab == c][0].float(), full[y == c][0].float(), rtol=1e-2, atol=1e-2)


def test_proto_trace_samples_have_the_stored_statistics():
    tr = ProtoTrace(rank=2)
    d, L = 6, 5
    mean = torch.randn(L, d)
    std = torch.rand(L, d) + 0.1
    std[2] = 0.01  # a quiet position (as the class token)
    a = torch.randn(d, d)
    cov = a @ a.T / d
    tr.set(3, mean, std, cov)
    s = tr.sample([3] * 4000, torch.Generator().manual_seed(0), "cpu")
    assert s.shape == (4000, L, d)
    torch.testing.assert_close(s.mean(0), mean.half().float(), atol=0.1, rtol=0)
    z = (s - mean.half().float()) / std.half().float()
    emp = torch.einsum("nld,nle->de", z, z) / (4000 * L)
    # rank 2 + residual diagonal keeps the diagonal exactly and the top directions approximately
    torch.testing.assert_close(emp.diagonal(), cov.diagonal(), atol=0.08, rtol=0.1)
    # every position keeps its own spread
    torch.testing.assert_close(s.std(0), std.half().float() * cov.diagonal().sqrt(), atol=0.05, rtol=0.1)


def _sleep_two_tasks(variants, **kw):
    model = tiny_model()
    lr = LatentReplay(model, split=2, n_classes=N_CLASSES, variants=variants, steps=150, batch=8, rank=4, **kw)
    awake_before = {k: v.clone() for k, v in model.state_dict().items()}
    for t in range(TASKS):
        ds = Images(task_classes(t), seed=t)
        lat, lab, stats = lr.task_latents(model, torch.utils.data.DataLoader(ds, batch_size=8))
        head = torch.nn.Linear(TINY["embed_dim"], N_CLASSES)
        out = lr.sleep(model, lat, lab, stats, head, t * CPT, (t + 1) * CPT)
        assert set(out) == set(variants)
    for k, v in model.state_dict().items():
        assert torch.equal(v, awake_before[k]), f"the awake model changed: {k}"
    return model, lr


def test_latent_sleep_learns_every_seen_class_and_leaves_the_awake_model():
    model, lr = _sleep_two_tasks(("latent_proto", "latent_proto_head", "latent_exemplar"), exemplars=3)
    ds = Images(list(range(N_CLASSES)), n=6, seed=9)
    x, y = torch.stack(ds.x), torch.tensor(ds.y)
    tp = lr.token_position(model)
    with torch.no_grad():
        r = lr.lower(model, x)
        for v in lr.variants:
            acc = (lr.logits(v, r, tp)[:, :N_CLASSES].argmax(1) == y).float().mean().item()
            assert acc > 0.9, (v, acc)
    assert lr.seen == list(range(N_CLASSES))
    assert set(lr.exemplar.store) == set(range(N_CLASSES)) and all(len(t) == 3 for t in lr.exemplar.store.values())
    mem = lr.memory_bytes()
    assert mem["latent_proto"] == mem["latent_proto_head"] == lr.proto.memory_bytes() > 0


def test_only_the_null_space_parameters_and_head_move():
    model, lr = _sleep_two_tasks(("latent_proto", "latent_proto_head"))
    awake = dict(model.layers[2:].named_parameters())
    moved = {n for n, p in lr.copies["latent_proto"]["layers"].named_parameters() if not torch.equal(p, awake[n])}
    assert moved and all(any(s in n for s in ("x_proj", "out_proj.weight", "A_log", "A_b_log")) for n in moved), moved
    # the head-only control keeps the awake upper blocks
    for n, p in lr.copies["latent_proto_head"]["layers"].named_parameters():
        assert torch.equal(p, awake[n]), n
    assert not any(p.requires_grad for p in lr.copies.parameters())


def test_latent_state_round_trip():
    model, lr = _sleep_two_tasks(("latent_proto", "latent_exemplar"))
    other = LatentReplay(model, split=2, n_classes=N_CLASSES, variants=("latent_proto", "latent_exemplar"), rank=4)
    other.load_state_dict(lr.state_dict())
    r = torch.randn(2, model.patch_embed.num_patches + 1, TINY["embed_dim"])
    tp = lr.token_position(model)
    for v in lr.variants:
        torch.testing.assert_close(other.logits(v, r, tp), lr.logits(v, r, tp))
    assert torch.equal(other.g.get_state(), lr.g.get_state())
    with pytest.raises(ValueError):
        LatentReplay(model, split=3, n_classes=N_CLASSES, variants=("latent_proto", "latent_exemplar")).load_state_dict(lr.state_dict())


# ---------------------------------------------------------------- the train_eval glue


def test_args_and_run_suffix():
    a = make_args()
    assert not a.sleep and not a.latent_replay and hippo_sleep.run_suffix(a) == ""
    a = make_args(sleep=True, latent_replay=True, latent_split=18)
    assert hippo_sleep.run_suffix(a) == "_sleep_k16_latent_b18"
    with pytest.raises(ValueError):
        hippo_sleep.HippoSleep(make_args(), tiny_model(), N_CLASSES, CPT, TASKS, device="cpu")


def test_task_head_places_the_separate_head_at_its_global_rows():
    hs = hippo_sleep.HippoSleep(make_args(sleep=True), tiny_model(), N_CLASSES, CPT, TASKS, device="cpu")
    w, b = torch.randn(CPT, TINY["embed_dim"]), torch.randn(CPT)
    head = hs.task_head(w, b, 1)
    assert torch.equal(head.weight[CPT:2 * CPT], w) and torch.equal(head.bias[CPT:2 * CPT], b)


def _run(hs, model, heads):
    """Two tasks as train_eval runs them (no awake training: the tiny model stays fixed)."""
    res = None
    for t in range(TASKS):
        old = hs.features(model, Images(task_classes(t), seed=t))[0] if hs.needs_old_feats and t > 0 else None
        hs.run(model, t, Images(task_classes(t), seed=t), heads[t][0], heads[t][1], old_feats=old)
        res = hs.evaluate(model, t, [Images(task_classes(j), n=6, seed=10 + j) for j in range(t + 1)])
    return res


def test_glue_runs_both_sleeps_and_leaves_the_global_rng():
    torch.manual_seed(0)
    heads = [(torch.randn(CPT, TINY["embed_dim"]), torch.randn(CPT)) for _ in range(TASKS)]
    model = tiny_model()
    args = make_args(sleep=True, sleep_variants=["class_lowrank", "class_lowrank_ldc"], latent_replay=True,
                     latent_variants=["latent_proto", "latent_proto_head"])
    state = torch.get_rng_state()
    hs = hippo_sleep.HippoSleep(args, model, N_CLASSES, CPT, TASKS, device="cpu")
    res = _run(hs, model, heads)
    assert torch.equal(torch.get_rng_state(), state), "the sleep moved the global RNG"
    assert set(res) == {"class_lowrank", "class_lowrank_ldc", "latent_proto", "latent_proto_head"}
    for v, r in res.items():
        assert np.array(r["acc_matrix"]).shape == (TASKS, TASKS)
        assert 0 <= r["AA"] <= 1 and 0 <= r["TIL"] <= 1 and r["AA"] <= r["TIL"] + 1e-9
        # equal test sets per task: AA is the mean of the last row; FM as misc.calc_forgetting
        assert r["AA"] == pytest.approx(np.mean(r["acc_matrix"][-1]))
        assert r["FM"] == pytest.approx(misc.calc_forgetting(np.array(r["acc_matrix"]), TASKS - 1))
        assert r["AIA"] == pytest.approx(np.mean(hs.aa[v][:TASKS]))
    assert set(hs.memory_bytes()) == set(res)


def test_glue_state_round_trip():
    torch.manual_seed(0)
    heads = [(torch.randn(CPT, TINY["embed_dim"]), torch.randn(CPT)) for _ in range(TASKS)]
    model = tiny_model()
    args = make_args(sleep=True, sleep_variants=["class_lowrank"], latent_replay=True, latent_variants=["latent_proto"])
    hs = hippo_sleep.HippoSleep(args, model, N_CLASSES, CPT, TASKS, device="cpu")
    res = _run(hs, model, heads)
    other = hippo_sleep.HippoSleep(args, model, N_CLASSES, CPT, TASKS, device="cpu")
    other.load_state_dict(hs.state_dict())
    # test sets may also come as callables (built one at a time)
    again = other.evaluate(model, TASKS - 1, [lambda j=j: Images(task_classes(j), n=6, seed=10 + j) for j in range(TASKS)])
    for v in res:
        assert again[v]["acc_matrix"][-1] == res[v]["acc_matrix"][-1]
    with pytest.raises(ValueError):
        hippo_sleep.HippoSleep(make_args(sleep=True), model, N_CLASSES, CPT, TASKS, device="cpu").load_state_dict(hs.state_dict())
