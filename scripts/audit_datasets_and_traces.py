"""Offline Stage 1 audits. Run with --synthetic or --data-root DATA."""
import argparse
import hashlib
import ast
from collections import Counter
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hippocortex.data import imagenet_r as ir, split_cifar100 as cf

from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.cl.stats_buffer import StatsBuffer
from hippocortex.cl.sleep import LowRankStats
from hippocortex.models.swr_generator import SWRGenerator

BASE = ROOT / "baselines/inf-ssm"


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Labels:
    def __init__(self, targets):
        self.targets = targets

    def __getitem__(self, index):
        return index, self.targets[index]


def saved_split(root, temp, seed):
    directory = root or Path(temp)
    if root and not cf.is_available(root):
        directory = root / "cifar100"
    name = "task_split.json" if seed == 42 else f"task_split_seed{seed}.json"
    path = directory / name
    groups = cf.get_task_classes(seed, 20, "random")
    if root is None:
        cf._write_task_split(directory, groups, seed)
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf8"))
    check(saved == {str(i): labels for i, labels in groups.items()}, f"stale split: {path}")
    return name


def cifar(root, seed):
    bases = []
    if root:
        if not cf.is_available(root):
            root = root / "cifar100"
        for train, count in [(True, 500), (False, 100)]:
            targets = datasets.CIFAR100(root, train=train).targets
            check(Counter(targets) == dict.fromkeys(range(100), count), "CIFAR counts")
            bases.append(Labels(targets))
    else:
        bases.append(Labels(list(range(100)) * 2))
    for tasks in (10, 20):
        k = 100 // tasks
        for mode in ("natural", "random"):
            groups = cf.get_task_classes(seed, tasks, mode)
            for s in (seed, seed + 1):
                actual = cf.get_task_classes(s, tasks, mode)
                expected = list(range(100)) if mode == "natural" else np.random.default_rng(s).permutation(100).tolist()
                check(actual == {i: expected[i*k:(i+1)*k] for i in range(tasks)}, mode)
                if s == seed:
                    check(groups == actual, "unstable class order")
            for classes in groups.values():
                for base in bases:
                    ds = cf._TaskDataset(base, classes)
                    counts = Counter()
                    for i in range(len(ds)):
                        index, label = ds[i]
                        check(0 <= label < k and classes[label] == base.targets[index], "local label")
                        counts[label] += 1
                    check(counts == dict.fromkeys(range(k), len(base.targets)//100), "task counts")
    return "10x10 and 20x5, both orders"


def manifests(root):
    paths = {}
    counts = {}
    for split, file in ir.MAMBA_CL_SPLIT_FILES.items():
        rows = file.read_text().splitlines()
        paths[split] = set(rows)
        check(len(rows) == len(paths[split]), f"duplicate {split} image")
        counts[split] = Counter()
        for row in rows:
            folder, name = row.split("/")
            check(len(folder) == 9 and folder.startswith("n") and folder[1:].isdigit(), row)
            check(name not in ("", ".", "..") and "\\" not in name and name == name.strip(), row)
            counts[split][folder] += 1
    check(paths["train"].isdisjoint(paths["val"]), "image leakage")
    labels = sorted(counts["train"])
    check(len(labels) == 200 and labels == sorted(counts["val"]), "class coverage")
    if root:
        folder = datasets.ImageFolder(ir.image_dir(root))
        check(folder.classes == labels, "folder labels")
        local = {Path(p).relative_to(folder.root).as_posix() for p, _ in folder.samples}
        listed = paths["train"] | paths["val"]
        check(local == listed, f"{len(local-listed)} unlisted and {len(listed-local)} missing images")
        ir.mamba_cl_partition(folder)
    for split, expected in (("train", 24000), ("val", 6000)):
        check(len(paths[split]) == expected, f"{split}: expected {expected} paths")
    return {wnid: dict(label=i, train=counts["train"][wnid], val=counts["val"][wnid])
            for i, wnid in enumerate(labels)}


def folders(root, temp, name, classes, samples):
    if root:
        return root / name if (root / name).is_dir() else root
    path = Path(temp) / name
    for i in range(classes):
        directory = path / f"{i:03}"
        directory.mkdir(parents=True)
        for j in range(samples):
            (directory / f"{j}.jpg").touch()
    return path


def image_labels():
    # Use paths as sample IDs to exercise __getitem__ without decoding images.
    targets = list(range(200)) * 2
    folder = SimpleNamespace(targets=targets, samples=list(enumerate(targets)), loader=int)
    selected = list(range(399, 199, -1))
    for protocol in ("inf_ssm", "mamba_cl"):
        for classes in ir.get_task_classes(protocol).values():
            view = ir._TaskDataset(folder, selected, classes, int)
            expected = sorted((200 + label, local) for local, label in enumerate(classes))
            check([view[i] for i in range(len(view))] == expected, f"{protocol} remapping")
    return "All 200 labels in both protocols"


def image_tasks():
    for protocol, tasks in (("inf_ssm", 10), ("mamba_cl", 20)):
        width = 200 // tasks
        for seed in (None, 17):
            groups = ir.get_task_classes(protocol, seed=seed)
            order = np.arange(200)
            if protocol == "mamba_cl":
                rng = np.random.Generator(np.random.PCG64(2024 if seed is None else seed))
                rng.shuffle(order)
            expected = order.reshape(tasks, width).tolist()
            check(groups == dict(enumerate(expected)), f"{protocol} class order, seed={seed}")
    return "Natural 10x20 and PCG64 20x10"


def imagenet(root, temp):
    data = datasets.ImageFolder(folders(root, temp, "imagenet-r", 200, 2))
    check(len(data.classes) == 200, "expected 200 folders")
    return verify_partition(len(data))


def verify_partition(n):
    generator = torch.Generator().manual_seed(0)
    order = torch.randperm(n, generator=generator)
    b = int(.8*n)
    pool = order[:b][torch.randperm(b, generator=generator)]
    t = int(.9*b)
    expected = dict(train=pool[:t].tolist(), val=pool[t:].tolist(), test=order[b:].tolist())
    check(ir.inf_ssm_partition(n) == expected == ir.inf_ssm_partition(n), "seed-0 split")
    counts = {k: len(v) for k, v in expected.items()}
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    return dict(counts, index_sha256=hashlib.sha256(encoded).hexdigest())


def caltech(root, temp, baseline):
    path = folders(root, temp, "256_ObjectCategories", 257, 1)
    dataset = baseline["SeqCaltech256"](10, root=str(path))
    check(len(dataset.classes) >= 250 and dataset.num_classes == 250, "Caltech classes")
    retained = np.flatnonzero(np.asarray(dataset.targets) < 250)
    np.testing.assert_array_equal(dataset.partition_idx, retained)
    assigned = []
    for i in range(10):
        dataset.set_task(i)
        assigned.extend(dataset.cur_task_idx.tolist())
        expected = list(range(i*25, (i+1)*25))
        check(list(dataset.task_classes[i]) == expected, f"task {i}")
        check(sorted(set(np.asarray(dataset.targets)[dataset.cur_task_idx])) == expected, "task labels")
    check(sorted(assigned) == retained.tolist(), "Caltech image coverage")
    return {"selected": len(dataset.partition_idx), "total": len(dataset.targets)}


def transforms(baseline):
    names = dict(auto_augment="aa", interpolation="train_interpolation",
                 re_prob="reprob", re_mode="remode", re_count="recount")
    args = {names.get(k, k): v for k, v in cf.INF_SSM_TRANSFORM.items()}
    tree = ast.parse((BASE / "train_eval.py").read_text(encoding="utf8"))
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            key = node.args[0].value.lstrip("-")
            if key in args:
                defaults[key] = ast.literal_eval(next(x.value for x in node.keywords if x.arg == "default"))
    check(args == defaults, "Inf-SSM defaults")
    for train in (False, True):
        reference = baseline["build_transform"](train, SimpleNamespace(dataset="cifar100", **defaults))
        check(str(reference) == str(cf._inf_ssm_transform(train)), f"transform train={train}")
    return args


def buffer_audit():
    sizes = {}
    for dtype in (torch.float16, torch.float32, torch.float64):
        x = torch.arange(24, dtype=dtype).reshape(6, 4)
        buf = StatsBuffer()
        buf.update(0, x[:1])
        check(not buf.get_stats(0)[1].any(), "singleton variance")
        for task in (0, 1, 1):
            buf.update(task, x)
            mean, variance = buf.get_stats(task)
            torch.testing.assert_close(mean, x.double().mean(0).to(dtype))
            torch.testing.assert_close(variance, x.double().var(0, unbiased=False).to(dtype))
            check(buf.memory_bytes() == (task+1)*8*x.element_size(), str(dtype))
        before = buf.memory_bytes()
        buf.update(1, x[:1])
        check(buf.task_ids() == [0, 1] and buf.memory_bytes() == before, "overwrite accounting")
        torch.testing.assert_close(buf.get_stats(0)[0], x.mean(0))
        torch.testing.assert_close(buf.get_stats(1)[0], x[0])
        torch.testing.assert_close(buf.get_stats(1)[1], torch.zeros_like(x[0]))
        sizes[str(dtype)] = before
    return sizes


def covariance_audit():
    x = torch.randn(96, 24, generator=torch.Generator().manual_seed(37))
    x[:, 1] += 2 * x[:, 0]
    centered = x - x.mean(0)
    expected = centered.T @ centered / len(x)
    for rank in (16, 24):
        trace = LowRankStats(rank)
        trace.update(0, x)
        actual = trace.covariance(0)
        torch.testing.assert_close(actual.diagonal(), expected.diagonal())
        check(torch.linalg.eigvalsh(actual).min() >= -1e-5, "negative covariance eigenvalue")
        if rank == 24:
            torch.testing.assert_close(actual, expected)
    return "Rank 16 preserves diagonal, full rank recovers covariance"


def scaling():
    d, rank = 384, 16
    trace = LowRankStats(rank)
    trace.update(0, torch.randn(100, d))
    payload = sum(t.numel()*t.element_size() for t in trace.store[0])
    check(payload == 4*(2*d + d*rank + rank), "PPCA payload")
    backing = sum(t.untyped_storage().nbytes() for t in trace.store[0])
    buf = StatsBuffer()
    rows = []
    for tasks in range(1, 26):
        buf.update(tasks-1, torch.zeros(1, d))
        model = SWRGenerator(d, n_tasks=tasks)
        params = sum(p.numel()*p.element_size() for p in model.parameters())
        c = 10*tasks
        rows.append(dict(classes=c, stats=buf.memory_bytes(), generator=params,
                         ppca=c*payload, ppca_backing=c*backing, raw=c*100*d*4))
    return rows


def generator_audit(seed):
    x = torch.randn(32, 8)
    x[:, 0] = 2
    model = SWRGenerator(8, latent_dim=4, n_tasks=1)
    with torch.no_grad():
        rec, mu, logvar = model(x, 0)
        mse = (rec-x).square().mean()
        kl = (mu.square() + logvar.expm1() - logvar).mean()/2
        torch.testing.assert_close(model.elbo_loss(rec, x, mu, logvar), mse + kl)
        for beta in (0.0, 0.25, 2.0):
            weighted = model.elbo_loss(rec, x, mu, logvar, beta=beta)
            torch.testing.assert_close(weighted, mse + beta * kl)
        check(torch.isfinite(mse + kl) and kl >= 0, "invalid loss")
        for data in (x[:1], x):
            buf = StatsBuffer()
            buf.update(0, data)
            torch.manual_seed(seed)
            sample = model.sample(0, 32, buf.get_stats(0))
            torch.manual_seed(seed)
            check(sample.shape == x.shape and torch.isfinite(sample).all()
                  and torch.equal(sample, model.sample(0, 32, buf.get_stats(0))), "CVAE samples")
            trace = LowRankStats(16)
            trace.update(0, data)
            draws = trace.sample(0, 32, torch.Generator().manual_seed(seed))
            check(trace.store[0][1].shape == (8, 8) and torch.isfinite(draws).all(), "rank cap")
            torch.testing.assert_close(draws[:, 0], x[:, 0])
            if len(data) == 1:
                torch.testing.assert_close(draws, data.expand_as(draws))
    return dict(mse=mse.item(), kl=kl.item())


def checkpoint(seed):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        model = SWRGenerator(8, latent_dim=4, n_tasks=2).eval()
        stream = BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = SWRGenerator(8, latent_dim=4, n_tasks=2).eval()
        restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
        stats = (torch.arange(8).float(), torch.ones(8))
        for task in range(2):
            torch.manual_seed(seed)
            expected = model.sample(task, 16, stats)
            torch.manual_seed(seed)
            actual = restored.sample(task, 16, stats)
            check(torch.equal(actual, expected), f"checkpoint mismatch for task {task}")
    return "Identical seeded samples for both tasks"


def fidelity(seed):
    torch.manual_seed(seed)
    clusters = [torch.randn(128, 24)*.4 + offset for offset in (-2, 2)]
    x = torch.cat(clusters)
    buf = StatsBuffer()
    buf.update(0, x)
    mean, var = buf.get_stats(0)
    model = SWRGenerator(24, latent_dim=8, n_tasks=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(100):
        rec, mu, logvar = model(x, 0)
        loss = model.elbo_loss(rec, x, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ppca = LowRankStats(16)
    g = torch.Generator().manual_seed(seed)
    for i, cluster in enumerate(clusters):
        ppca.update(i, cluster)
    samples = dict(gaussian=mean + torch.randn(2048, 24)*var.sqrt(),
                   cvae=model.sample(0, 2048, (mean, var)),
                   ppca=torch.cat([ppca.sample(i, 1024, g) for i in range(2)]))
    result = {}
    centers = torch.stack([cluster.mean(0) for cluster in clusters])

    def radius(points):
        return torch.cdist(points, centers).amin(dim=1).mean()

    reference_radius = radius(x)
    for name, y in samples.items():
        error = (y.mean(0)-mean).norm()
        ratio = y.var(0, unbiased=False).sum()/var.sum()
        check(torch.isfinite(error + ratio) and ratio > 0, name)
        relative_radius = radius(y) / reference_radius
        check(torch.isfinite(relative_radius), f"{name} cluster distance")
        result[name] = dict(mean_l2=error.item(), variance_ratio=ratio.item(),
                            radius_ratio=relative_radius.item())
    return result


def cifar_pixels():
    pixel = (32, 127, 233)
    image = Image.new("RGB", (32, 32), pixel)
    for mode, mean, std in (("cifar", cf.CIFAR100_MEAN, cf.CIFAR100_STD),
                            ("imagenet", cf.IMAGENET_MEAN, cf.IMAGENET_STD)):
        expected = (torch.tensor(pixel)/255 - torch.tensor(mean)) / torch.tensor(std)
        actual = cf._build_transform("cifar", mode, train=False)(image)
        torch.testing.assert_close(actual, expected[:, None, None].expand(3, 32, 32))
    return "RGB channels and native resolution verified"


def partition_guards():
    cases = (lambda: cf.get_task_classes(n_tasks=3),
             lambda: cf.get_task_classes(class_order="unknown"),
             lambda: ir.get_task_classes(n_tasks=0),
             lambda: ir.get_task_classes(n_tasks=12),
             lambda: ir.get_task_classes(protocol="unknown"))
    for case in cases:
        try:
            case()
        except ValueError:
            continue
        raise ValueError(f"accepted invalid partition: {case}")
    return "Invalid task counts, order and protocol rejected"


def manifest_fingerprints():
    return {key: hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
            for key, path in ir.MAMBA_CL_SPLIT_FILES.items()}


def manifest_lookup():
    lists = {key: path.read_text().splitlines() for key, path in ir.MAMBA_CL_SPLIT_FILES.items()}
    names = sorted(lists["train"] + lists["val"])
    folder = SimpleNamespace(root=ROOT, samples=[(ROOT / name, 0) for name in names])
    indices = ir.mamba_cl_partition(folder)
    for split, expected in lists.items():
        check([names[i] for i in indices[split]] == expected, f"{split} lookup order")
    check(indices["test"] == indices["val"], "Mamba-CL test alias")
    return "All paths resolved in order, test aliases validation"


def imagenet_pixels():
    image = Image.fromarray(np.random.default_rng(19).integers(
        0, 256, (267, 320, 3), dtype=np.uint8))
    expected = ir.build_transform("inf_ssm", train=False)(image)
    check(expected.shape == (3, 224, 224) and torch.isfinite(expected).all(), "eval tensor")
    for protocol in ("inf_ssm", "mamba_cl"):
        for train in (True, False):
            actual = ir.build_transform(protocol, train=train, augment=False)(image)
            torch.testing.assert_close(actual, expected)
    return "Matching 224px evaluation and unaugmented training views"


def projection_geometry():
    projector = NullSpaceProjector(rank_budget=2)
    basis = torch.tensor([[1., 1., 0.], [0., 0., 1.]])
    projector.update(basis)
    matrix = projector.project(torch.eye(3))
    torch.testing.assert_close(matrix, matrix.T)
    torch.testing.assert_close(matrix @ matrix, matrix)
    torch.testing.assert_close(projector.project(basis), torch.zeros_like(basis))
    free = torch.tensor([[1., -1., 0.]])
    torch.testing.assert_close(projector.project(free), free)
    return "Symmetric, idempotent and preserves the free direction"


def projection_rank():
    projector = NullSpaceProjector(rank_budget=2)
    eye = torch.eye(4)
    projector.update(torch.zeros_like(eye))
    check(projector.current_rank == 0 and projector.feature_dim is None, "empty basis")
    projector.update(torch.stack([eye[0], .05 * eye[1]]))
    check(projector.current_rank == 1 and projector.feature_dim == 4, "energy cutoff")
    projector.update(eye[1:2])
    projector.update(eye[2:])
    check(projector.current_rank == 2, "rank budget")
    torch.testing.assert_close(projector.project(eye), torch.diag(torch.tensor([0., 0., 1., 1.])))
    return "Zero input, 99% energy cutoff and two-direction budget"


def projection_inputs():
    projector = NullSpaceProjector(rank_budget=1)
    projector.update(torch.eye(3)[:1])
    for dtype in (torch.float32, torch.float64):
        grad = torch.arange(12, dtype=dtype).reshape(3, 4).T
        original = grad.clone()
        expected = grad.clone()
        expected[:, 0] = 0
        torch.testing.assert_close(projector.project(grad), expected)
        torch.testing.assert_close(grad, original)
    try:
        projector.project(torch.ones(2, 4))
    except ValueError:
        return "Noncontiguous gradients preserved, feature mismatch rejected"
    raise ValueError("accepted incompatible gradient width")


def trace_transport():
    g = torch.Generator().manual_seed(18)
    x = torch.randn(64, 6, generator=g)
    a = torch.eye(6) + .1 * torch.randn(6, 6, generator=g)
    b = torch.arange(6).float()
    noise = .05 * torch.eye(6)
    trace = LowRankStats(rank=6)
    trace.update(0, x)
    trace.transform(0, a, b, extra_cov=noise)
    mapped = x @ a + b
    torch.testing.assert_close(trace.store[0][0], mapped.mean(0))
    torch.testing.assert_close(trace.covariance(0), torch.cov(mapped.T, correction=0) + noise)
    return "Affine mean and covariance with additive noise"


def trace_relocation():
    trace = LowRankStats(rank=3)
    g = torch.Generator().manual_seed(55)
    for label in (0, 1):
        trace.update(label, torch.randn(64, 8, generator=g))
    before = trace.covariance(0)
    untouched = [t.clone() for t in trace.store[1]]
    target = torch.linspace(-1, 1, 8)
    trace.move(0, target, cov_scale=.25)
    torch.testing.assert_close(trace.store[0][0], target)
    torch.testing.assert_close(trace.covariance(0), .25 * before)
    for actual, expected in zip(trace.store[1], untouched):
        torch.testing.assert_close(actual, expected)
    return "Quarter covariance with neighboring class unchanged"


def cvae_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(28)
        model = SWRGenerator(8, latent_dim=4, n_tasks=2)
        x = torch.randn(16, 8)
        rec, mu, logvar = model(x, 1)
        model.elbo_loss(rec, x, mu, logvar).backward()
        for name, parameter in model.named_parameters():
            check(parameter.grad is not None and torch.isfinite(parameter.grad).all(), name)
        grad = model.task_embedding.weight.grad
        check(grad[0].count_nonzero() == 0 and grad[1].norm() > 0, "task gradient leakage")
    return "Finite gradients and isolated embedding rows"


def ppca_sampling():
    trace = LowRankStats(rank=4)
    trace.update(0, torch.randn(80, 12, generator=torch.Generator().manual_seed(81)))
    g = torch.Generator().manual_seed(12)
    state = torch.get_rng_state()
    first = trace.sample(0, 32, g)
    second = trace.sample(0, 32, g)
    replay = trace.sample(0, 32, g.manual_seed(12))
    check(torch.equal(first, replay) and not torch.equal(first, second), "generator sequence")
    check(torch.equal(state, torch.get_rng_state()), "global RNG consumed")
    return "Repeatable draws without global RNG changes"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    if args.out_md and args.out_json:
        md, js = args.out_md, args.out_json
        if md.resolve() == js.resolve() or (md.exists() and js.exists() and md.samefile(js)):
            parser.error("--out-md and --out-json must use distinct files")
    for path in (args.out_md, args.out_json):
        if path and (path.is_dir() or not path.parent.is_dir()):
            parser.error(f"expected a file in an existing directory: {path}")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    baseline = runpy.run_path(str(BASE / "cl_datasets.py"))
    root = args.data_root
    audits = {
        "PPCA sampling": ppca_sampling,
        "CVAE gradients": cvae_gradients,
        "Trace relocation": trace_relocation,
        "Trace transport": trace_transport,
        "Projection inputs": projection_inputs,
        "Projector rank": projection_rank,
        "Projection geometry": projection_geometry,
        "ImageNet-R pixels": imagenet_pixels,
        "Manifest lookup": manifest_lookup,
        "Manifest fingerprints": manifest_fingerprints,
        "Partition guards": partition_guards,
        "CIFAR pixels": cifar_pixels,
        "StatsBuffer": buffer_audit,
        "PPCA covariance": covariance_audit,
        "Scaling": scaling,
        "Generator": lambda: generator_audit(args.seed),
        "CVAE checkpoint": lambda: checkpoint(args.seed),
        "Fidelity": lambda: fidelity(args.seed),
        "Saved CIFAR split": lambda: saved_split(root, temp, args.seed),
        "CIFAR": lambda: cifar(root, args.seed),
        "Mamba-CL": lambda: manifests(root),
        "Split rounding": lambda: verify_partition(257),
        "ImageNet-R tasks": image_tasks,
        "ImageNet-R labels": image_labels,
        "ImageNet-R": lambda: imagenet(root, temp),
        "Caltech": lambda: caltech(root, temp, baseline),
        "Transforms": lambda: transforms(baseline),
    }
    results = {}
    packages = {name: version(name) for name in ("torch", "torchvision", "numpy", "timm")}
    mode = "synthetic" if args.synthetic else "local"
    rows = [f"# Stage 1 audit ({mode}, seed {args.seed})", "",
            ", ".join(f"{key} {value}" for key, value in packages.items()), "",
            "| Audit | Status | Details |", "|---|---|---|"]
    with TemporaryDirectory() as temp:
        for name, audit in audits.items():
            try:
                value = audit()
                detail = str(value) if name != "Mamba-CL" else "200 classes, disjoint paths"
                if name == "Fidelity":
                    detail = "Finite moments and positive variance (see below)"
                if name == "Scaling":
                    detail = f"10-250 classes, {value[0]['ppca']//10} bytes/class PPCA"
                status = "PASS" if value is not None else "SKIP"
                if value is None:
                    detail = "No saved split for this seed"
            except Exception as error:
                status, value = "FAIL", repr(error)
                detail = value
            results[name] = dict(status=status, result=value)
            rows.append(f"| {name} | {status} | {detail.replace('|', '/')} |")
    if results["Scaling"]["status"] == "PASS":
        rows.extend(["", "## Replay memory in bytes", "",
                     "| Classes | Buffer + CVAE | PPCA payload | PPCA backing | Raw features |",
                     "|---:|---:|---:|---:|---:|"])
        for point in results["Scaling"]["result"]:
            combined = point["stats"] + point["generator"]
            rows.append(f"| {point['classes']} | {combined:,} | {point['ppca']:,} "
                        f"| {point['ppca_backing']:,} | {point['raw']:,} |")
    if results["Fidelity"]["status"] == "PASS":
        rows.extend(["", "## Two-cluster replay", "",
                     "| Method | Mean L2 | Variance ratio | Radius ratio |", "|---|---:|---:|---:|"])
        for method, metrics in results["Fidelity"]["result"].items():
            rows.append(f"| {method} | {metrics['mean_l2']:.5f} | {metrics['variance_ratio']:.5f} | {metrics['radius_ratio']:.5f} |")
    report = "\n".join(rows) + "\n"
    print(report)
    if args.out_md:
        args.out_md.write_text(report, encoding="utf8")
    if args.out_json:
        args.out_json.write_text(json.dumps(dict(seed=args.seed, synthetic=args.synthetic,
                                                 packages=packages, audits=results), indent=2, allow_nan=False), encoding="utf8")
    return int(any(item["status"] == "FAIL" for item in results.values()))


if __name__ == "__main__":
    sys.exit(main())
