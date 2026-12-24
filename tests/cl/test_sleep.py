"""
CPU tests for hippocortex.cl.sleep (the HippoCortex sleep phase).

OWNER: Hasinthaka Piyumal
"""
import pytest
import torch
import torch.nn as nn

from hippocortex.cl.sleep import NORM_VARIANTS, SLEEP_VARIANTS, DiagStats, LowRankStats, SleepPhase, downscale, fit_drift_map

D, C, PER = 16, 20, 5  # feature dim, classes, classes per task
BASE = ("class_lowrank", "class_gauss", "class_cvae")


def clusters(seed=0, n=40, noise_seed=None):
    """Well-separated class clusters, elongated along one random direction each.
    The same seed gives the same clusters; noise_seed draws other points from them (a test set)."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(C, D, generator=g) * 4
    dirs = torch.nn.functional.normalize(torch.randn(C, D, generator=g), dim=1)
    if noise_seed is not None:
        g = torch.Generator().manual_seed(noise_seed)
    y = torch.arange(C).repeat_interleave(n)
    x = centres[y] + 3 * torch.randn(len(y), 1, generator=g) * dirs[y] + 0.5 * torch.randn(len(y), D, generator=g)
    return x, y


def task(x, y, t):
    m = (y >= t * PER) & (y < (t + 1) * PER)
    return x[m], y[m]


def phase(**kw):
    kw = dict(dict(feature_dim=D, n_classes=C, rank=4, samples_per_class=30, steps=60, lr=1e-2, batch=64,
                   cvae_epochs=2, cvae_replay_per_class=10, cvae_latent_dim=4), **kw)
    return SleepPhase(**kw)


def trained_head(x, y, t, seed=0):
    """The awake result: rows of task t fitted with the CE over that task's logits only."""
    torch.manual_seed(seed)
    head = nn.Linear(D, C)
    xt, yt = task(x, y, t)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(100):
        loss = nn.functional.cross_entropy(head(xt)[:, t * PER:(t + 1) * PER], yt - t * PER)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


# ── memory traces ────────────────────────────────────────────────────────────

def test_lowrank_full_rank_reproduces_mean_and_covariance():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4000, 6, generator=g) @ torch.randn(6, 6, generator=g) + 3
    st = LowRankStats(rank=6)
    st.update(0, x)
    s = st.sample(0, 40000, g)
    torch.testing.assert_close(s.mean(0), x.mean(0), rtol=0, atol=0.08)
    torch.testing.assert_close(torch.cov(s.T), torch.cov(x.T), rtol=0.1, atol=0.1)


def test_lowrank_memory_is_rank_times_dim():
    st = LowRankStats(rank=4)
    st.update(3, torch.randn(50, D))
    held = lambda: sum(t.untyped_storage().nbytes() for t in st.store[3])  # noqa: E731
    assert st.memory_bytes() == held() == 4 * (D + 4 * D + 4 + D)
    st.transform(3, torch.eye(D), torch.zeros(D))  # the drift map re-factors the trace
    assert held() == st.memory_bytes()


def test_diag_stats_store_mean_and_population_variance():
    x = torch.randn(30, D)
    st = DiagStats()
    st.update(7, x)
    mu, var = st.get(7)
    torch.testing.assert_close(mu, x.mean(0))
    torch.testing.assert_close(var, x.var(0, unbiased=False))


# ── the sleep phase ──────────────────────────────────────────────────────────

def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="unknown sleep variants"):
        phase(variants=("class_lowrank", "dreams"))


def test_sleep_copies_new_rows_and_never_changes_the_training_head():
    x, y = clusters()
    head = trained_head(x, y, 0)
    before = {k: v.clone() for k, v in head.state_dict().items()}
    sp = phase(variants=("class_lowrank",), steps=0)
    sp.sleep(*task(x, y, 0), head, 0, PER)
    for k, v in head.state_dict().items():
        assert torch.equal(v, before[k])
    torch.testing.assert_close(sp.heads["class_lowrank"].weight[:PER], head.weight[:PER])


def test_sleep_only_trains_seen_rows():
    x, y = clusters()
    sp = phase(variants=("class_gauss",))
    unseen = sp.heads["class_gauss"].weight[PER:].detach().clone()
    sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    assert torch.equal(sp.heads["class_gauss"].weight[PER:], unseen)
    assert sp.seen == list(range(PER))


def test_labels_outside_the_task_are_rejected():
    x, y = clusters()
    sp = phase(variants=("class_gauss",))
    with pytest.raises(ValueError, match="labels must lie"):
        sp.sleep(x[:10], y[:10] + PER, trained_head(x, y, 0), 0, PER)


def class_il_acc(logits_fn, x, y, hi):
    m = y < hi
    return float((logits_fn(x[m])[:, :hi].argmax(1) == y[m]).float().mean())


def test_sleep_fixes_the_head_bias_across_tasks():
    """Tasks trained one at a time with sliced CE: the plain head is biased; the lowrank sleep head is not."""
    x, y = clusters(n=60)
    xt_, yt_ = clusters(n=20, noise_seed=5)
    sp = phase(variants=("class_lowrank", "class_gauss"), steps=150)
    head = nn.Linear(D, C)
    for t in range(C // PER):
        h_t = trained_head(x, y, t, seed=t)
        with torch.no_grad():
            head.weight[t * PER:(t + 1) * PER] = h_t.weight[t * PER:(t + 1) * PER]
            head.bias[t * PER:(t + 1) * PER] = h_t.bias[t * PER:(t + 1) * PER] + 2.0 * t  # newer tasks louder
        sp.sleep(*task(x, y, t), head, t * PER, (t + 1) * PER)
    plain = class_il_acc(head, xt_, yt_, C)
    lowrank = class_il_acc(lambda f: sp.logits("class_lowrank", f), xt_, yt_, C)
    assert lowrank > plain + 0.2, (plain, lowrank)
    assert lowrank > 0.8


def test_cvae_variant_runs_and_reports_its_elbo():
    x, y = clusters()
    sp = phase(variants=BASE)
    out0 = sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    out1 = sp.sleep(*task(x, y, 1), trained_head(x, y, 1), PER, 2 * PER)
    for out in (out0, out1):
        assert set(out) == set(BASE) | {"cvae_elbo"}
    mem = sp.memory_bytes()
    assert mem["class_gauss"] == 2 * PER * D * 2 * 4
    assert mem["class_cvae"] > mem["class_gauss"]


def test_state_dict_round_trip_resumes_identically():
    x, y = clusters()
    a = phase(variants=BASE)
    a.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    b = phase(variants=BASE, seed=123)
    b.load_state_dict(a.state_dict())
    h1 = trained_head(x, y, 1)
    # the CVAE also draws from the global torch RNG, which the harness checkpoint restores itself
    torch.manual_seed(7)
    a.sleep(*task(x, y, 1), h1, PER, 2 * PER)
    torch.manual_seed(7)
    b.sleep(*task(x, y, 1), h1, PER, 2 * PER)
    for v in BASE:
        torch.testing.assert_close(a.heads[v].weight, b.heads[v].weight)


def test_checkpoint_with_other_variants_is_refused():
    a = phase(variants=("class_gauss",))
    with pytest.raises(ValueError, match="variants"):
        phase(variants=("class_lowrank",)).load_state_dict(a.state_dict())


# ── drift compensation and oracles ───────────────────────────────────────────

def test_sdc_follows_a_uniform_drift_of_the_backbone():
    """Every feature moves by the same vector after task 0: SDC moves the stored task-0 means with it."""
    x, y = clusters()
    shift = torch.full((D,), 3.0)
    sp = phase(variants=("class_lowrank", "class_lowrank_sdc"), steps=0)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    out = sp.sleep(x1 + shift, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    assert out["sdc_shift"] == pytest.approx(shift.norm().item(), rel=1e-4)
    for c in range(PER):
        torch.testing.assert_close(sp.lowrank_sdc.store[c][0], x0[y0 == c].mean(0) + shift, rtol=0, atol=1e-4)
        torch.testing.assert_close(sp.lowrank.store[c][0], x0[y0 == c].mean(0), rtol=0, atol=1e-4)  # unchanged


def test_sdc_without_old_features_is_reported_as_skipped():
    x, y = clusters()
    sp = phase(variants=("class_lowrank_sdc",), steps=0)
    sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    assert sp.sleep(*task(x, y, 1), trained_head(x, y, 1), PER, 2 * PER)["sdc_shift"] == -1.0


def test_oracle_variants_replay_real_features():
    x, y = clusters()
    sp = phase(variants=("oracle_stale", "oracle_current"), steps=5)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER, current=(x0, y0))
    x1, y1 = task(x, y, 1)
    cur = (torch.cat([x0 + 1.0, x1]), torch.cat([y0, y1]))
    sp._current = None
    sp.sleep(x1, y1, trained_head(x, y, 1), PER, 2 * PER, current=cur)
    xs, ys = sp.replay("oracle_stale")
    assert torch.equal(torch.sort(ys).values, torch.sort(torch.cat([y0, y1])).values)
    assert len(xs) == len(x0) + len(x1)
    assert sp.memory_bytes()["oracle_stale"] == (len(x0) + len(x1)) * D * 2
    with pytest.raises(ValueError, match="oracle_current"):
        sp.sleep(*task(x, y, 2), trained_head(x, y, 2), 2 * PER, 3 * PER)


def test_sdc_state_round_trip():
    x, y = clusters()
    a = phase(variants=("class_lowrank_sdc", "oracle_stale"), steps=5)
    x0, y0 = task(x, y, 0)
    a.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    a.sleep(x1 + 1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    b = phase(variants=("class_lowrank_sdc", "oracle_stale"), seed=9)
    b.load_state_dict(a.state_dict())
    for c in range(2 * PER):
        torch.testing.assert_close(b.lowrank_sdc.store[c][0], a.lowrank_sdc.store[c][0])
        torch.testing.assert_close(b.stale[c], a.stale[c])


# ── linear drift compensation (class_lowrank_ldc) ────────────────────────────

def random_affine(seed=3):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    a = q * (1 + 0.3 * torch.rand(D, generator=g))  # rotation with per-axis scaling
    return a, torch.randn(D, generator=g)


def test_fit_drift_map_recovers_an_affine_map():
    x = torch.randn(500, D, generator=torch.Generator().manual_seed(0)) * 2
    a, b = random_affine()
    a_hat, b_hat = fit_drift_map(x, x @ a + b, ridge=1e-8)
    torch.testing.assert_close(a_hat, a, rtol=0, atol=1e-4)
    torch.testing.assert_close(b_hat, b, rtol=0, atol=1e-4)


def test_fit_drift_map_keeps_unseen_directions_as_identity():
    """Old features only span the first half of the dims: the other half must stay put, not collapse to 0."""
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(400, D)
    x[:, : D // 2] = torch.randn(400, D // 2, generator=g)
    a, _ = fit_drift_map(x, x + 1.0, ridge=0.1)
    torch.testing.assert_close(a[D // 2:, D // 2:], torch.eye(D - D // 2), rtol=0, atol=1e-6)


def test_ldc_follows_a_linear_drift_of_the_backbone_mean_and_covariance():
    x, y = clusters()
    a, b = random_affine()
    sp = phase(variants=("class_lowrank", "class_lowrank_ldc"), rank=D, steps=0, ldc_ridge=1e-8)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    out = sp.sleep(x1 @ a + b, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    assert out["ldc_fit"] == pytest.approx(0.0, abs=1e-6)
    for c in range(PER):
        xc = x0[y0 == c] @ a + b                       # where class c's features are now
        torch.testing.assert_close(sp.lowrank_ldc.store[c][0], xc.mean(0), rtol=0, atol=1e-3)
        cov = torch.cov(xc.T, correction=0)
        torch.testing.assert_close(sp.lowrank_ldc.covariance(c), cov, rtol=0, atol=1e-3)
        torch.testing.assert_close(sp.lowrank.store[c][0], x0[y0 == c].mean(0), rtol=0, atol=1e-4)  # unchanged


def test_ldc_without_old_features_is_reported_as_skipped():
    x, y = clusters()
    sp = phase(variants=("class_lowrank_ldc",), steps=0)
    sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    assert sp.sleep(*task(x, y, 1), trained_head(x, y, 1), PER, 2 * PER)["ldc_fit"] == -1.0


def test_ldc_state_round_trip():
    x, y = clusters()
    a = phase(variants=("class_lowrank_ldc",), steps=5)
    x0, y0 = task(x, y, 0)
    a.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    a.sleep(x1 * 1.1 + 1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    b = phase(variants=("class_lowrank_ldc",), seed=9)
    b.load_state_dict(a.state_dict())
    for c in range(2 * PER):
        for ta, tb in zip(a.lowrank_ldc.store[c], b.lowrank_ldc.store[c]):
            torch.testing.assert_close(ta, tb)


LDC_ALL = ("class_lowrank_ldc", "class_lowrank_ldc_scale", "class_lowrank_ldc_strong", "class_lowrank_ldc_strong_scale",
           "class_lowrank_ldc_mean", "class_lowrank_ldc_weak", "class_lowrank_ldc_resid",
           "class_lowrank_ldc_resid_half")


def test_ldc_mean_moves_the_mean_through_the_map_and_keeps_the_covariance():
    """The ablation: the mean follows the affine drift exactly as in class_lowrank_ldc, the covariance stays as stored."""
    x, y = clusters()
    a, b = random_affine()
    sp = phase(variants=("class_lowrank_ldc", "class_lowrank_ldc_mean"), rank=D, steps=0, ldc_ridge=1e-8)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    st = sp.ldc["class_lowrank_ldc_mean"]
    cov_before = {c: st.covariance(c).clone() for c in range(PER)}
    x1, y1 = task(x, y, 1)
    sp.sleep(x1 @ a + b, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    for c in range(PER):
        torch.testing.assert_close(st.store[c][0], sp.lowrank_ldc.store[c][0], rtol=0, atol=1e-4)
        torch.testing.assert_close(st.store[c][0], (x0[y0 == c] @ a + b).mean(0), rtol=0, atol=1e-3)
        torch.testing.assert_close(st.covariance(c), cov_before[c])


def test_ldc_weak_uses_its_own_ridge_and_fits_at_least_as_well():
    """A noisy drift: the weak-ridge map is fitted with ldc_weak_ridge and leaves a residual no larger than the base map."""
    x, y = clusters()
    a, b = random_affine()
    g = torch.Generator().manual_seed(5)
    sp = phase(variants=("class_lowrank_ldc", "class_lowrank_ldc_weak"), steps=0, ldc_ridge=0.1, ldc_weak_ridge=0.01)
    assert sp.ldc_ridges["weak"] == 0.01
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    new = x1 @ a + b + 0.3 * torch.randn(x1.shape, generator=g)
    out = sp.sleep(new, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    assert 0 <= out["ldc_fit_weak"] <= out["ldc_fit"] + 1e-6
    a_weak, b_weak = fit_drift_map(x1, new, ridge=0.01)
    torch.testing.assert_close(sp.ldc["class_lowrank_ldc_weak"].store[0][0], x0[y0 == 0].mean(0) @ a_weak + b_weak,
                               rtol=0, atol=1e-3)


def test_ldc_scale_follows_a_global_rescale_and_keeps_the_class_shape():
    """Features scale by 0.5 and shift: the _scale mean follows the map, its covariance is the old one times 0.25."""
    x, y = clusters()
    shift = torch.full((D,), 2.0)
    sp = phase(variants=("class_lowrank_ldc_scale",), rank=D, steps=0, ldc_ridge=1e-8)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    cov_before = {c: sp.ldc["class_lowrank_ldc_scale"].covariance(c).clone() for c in range(PER)}
    x1, y1 = task(x, y, 1)
    out = sp.sleep(0.5 * x1 + shift, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    assert out["ldc_scale"] == pytest.approx(0.25, rel=1e-4)
    st = sp.ldc["class_lowrank_ldc_scale"]
    for c in range(PER):
        torch.testing.assert_close(st.store[c][0], 0.5 * x0[y0 == c].mean(0) + shift, rtol=0, atol=1e-3)
        torch.testing.assert_close(st.covariance(c), 0.25 * cov_before[c], rtol=1e-4, atol=1e-5)


def test_ldc_scale_does_not_squash_old_classes_into_the_new_task_subspace():
    """The new task's features collapse onto a few directions (its classes forming clusters): the map pushes the old
    covariances into them, the _scale variant only scales them."""
    x, y = clusters()
    g = torch.Generator().manual_seed(4)
    proj = torch.linalg.qr(torch.randn(D, 3, generator=g))[0]
    proj = proj @ proj.T * 3.0                                   # rank 3, keeps the total variance in the same range
    sp = phase(variants=("class_lowrank_ldc", "class_lowrank_ldc_scale"), rank=D, steps=0, ldc_ridge=1e-3)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    shape = lambda cov: cov / cov.diagonal().sum()  # noqa: E731
    before = {c: shape(sp.ldc["class_lowrank_ldc_scale"].covariance(c)).clone() for c in range(PER)}
    x1, y1 = task(x, y, 1)
    sp.sleep(x1 @ proj, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    for c in range(PER):
        mapped = torch.linalg.matrix_rank(sp.ldc["class_lowrank_ldc"].covariance(c), rtol=1e-3)
        assert mapped <= 4, mapped                                # squashed onto the new task's directions
        torch.testing.assert_close(shape(sp.ldc["class_lowrank_ldc_scale"].covariance(c)), before[c],
                                   rtol=1e-4, atol=1e-6)


def test_strong_ridge_stays_closer_to_the_identity():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(300, D, generator=g)
    a_true, b_true = random_affine()
    y = x @ a_true + b_true + 0.5 * torch.randn(300, D, generator=g)
    eye = torch.eye(D)
    weak, _ = fit_drift_map(x, y, ridge=0.1)
    strong, _ = fit_drift_map(x, y, ridge=10.0)
    assert (strong - eye).norm() < (weak - eye).norm()


def test_all_ldc_variants_run_report_and_round_trip():
    x, y = clusters()
    a = phase(variants=LDC_ALL, steps=5)
    x0, y0 = task(x, y, 0)
    a.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    out = a.sleep(x1 * 1.1 + 1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    assert set(LDC_ALL) | {"ldc_fit", "ldc_fit_strong", "ldc_fit_weak", "ldc_scale", "ldc_resid_ratio"} <= set(out)
    assert set(a.memory_bytes()) == set(LDC_ALL)
    b = phase(variants=LDC_ALL, seed=9)
    b.load_state_dict(a.state_dict())
    for v in LDC_ALL:
        for c in range(2 * PER):
            for ta, tb in zip(a.ldc[v].store[c], b.ldc[v].store[c]):
                torch.testing.assert_close(ta, tb)


def test_checkpoint_from_before_the_ldc_variants_still_loads():
    x, y = clusters()
    a = phase(variants=("class_lowrank_ldc",), steps=5)
    a.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    state = a.state_dict()
    state["lowrank_ldc"] = state.pop("ldc")["class_lowrank_ldc"]   # the old layout
    b = phase(variants=("class_lowrank_ldc",), seed=9)
    b.load_state_dict(state)
    torch.testing.assert_close(b.lowrank_ldc.store[0][0], a.lowrank_ldc.store[0][0])


# ── synaptic downscaling ─────────────────────────────────────────────────────

def biased_head(seed=0):
    """A head whose task-1 rows are 3x longer than the task-0 rows, with unequal norms inside each task."""
    torch.manual_seed(seed)
    head = nn.Linear(D, C)
    with torch.no_grad():
        head.weight[PER:2 * PER] *= 3
        head.weight[0] *= 2
    return head


def test_downscale_wa_matches_the_new_rows_to_the_old_mean_norm_and_keeps_old_rows():
    head = biased_head()
    before = head.weight.detach().clone(), head.bias.detach().clone()
    norms = before[0].norm(dim=1)
    old, new = list(range(PER)), list(range(PER, 2 * PER))
    ratio = downscale(head, old, new, "wa")
    assert ratio == pytest.approx((norms[new].mean() / norms[old].mean()).item())
    after = head.weight.norm(dim=1)
    torch.testing.assert_close(after[new].mean(), norms[old].mean())
    torch.testing.assert_close(head.weight[:PER], before[0][:PER])       # old rows untouched
    torch.testing.assert_close(head.weight[2 * PER:], before[0][2 * PER:])  # unseen rows untouched
    # each new class logit is multiplied by one factor (weight and bias together)
    torch.testing.assert_close(head.bias[new], before[1][new] / ratio)


def test_downscale_shy_equalises_every_seen_row_and_keeps_unseen_rows():
    head = biased_head()
    before = head.weight.detach().clone()
    seen = list(range(2 * PER))
    downscale(head, seen[:PER], seen[PER:], "shy")
    after = head.weight.norm(dim=1)
    torch.testing.assert_close(after[seen], before[seen].norm(dim=1).mean().expand(len(seen)))
    torch.testing.assert_close(head.weight[2 * PER:], before[2 * PER:])
    # the direction of every row is kept
    torch.testing.assert_close(nn.functional.normalize(head.weight[seen], dim=1), nn.functional.normalize(before[seen], dim=1))


def test_downscale_rejects_an_unknown_mode():
    with pytest.raises(ValueError):
        downscale(biased_head(), [0], [1], "nope")


def test_downscaling_variants_replay_their_base_trace_and_rescale_after_training():
    x, y = clusters()
    variants = ("class_lowrank_ldc", *NORM_VARIANTS)
    sp = phase(variants=variants)
    out0 = sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    assert not any(k.endswith("_norm_ratio") for k in out0)  # nothing to align after the first task
    x1, y1 = task(x, y, 1)
    out = sp.sleep(x1 * 1.1 + 1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    for v in NORM_VARIANTS:
        assert f"{v}_norm_ratio" in out and out[f"{v}_norm_ratio"] > 0
    # the base traces are kept even though class_lowrank itself is not a variant
    assert "class_lowrank" in sp.traces and set(sp.lowrank.store) == set(range(2 * PER))
    assert set(sp.ldc) == {"class_lowrank_ldc"}
    n = {v: sp.heads[v].weight[:2 * PER].norm(dim=1) for v in NORM_VARIANTS}
    torch.testing.assert_close(n["class_lowrank_ldc_wa"][PER:].mean(), n["class_lowrank_ldc_wa"][:PER].mean())
    torch.testing.assert_close(n["class_lowrank_wa"][PER:].mean(), n["class_lowrank_wa"][:PER].mean())
    torch.testing.assert_close(n["class_lowrank_ldc_shy"], n["class_lowrank_ldc_shy"].mean().expand(2 * PER))
    mem = sp.memory_bytes()
    assert set(mem) == set(variants)
    assert mem["class_lowrank_ldc_wa"] == mem["class_lowrank_ldc_shy"] == mem["class_lowrank_ldc"]
    assert mem["class_lowrank_wa"] == sp.lowrank.memory_bytes()


def test_downscaling_variants_still_separate_the_classes():
    x, y = clusters()
    xt, yt = clusters(noise_seed=5)
    sp = phase(variants=("class_lowrank", "class_lowrank_wa", "class_lowrank_ldc_shy"))
    for t in range(2):
        xs, ys = task(x, y, t)
        sp.sleep(xs, ys, trained_head(x, y, t), t * PER, (t + 1) * PER, old_feats=xs)
    m = yt < 2 * PER
    for v in sp.variants:
        acc = (sp.logits(v, xt[m])[:, :2 * PER].argmax(1) == yt[m]).float().mean().item()
        assert acc > 0.8, (v, acc)


def test_downscaling_state_round_trip():
    x, y = clusters()
    variants = ("class_lowrank_ldc_wa", "class_lowrank_ldc_shy")
    a = phase(variants=variants, steps=5)
    a.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    a.sleep(x1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1 + 0.1)
    b = phase(variants=variants, steps=5, seed=9)
    b.load_state_dict(a.state_dict())
    for v in variants:
        torch.testing.assert_close(b.heads[v].weight, a.heads[v].weight)
    torch.testing.assert_close(b.lowrank_ldc.store[0][0], a.lowrank_ldc.store[0][0])
    x2, y2 = task(x, y, 2)
    oa = a.sleep(x2, y2, trained_head(x, y, 2), 2 * PER, 3 * PER, old_feats=x2)
    ob = b.sleep(x2, y2, trained_head(x, y, 2), 2 * PER, 3 * PER, old_feats=x2)
    assert oa == pytest.approx(ob)


# ── residual covariance of the drift map ─────────────────────────────────────

def test_ldc_resid_adds_the_residual_covariance_of_the_map():
    """A linear drift plus independent noise: the map explains the linear part; _resid adds the noise
    covariance to A^T C A, _resid_half half of it, and the plain map adds nothing."""
    x, y = clusters()
    g = torch.Generator().manual_seed(1)
    a_true = torch.eye(D) + 0.1 * torch.randn(D, D, generator=g)
    variants = ("class_lowrank_ldc", "class_lowrank_ldc_resid", "class_lowrank_ldc_resid_half")
    sp = phase(variants=variants, rank=D, steps=0, ldc_ridge=1e-8)
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    c_before = sp.lowrank_ldc.covariance(0).clone()
    old_traces = torch.stack([sp.lowrank_ldc.covariance(c).diagonal().sum() for c in range(PER)])
    x1, y1 = task(x, y, 1)
    noise = 0.3 * torch.randn(x1.shape, generator=g)
    new1 = x1 @ a_true + 1 + noise
    out = sp.sleep(new1, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)
    a, b = fit_drift_map(x1, new1, 1e-8)
    e = new1 - (x1 @ a + b)
    e = e - e.mean(0)
    s_e = e.T @ e / (len(e) - 1)
    base = a.T @ c_before @ a
    tol = dict(atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(sp.ldc["class_lowrank_ldc"].covariance(0), base, **tol)
    torch.testing.assert_close(sp.ldc["class_lowrank_ldc_resid"].covariance(0), base + s_e, **tol)
    torch.testing.assert_close(sp.ldc["class_lowrank_ldc_resid_half"].covariance(0), base + s_e / 2, **tol)
    # the means move the same way in all three
    for v in variants[1:]:
        torch.testing.assert_close(sp.ldc[v].store[0][0], sp.ldc["class_lowrank_ldc"].store[0][0])
    # trace of S_e against the mean trace of the old classes before the move
    expected = (s_e.diagonal().sum() / old_traces.mean()).item()
    assert out["ldc_resid_ratio"] == pytest.approx(expected, rel=0.05)


def test_ldc_resid_is_wider_than_the_plain_map_for_every_old_class():
    x, y = clusters()
    sp = phase(variants=("class_lowrank_ldc", "class_lowrank_ldc_resid"), steps=5)
    for t in range(3):
        xs, ys = task(x, y, t)
        g = torch.Generator().manual_seed(t)
        sp.sleep(xs * 0.8 + 0.2 * torch.randn(xs.shape, generator=g), ys, trained_head(x, y, t), t * PER, (t + 1) * PER,
                 old_feats=xs)
    for c in range(2 * PER):
        tr = {v: sp.ldc[v].store[c][2].sum() + sp.ldc[v].store[c][3].sum() for v in sp.ldc}
        assert tr["class_lowrank_ldc_resid"] > tr["class_lowrank_ldc"], c


# ── SLCA-style baseline: full covariance, no drift correction ────────────────

def test_class_full_keeps_the_exact_covariance_and_ignores_drift():
    x, y = clusters()
    sp = phase(variants=("class_lowrank", "class_lowrank_ldc", "class_full"))
    x0, y0 = task(x, y, 0)
    sp.sleep(x0, y0, trained_head(x, y, 0), 0, PER)
    x1, y1 = task(x, y, 1)
    sp.sleep(x1 + 2, y1, trained_head(x, y, 1), PER, 2 * PER, old_feats=x1)  # the backbone moved by +2
    for c in range(PER):
        xc = x0[y0 == c]
        torch.testing.assert_close(sp.full.store[c][0], xc.mean(0), rtol=0, atol=1e-4)
        torch.testing.assert_close(sp.full.covariance(c), torch.cov(xc.T, correction=0), rtol=1e-3, atol=1e-3)
    assert (sp.ldc["class_lowrank_ldc"].store[0][0] - sp.full.store[0][0]).norm() > 1  # only HippoCortex follows
    mem = sp.memory_bytes()
    assert mem["class_full"] == 4 * 2 * PER * (D + D * (D + 1) // 2) > mem["class_lowrank"]


def test_class_full_state_round_trip_and_old_checkpoints():
    x, y = clusters()
    sp = phase(variants=("class_lowrank", "class_full"))
    sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    other = phase(variants=("class_lowrank", "class_full"))
    other.load_state_dict(sp.state_dict())
    for a, b in zip(sp.replay("class_full"), other.replay("class_full")):
        torch.testing.assert_close(a, b)
    old = phase(variants=("class_lowrank",))
    state = old.state_dict()
    del state["full"]  # written before class_full existed
    phase(variants=("class_lowrank",)).load_state_dict(state)
