"""
CPU tests for hippocortex.cl.sleep (the HippoCortex sleep phase).

OWNER: Hasinthaka Piyumal
"""
import pytest
import torch
import torch.nn as nn

from hippocortex.cl.sleep import SLEEP_VARIANTS, DiagStats, LowRankStats, SleepPhase

D, C, PER = 16, 20, 5  # feature dim, classes, classes per task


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
    assert st.memory_bytes() == 4 * (D + 4 * D + 4 + D)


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
    sp = phase(variants=SLEEP_VARIANTS)
    out0 = sp.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    out1 = sp.sleep(*task(x, y, 1), trained_head(x, y, 1), PER, 2 * PER)
    for out in (out0, out1):
        assert set(out) == set(SLEEP_VARIANTS) | {"cvae_elbo"}
    mem = sp.memory_bytes()
    assert mem["class_gauss"] == 2 * PER * D * 2 * 4
    assert mem["class_cvae"] > mem["class_gauss"]


def test_state_dict_round_trip_resumes_identically():
    x, y = clusters()
    a = phase(variants=SLEEP_VARIANTS)
    a.sleep(*task(x, y, 0), trained_head(x, y, 0), 0, PER)
    b = phase(variants=SLEEP_VARIANTS, seed=123)
    b.load_state_dict(a.state_dict())
    h1 = trained_head(x, y, 1)
    # the CVAE also draws from the global torch RNG, which the harness checkpoint restores itself
    torch.manual_seed(7)
    a.sleep(*task(x, y, 1), h1, PER, 2 * PER)
    torch.manual_seed(7)
    b.sleep(*task(x, y, 1), h1, PER, 2 * PER)
    for v in SLEEP_VARIANTS:
        torch.testing.assert_close(a.heads[v].weight, b.heads[v].weight)


def test_checkpoint_with_other_variants_is_refused():
    a = phase(variants=("class_gauss",))
    with pytest.raises(ValueError, match="variants"):
        phase(variants=("class_lowrank",)).load_state_dict(a.state_dict())
