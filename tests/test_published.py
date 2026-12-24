"""The rebuilt published models: formulas against hand calculations, and the same rules as for all other methods."""
import math
import shutil

import numpy as np
import pytest
import torch
from torch.distributions import Normal, StudentT, kl_divergence

from evaluation.calibration import rescale
from experiments.measure_complexity import fused_answer
from experiments.run_experiments import GROUPS, REPORTED
from losses.label_space import SPACES, aggregate
from models.backbone import DualEncoder, Tokens
from models.baselines import BaselineModel
from models.build import build_model
from models.encoders import PrecomputedTokens
from models.published import (
    FUSED_CE, JOINT_SHARE, PUBLISHED, AnchorFusion, ClassProxies, Club, Focus, attend, central_moments, class_relation, correlation_loss, fuse_students, grounding,
    js_logits, kl_rows, multi_kernel_mmd, nig_nll, prototype_loss, rows_of_tokens, student_nll, student_t,
)
from models.uncertainty_fusion import SoftmaxOpinion
from tests.conftest import DEVICE
from tests.test_models import CFG, CPU, TASKS, make_batch
from training.anchor import anchored, build_views
from training.engine import fit, train_step
from training.gradient_balancing import TaskBalancer
from training.objective import Objective
from training.retina_dataset import TokenSource
from training.train_multimodal import run, run_folder
from utils.common import read_json, seed_everything
from utils.config import apply_overrides, load_config, resolve

WIDTH, DIM = 48, 32


def token_batch(seed=0):
    """The eyes of make_batch as cached tokens; the last token of every image is the vector of an anchor, which only FOCUS reads."""
    g = torch.Generator().manual_seed(seed)
    batch = make_batch(seed)
    batch["fundus"] = torch.randn(6, 17, WIDTH, generator=g) * batch["available"][:, 0, None, None]
    batch["oct"] = torch.randn(6, 3, 10, WIDTH, generator=g) * batch["slice_mask"][:, :, None, None]
    return batch


def model_of(kind, dropout=0.0):
    torch.manual_seed(0)
    encoder = DualEncoder(PrecomputedTokens(WIDTH), PrecomputedTokens(WIDTH), DIM)
    cfg = CFG | {"fusion": kind, "dropout": dropout, "stage1": ""}
    from models.published import MODELS
    model = MODELS[kind](encoder, TASKS, cfg)
    if kind == "focus":
        for p in model.anchor.parameters():
            torch.nn.init.normal_(p, std=0.3)
    return model


def without_last_token(batch):
    return batch | {"fundus": batch["fundus"][:, :-1], "oct": batch["oct"][:, :, :-1]}


def settings_of(kind):
    """What the runs of a model change in the configuration, besides the losses of RetinaHMF-Net."""
    return {"model.fusion": kind} | (REPORTED if kind == "eyemost" else {})


def inputs_for(kind, batch):
    return batch if kind == "focus" else without_last_token(batch)


def show(batch, keep):
    """The same eyes with only some of their images, as store.batch would give them."""
    keep = keep & batch["shown"]
    slices = batch["slice_mask"] & keep[:, 1:]
    return batch | {
        "shown": keep, "available": keep.float(), "slice_mask": slices,
        "fundus": batch["fundus"] * keep[:, 0, None, None], "oct": batch["oct"] * slices[:, :, None, None],
    }


def rows_of_batch(batch, rows):
    return {k: v[rows] for k, v in batch.items()}


def same(a, b, rows=slice(None), atol=1e-4):
    return all(torch.allclose(a.tasks[t].full.prob[rows], b.tasks[t].full.prob[rows], atol=atol) for t in TASKS)


# ------------------------------------------------------------------------------------- rules of the study

@pytest.mark.parametrize("kind", PUBLISHED)
def test_every_parameter_of_a_published_model_is_trained(kind):
    model = model_of(kind)
    model.train()
    logs = train_step(model, Objective(apply_overrides(load_config(), settings_of(kind)), TASKS), TaskBalancer(TASKS), inputs_for(kind, token_batch()), 1.0, CPU)
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert all(n.startswith("anchor.") for n in frozen) and bool(frozen) == (kind == "focus")
    unused = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert unused == []
    assert all(torch.isfinite(v) for v in logs.values()) and len(logs) > 2


@pytest.mark.parametrize("kind", PUBLISHED)
def test_answers_follow_the_images_shown(kind):
    """The answer from one image of a pair equals the answer for an eye that has only this image, and nothing hidden matters."""
    model, batch = model_of(kind).eval(), inputs_for(kind, token_batch())
    with torch.no_grad():
        full = model(batch)
        for m, name in enumerate(("fundus", "oct")):
            only = torch.zeros(6, 2, dtype=torch.bool)
            only[:, m] = True
            masked = model(show(batch, only))
            for t in TASKS:
                assert torch.allclose(masked.tasks[t].full.prob, getattr(full.tasks[t], name).prob, atol=1e-4), (name, t)
        hidden = batch | {"fundus": batch["fundus"].clone(), "oct": batch["oct"].clone()}
        hidden["fundus"][5], hidden["oct"][~batch["slice_mask"]] = 50.0, 50.0  # row 5 has no photograph
        assert same(full, model(hidden))
    for t in TASKS:
        for answer in ("full", "fundus", "oct"):
            prob = getattr(full.tasks[t], answer).prob
            assert torch.allclose(prob.sum(-1), torch.ones(6), atol=1e-4)
        assert torch.allclose(full.tasks[t].oct.prob[4], torch.full((5,), 0.2))  # row 4 has no OCT


@pytest.mark.parametrize("kind", PUBLISHED)
def test_an_answer_does_not_depend_on_the_rest_of_the_batch(kind):
    model, batch = model_of(kind).eval(), inputs_for(kind, token_batch())
    with torch.no_grad():
        together = model(batch)
        for row in (2, 4, 5):
            alone = model({k: v[row : row + 1, :1] if k in ("oct", "slice_mask") else v[row : row + 1] for k, v in batch.items()})
            for t in TASKS:
                assert torch.allclose(alone.tasks[t].full.prob[0], together.tasks[t].full.prob[row], atol=1e-4), (row, t)


@pytest.mark.parametrize("kind", PUBLISHED)
def test_no_label_reaches_an_answer(kind):
    """During training too: another label may change the losses, never the probabilities."""
    model, batch = model_of(kind, dropout=0.2).train(), inputs_for(kind, token_batch())
    other = batch | {t: batch[t].roll(1, 0) for t in TASKS}
    outputs = []
    for labels in (batch, other):
        torch.manual_seed(1)
        with torch.no_grad():
            outputs.append(model(labels))
    assert same(*outputs, atol=0.0)
    assert any(not torch.equal(outputs[0].losses[k], outputs[1].losses[k]) for k in outputs[0].losses) or kind == "focus"
    assert model.eval()(batch).losses == {}


@pytest.mark.parametrize("kind", [k for k in PUBLISHED if k != "focus"])
def test_a_modality_without_labels_has_no_vote(kind):
    model, batch = model_of(kind).eval(), without_last_token(token_batch())
    model.support.set({"dr": (True, False, False), "dme": (True, True, True)})
    with torch.no_grad():
        full = model(batch)
        blind = model(batch | {"oct": batch["oct"] * 0 + 3.0})
    assert torch.allclose(full.tasks["dr"].full.prob, full.tasks["dr"].fundus.prob, atol=1e-5)
    assert torch.allclose(full.tasks["dr"].full.prob, blind.tasks["dr"].full.prob, atol=1e-5)
    assert not torch.allclose(full.tasks["dme"].full.prob[:4], blind.tasks["dme"].full.prob[:4], atol=1e-3)


@pytest.mark.parametrize("kind", PUBLISHED)
def test_the_measured_cost_belongs_to_the_answer_of_the_pair(kind):
    """measure_complexity skips the answers from each image alone; what it computes must be the stored answer from both."""
    batch = inputs_for(kind, token_batch())
    pair = rows_of_batch(batch, batch["shown"].all(1))
    model = model_of(kind).eval()
    with torch.no_grad():
        full, measured = model(pair).tasks, fused_answer(model, pair)
    for i, t in enumerate(TASKS):
        if kind == "eyemost":
            prob = measured.tasks[t].full.prob
        else:
            prob = (measured["logits"][:, model.slices[t]] if kind == "focus" else measured[i]["logits"]).softmax(-1)
        assert len(prob) > 1 and torch.allclose(prob, full[t].full.prob, atol=1e-5), t


# ----------------------------------------------------------------------------------------------- formulas

def test_eyemost_likelihoods_are_those_of_the_student_distribution():
    """The marginal of a normal-inverse-gamma distribution is a Student's t distribution, whose density PyTorch knows."""
    g = torch.Generator().manual_seed(0)
    gamma, y = torch.randn(7, 5, generator=g), torch.rand(7, 5, generator=g)
    delta, alpha, beta = (torch.rand(7, 5, generator=g) * 3 + low for low in (0.1, 1.05, 0.2))
    location, scale, freedom = student_t(gamma, delta, alpha, beta)
    expected = -StudentT(freedom, location, scale.sqrt()).log_prob(y)
    assert torch.allclose(nig_nll(y, gamma, delta, alpha, beta), expected, atol=1e-5)
    assert torch.allclose(student_nll(y, location, scale, freedom), expected, atol=1e-5)


def test_eyemost_fusion_by_hand():
    """Location weighted by the degrees of freedom, freedom of the less certain image, and the published scale."""
    u1, s1, v1 = torch.tensor([[0.0, 2.0, 1.0]]), torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[4.0, 5.0, 8.0]])
    u2, s2, v2 = torch.tensor([[1.0, 0.0, 1.0]]), torch.tensor([[2.0, 2.0, 2.0]]), torch.tensor([[6.0, 7.0, 6.0]])
    location, scale, freedom = fuse_students((u1, s1, v1), (u2, s2, v2))  # the first image has fewer degrees of freedom in two of three classes
    assert torch.allclose(location, torch.tensor([[6 / 10, 10 / 12, 1.0]]))
    assert torch.equal(freedom, v1)
    expected = 0.5 * (s1 + s2 * v2 * (v1 - 2) / (v1 * (v2 - 2)))
    assert torch.allclose(scale, expected)
    swapped = fuse_students((u2, s2, v2), (u1, s1, v1))
    assert all(torch.allclose(a, b) for a, b in zip((location, scale, freedom), swapped))


def constant_heads(model, task, rows):
    """Heads that give every row the locations of ``rows`` (B, J) and the same spread, whatever the image shows."""
    ones = torch.ones_like(rows)

    class Constant(torch.nn.Module):
        def forward(self, x):
            return rows, ones, 2 * ones, ones

    model.heads[task] = torch.nn.ModuleList([Constant(), Constant()])


@pytest.mark.parametrize("task", TASKS)
def test_eyemost_decides_for_the_class_that_its_regression_names(task):
    """Locations of exactly 0 and 1 are the optimum of its likelihoods and have to give the right class, before and after the calibration."""
    model, space = model_of("eyemost").eval(), SPACES[task]
    classes = torch.arange(6) % len(space.decision)
    locations = torch.nn.functional.one_hot(classes, len(space.decision)).float()
    constant_heads(model, task, locations)
    with torch.no_grad():
        answers = model(without_last_token(token_batch())).tasks[task]
    assert torch.equal(aggregate(answers.full.prob, space.decision).argmax(-1), classes)
    for tau in (0.25, 1.0, 2.0):
        fine, _ = rescale({f"{task}_prob": answers.full.prob.numpy()}, task, tau)
        assert np.allclose(aggregate(fine, space.decision), (locations / tau).softmax(-1).numpy(), atol=2e-3)


@pytest.mark.parametrize("task, label, own", [
    ("dr", (0,), 0), ("dr", (2,), 1), ("dr", (1, 2, 3), 1), ("dr", (4,), 2), ("dr", (0, 1, 2, 3, 4), None),
    ("dme", (3,), 0), ("dme", (0, 3, 4), 0), ("dme", (1, 2), 1), ("dme", (2,), 1), ("dme", (0, 1, 2, 3, 4), None),
])
def test_eyemost_regresses_every_class_from_every_kind_of_label(task, label, own):
    """Exact and coarse labels alike pull the location of their class to 1 and all others to 0."""
    model, count = model_of("eyemost").train(), len(SPACES[task].decision)
    y = torch.zeros(3, 5)
    y[:, list(label)] = 1.0
    gamma = [torch.full((3, count), 0.5, requires_grad=True) for _ in range(2)]
    nig = [(g, torch.ones(3, count), 2 * torch.ones(3, count), torch.ones(3, count)) for g in gamma]
    location = torch.full((3, count), 0.5, requires_grad=True)
    prob = [torch.full((3, count), 1.0 / count)] * 3
    allowed = y @ model.get_buffer(f"members_{task}").T > 0
    on, pair = torch.ones(3, 2, dtype=torch.bool), torch.ones(3, dtype=torch.bool)
    model._loss(allowed, torch.ones(3), on, pair, nig, (location, torch.ones(3, count), 4 * torch.ones(3, count)), prob).backward()
    for x in (*gamma, location):
        if own is None:
            assert (x.grad == 0).all()
        else:
            others = [c for c in range(count) if c != own]
            assert (x.grad[:, own] < 0).all() and (x.grad[:, others] > 0).all()


def eyemost_loss(kind, single, unpaired=0):
    """Loss of two pairs without DR, whose images both answer ``single``, and of further eyes with one image and the same outputs."""
    n = 2 + unpaired
    allowed = torch.tensor([[True, False, False]] * n)
    nig = [(torch.zeros(n, 3), torch.ones(n, 3), 2 * torch.ones(n, 3), torch.ones(n, 3))] * 2
    pair = torch.arange(n) < 2
    prob = [torch.tensor([p] * n) for p in (single, single, (0.6, 0.4, 0.0))]
    return float(model_of(kind).train()._loss(allowed, torch.ones(n), torch.stack([torch.ones(n) > 0, pair], 1), pair, nig, student_t(*nig[0]), prob))


def test_eyemost_ranking_counts_only_correct_images():
    ranking = lambda single, kind="eyemost", **more: eyemost_loss(kind, single, **more) - eyemost_loss("eyemost_no_ranking", single, **more)
    assert math.isclose(ranking((0.9, 0.1, 0.0)), 2 * 10 * 0.3, rel_tol=1e-4)  # two images of each eye, more confident than the pair by 0.3, mean over the eyes
    assert ranking((0.1, 0.9, 0.0)) == 0  # a wrong image may be confident
    assert math.isclose(ranking((0.9, 0.1, 0.0), "eyemost_summed_ranking"), 2 * ranking((0.9, 0.1, 0.0)), rel_tol=1e-4)  # the released code adds up the two pairs
    assert math.isclose(ranking((0.9, 0.1, 0.0), unpaired=2), 0.5 * ranking((0.9, 0.1, 0.0)), rel_tol=1e-4)  # only pairs count in the mean, but they have half of the label loss


def test_eyemost_terms_keep_their_weight_against_the_answer_of_the_pair():
    """The label loss averages over all labelled eyes, so with as many unpaired eyes the pairs have half of it, and so do the own terms."""
    single = (0.9, 0.1, 0.0)
    assert math.isclose(eyemost_loss("eyemost", single, unpaired=2), 0.5 * eyemost_loss("eyemost", single), rel_tol=1e-5)
    cfg = apply_overrides(load_config(), REPORTED)
    assert 1 / (1 + 2 * cfg["loss"]["subset"]) == JOINT_SHARE == FUSED_CE  # the weight of the fused cross-entropy in the paper


def test_label_loss_of_the_reported_classes():
    """With train.partitions: decision, a label counts as the reported class around it, however fine it is."""
    objective, prob = Objective(apply_overrides(load_config(), REPORTED), TASKS), torch.tensor([[0.1, 0.15, 0.2, 0.25, 0.3]])
    for task, label, block in (("dr", (2,), (1, 2, 3)), ("dr", (1, 2, 3), (1, 2, 3)), ("dr", (4,), (4,)), ("dme", (3,), (0, 3, 4)), ("dme", (1, 2), (1, 2))):
        y = torch.zeros(1, 5)
        y[:, list(label)] = 1.0
        loss, labelled = objective._label_loss([SoftmaxOpinion(prob)], y, objective.spaces[task], None, torch.zeros(()))
        assert labelled.item() and math.isclose(loss.item(), -math.log(prob[0, list(block)].sum()), rel_tol=1e-5)
    assert not objective._label_loss([SoftmaxOpinion(prob)], torch.ones(1, 5), objective.spaces["dr"], None, torch.zeros(()))[1].item()


def test_every_run_of_eyemost_scores_the_reported_classes(cfg):
    runs = {n: o for group in GROUPS.values() for n, o in group.items() if o.get("model.fusion", "").startswith("eyemost")}
    assert set(runs) == {"published_eyemost", "published_eyemost_10", *(f"check_eyemost_{n}" for n in ("longer", "summed", "summed_longer", "no_ranking"))}
    assert all(o["train.partitions"] == "decision" for o in runs.values())
    with pytest.raises(ValueError, match="reported classes"):
        build_model(apply_overrides(cfg, {"model.fusion": "eyemost"}), {"fundus": 8, "oct": 8})


def test_eyemost_total_by_hand():
    """Eqs. 13 to 17 for two labelled pairs, without the cross-entropy of the fused answer and the ranking."""
    g = torch.Generator().manual_seed(0)
    nig = [(torch.randn(2, 3, generator=g), *(torch.rand(2, 3, generator=g) + low for low in (0.1, 1.05, 0.2))) for _ in range(2)]
    single = [student_t(*x) for x in nig]
    fused = fuse_students(*single)
    prob = [x[0].softmax(-1) for x in (*single, fused)]
    y, yes = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]), torch.ones(2, dtype=torch.bool)
    loss = model_of("eyemost_no_ranking").train()._loss(y > 0, torch.ones(2), torch.stack([yes, yes], 1), yes, nig, fused, prob)
    nll = lambda x: -StudentT(x[2], x[0], x[1].sqrt()).log_prob(y).mean()
    expected = nll(fused)
    for (_, delta, alpha, beta), x, p in zip(nig, single, prob):
        expected = expected + nll(x) + 0.01 * (-(y * p.log()).sum(-1) * (alpha + delta + 1 / beta).mean(-1)).mean()
    assert torch.allclose(loss, expected, atol=1e-5)


def test_prototype_similarity_and_choice():
    proxies = ClassProxies(3, 8, samples=2000, top=200, seed=0).eval()
    with torch.no_grad():
        proxies.proxies.zero_()
        proxies.proxies[1, 0] = 5.0  # class 1 points along the first axis
        proxies.proxies[:, 8:] = -5.0  # small spread
    direction = torch.zeros(1, 8)
    direction[0, 0] = 1.0
    similarity = proxies.similarity(direction)
    assert similarity.argmax() == 1 and similarity[0, 1] > 0.99
    chosen, _, sample = proxies.draw(similarity.argmax(-1))
    assert torch.equal(chosen, sample) and torch.allclose(sample[0], torch.tensor([5.0] + [0.0] * 7))


def test_prototype_divergence_is_the_kl_to_the_standard_normal():
    proxies = ClassProxies(4, 6, samples=10, top=2, seed=0)
    mean, std = proxies.gaussians()
    expected = kl_divergence(Normal(mean, std), Normal(torch.zeros(6), torch.ones(6))).mean(-1).sum()  # the reduction of the released code
    assert torch.allclose(proxies.divergence(), expected, atol=1e-5)


def test_prototype_loss_by_hand():
    own, others = torch.tensor([[0.5, 0.1, 0.3], [0.2, 0.9, 0.4]]), torch.tensor([[0.0, 0.2, 0.1], [0.6, 0.3, 0.0]])
    exact = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
    assert torch.allclose(prototype_loss(own, None, exact), torch.tensor((0.2 - 0.5 + 0.3 - 0.9) / 2))
    # EDRL: the 2K - 1 = 5 other points of both modalities, the matching class of the other modality included
    expected = ((0.4 + 0.3) / 5 - 0.5 + (0.6 + 0.9) / 5 - 0.9) / 2
    assert torch.allclose(prototype_loss(own, others, exact), torch.tensor(expected))
    coarse = torch.tensor([[1.0, 0, 1.0], [1.0, 1.0, 1.0]])  # "class 0 or 2" and a missing label
    assert torch.allclose(prototype_loss(own, None, coarse), torch.tensor(0.1 - 0.5))


def test_club_bound_ends_at_zero():
    """Mutual information is not negative, so features that oppose a lagging estimator earn nothing, however long they are."""
    torch.manual_seed(0)
    club, x = Club(4, 4, hidden=16), torch.randn(8, 4)
    guess = club.net(x).detach()
    for length in (1.0, 100.0):
        against, along = (sign * length * guess.clone() for sign in (-1.0, 1.0))
        against.requires_grad_(), along.requires_grad_()
        low, high = club.bound(x, against), club.bound(x, along)
        low.backward(), high.backward()
        assert low == 0 and against.grad.abs().sum() == 0 and high > 0 and along.grad.abs().sum() > 0


@pytest.mark.parametrize("queries", [1, 7])
@pytest.mark.parametrize("hidden", [False, True])
def test_attention_follows_the_formula(queries, hidden):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(3, n, 16, generator=g) for n in (queries, 9, 9))
    bias = torch.randn(3, 9, generator=g).masked_fill(torch.arange(9) > 5, -torch.inf) if hidden else None
    expected = torch.zeros(3, queries, 16)
    for h in range(4):
        part = slice(4 * h, 4 * h + 4)
        logits = torch.einsum("bqd,bkd->bqk", q[..., part], k[..., part]) / 2.0 + (0.0 if bias is None else bias[:, None])
        expected[..., part] = logits.softmax(-1) @ v[..., part]
    assert torch.allclose(attend(q, k, v, bias, 4), expected, atol=1e-6)


def test_club_bound_never_teaches_the_estimator():
    torch.manual_seed(0)
    club, x = Club(4, 4, hidden=16), torch.randn(8, 4, requires_grad=True)
    y = x.detach().clone()
    with torch.no_grad():
        club.net[0].weight.copy_(torch.eye(16, 4)), club.net[0].bias.zero_()
        club.net[2].weight.zero_(), club.net[2].bias.zero_()
        club.net[2].weight[:, :4] = torch.eye(4)
    positive = x.clamp_min(0)  # with this estimator the guess is the positive part of x
    expected = (-0.5 * (positive - y).pow(2).sum(-1)).mean() - (-0.5 * (positive[:, None] - y[None]).pow(2).sum(-1)).mean()
    bound = club.bound(x, y)
    assert torch.allclose(bound, expected, atol=1e-5)
    bound.backward()
    assert x.grad.abs().sum() > 0 and all(p.grad is None for p in club.parameters())
    club.fit(x, y).backward()
    assert all(p.grad is not None for p in club.parameters())


def test_distillation_terms():
    logits = torch.randn(6, 4)
    assert torch.allclose(kl_rows(logits.log_softmax(-1), logits.log_softmax(-1)), torch.tensor(0.0), atol=1e-6)
    relation = class_relation(logits, 2.0)
    assert torch.allclose(relation.exp().sum(-1), torch.ones(4))
    assert torch.allclose(class_relation(3.0 * logits, 2.0), relation, atol=1e-5)  # only the direction of a column counts
    a, b = torch.randn(5, 3), torch.randn(5, 3)
    p, q = a.softmax(-1), b.softmax(-1)
    m = 0.5 * (p + q)
    expected = 0.5 * ((p * (p / m).log()).sum(-1) + (q * (q / m).log()).sum(-1))
    assert torch.allclose(js_logits(a, b), expected.mean(), atol=1e-6)


def pairs_of(kind):
    """A model, its batch and the tokens of the four eyes with both images."""
    model, batch = model_of(kind), without_last_token(token_batch())
    return model, batch, rows_of_tokens(model.encode(batch), torch.arange(4))


def own_losses(kind, t="dme"):
    """The model, its answers, its own losses before the scale, and the labels of the eyes with each image and with both."""
    model, batch, _ = pairs_of(kind)
    ask = model.network[t] if kind.startswith("edrl") else lambda key, part, on: (model.teacher if key == "both" else model.student)[t](part, on)
    _, results = model.answer_by_rows(t, model.encode(batch), batch, ask)
    usable = model.usable(t, batch)
    return model, results, model._losses(t, batch[t], usable, results), [batch[t][usable[:, m]] for m in (0, 1)], batch[t][usable.all(1)]


def test_imdr_own_losses_by_hand():
    model, results, losses, y_one, y_pair = own_losses("imdr")
    both = results["both"]
    assert torch.allclose(losses["imdr_divergence"], 0.01 * (model.teacher["dme"].divergence() + model.student["dme"].divergence()))
    bound = model.shared_images["dme"].bound(both["shared"], torch.cat(both["images"], -1)) + model.between_images["dme"].bound(*both["images"])
    assert torch.allclose(losses["imdr_mi"], 0.001 * bound)
    proxy = 0.5 * sum(prototype_loss(both["similarity"][m], None, y_pair) + prototype_loss(results[m]["similarity"][m], None, y_one[m]) for m in (0, 1))
    assert torch.allclose(losses["imdr_proxy"], proxy)


def test_imdr_without_its_bound_keeps_all_other_losses():
    whole, check = own_losses("imdr"), own_losses("imdr_no_bound")
    assert set(whole[2]) - set(check[2]) == {"imdr_mi"} and set(check[2]) < set(whole[2])
    assert not hasattr(check[0], "shared_images") and not hasattr(check[0], "between_images")
    names = {name for name, _ in check[0].named_parameters()}
    assert {n for n, _ in whole[0].named_parameters()} - names == {n for n, _ in whole[0].named_parameters() if n.startswith(("shared_images", "between_images"))}
    for kind, estimators in (("imdr", True), ("imdr_no_bound", False)):
        model, batch, _ = pairs_of(kind)
        _, losses = model.train().answers(model.encode(batch), batch)
        assert any(n.startswith("imdr_mi") for n in losses) == estimators and "imdr_proxy_dr" in losses


def test_imdr_joint_point_is_the_product_with_the_prior():
    model, _, tokens = pairs_of("imdr")
    network, seen = model.eval().teacher["dr"], []
    for m in (0, 1):
        network.mean[m].register_forward_hook(lambda module, inputs, output: seen.append(output))
        network.log_var[m].register_forward_hook(lambda module, inputs, output: seen.append(output))
    network.qkv.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    with torch.no_grad():
        network(tokens, (True, True))
    (v0, m0, v1, m1), joint = seen[:4], seen[4][:, 0]
    assert torch.allclose(joint, (m0 / v0.exp() + m1 / v1.exp()) / (1 + 1 / v0.exp() + 1 / v1.exp()), atol=1e-5)  # Eq. 14 with N(0, 1)


def test_imdr_shared_feature_starts_with_equal_shares():
    """A query that prefers nothing gives the fused sample and each image the same weight."""
    model, _, tokens = pairs_of("imdr")
    network, values = model.eval().teacher["dr"], []
    with torch.no_grad():
        network.qkv.weight[:DIM] = 0.0
        hook = network.qkv.register_forward_hook(lambda module, inputs, output: values.append(output.chunk(3, -1)[2]))
        shared = network(tokens, (True, True))["shared"]
        hook.remove()
        sample, fundus, scans = values
        of_scans = (tokens.oct_bias.softmax(-1)[:, :, None] * scans).sum(1)
        assert torch.allclose(shared, network.out((sample[:, 0] + fundus.mean(1) + of_scans) / 3), atol=1e-5)


def test_imdr_student_rebuilds_the_missing_image():
    model, _, tokens = pairs_of("imdr")
    student = model.eval().student["dr"]
    with torch.no_grad():
        for m, on in enumerate(((True, False), (False, True))):
            feature = student(tokens, on)["images"][1 - m]
            assert (feature.abs().sum(-1) > 0).all() and feature.std(0).sum() > 0  # it follows the image that is there
    assert model.teacher["dr"].rebuild is None


def test_imdr_distillation_by_hand():
    model, batch, _ = pairs_of("imdr")
    ask = lambda key, part, on: (model.teacher if key == "both" else model.student)["dme"](part, on)
    _, results = model.answer_by_rows("dme", model.encode(batch), batch, ask)
    losses = model._losses("dme", batch["dme"], model.usable("dme", batch), results)

    def relation(logits):
        return [(torch.stack([torch.cosine_similarity(logits[:, c], logits[:, k], dim=0) for k in range(logits.shape[1])]) / 4.0).softmax(0) for c in range(logits.shape[1])]

    teacher, student = relation(results["both"]["logits"]), relation(results[0]["logits"][:4])  # rows 0 to 3 have both images
    expected = sum((a * (a / b).log()).sum() for a, b in zip(teacher, student))  # Eq. 2, a sum over the classes
    assert torch.allclose(losses["imdr_relation_0"], 0.5 * expected, atol=1e-5)
    teacher, student = (r["features"][:4].div(4.0).softmax(-1) for r in (results["both"], results[0]))
    assert torch.allclose(losses["imdr_feature_0"], 0.5 * (teacher * (teacher / student).log()).sum(-1).mean(), atol=1e-6)  # Eq. 1, a mean over the eyes
    distillation = sum(value for name, value in losses.items() if name.startswith(("imdr_feature", "imdr_relation")))
    reached = torch.autograd.grad(distillation, [*model.teacher.parameters(), *model.student["dme"].parameters()], allow_unused=True)
    count = len(list(model.teacher.parameters()))
    assert all(g is None for g in reached[:count]) and any(g is not None for g in reached[count:])  # only the student learns from it


@pytest.mark.parametrize("kind", ["imdr", "edrl"])
def test_own_losses_are_scaled_by_the_part_of_the_answers_from_both_images(kind):
    """The factor is the weight that the label loss of the study itself gives to these answers."""
    model, batch = model_of(kind).train(), without_last_token(token_batch())
    labels = torch.zeros(6, 5)
    labels[:, 1], labels[3] = 1.0, 1.0  # row 3 has no label
    batch = batch | {"dr": labels, "weight": torch.tensor([1.0, 1.0, 2.0, 1.0, 3.0, 1.0])}  # rows 0 to 3 have both images
    scaled = model.scaled("dr", batch, {"first": torch.tensor(2.0)})
    assert set(scaled) == {"first_dr"} and torch.allclose(scaled["first_dr"], torch.tensor(2.0 * 0.5 * 4 / 8))

    objective = Objective(apply_overrides(load_config(), settings_of(kind)), TASKS)
    from_both = torch.stack([torch.tensor([1.0, 1, 1, 1, 0, 0]), torch.zeros(6), torch.zeros(6)])  # a loss of one for these answers only
    objective._label_loss = lambda answers, y, *_: (from_both, y.amin(-1) == 0)
    assert torch.allclose(objective.label_losses(model(batch), batch, 1.0)["dr"], scaled["first_dr"] / 2.0)


@pytest.mark.parametrize("kind", ["imdr", "edrl"])
def test_a_training_step_scales_the_own_losses(kind, monkeypatch):
    """Without a share of the pairs, only the loss that teaches the two estimators may remain."""
    batch = without_last_token(token_batch())
    assert any(v != 0 for name, v in model_of(kind).train()(batch).losses.items() if not name.startswith("imdr_mi_fit"))
    monkeypatch.setattr("models.published.pair_share", lambda *_: torch.tensor(0.0))
    assert all(v == 0 for name, v in model_of(kind).train()(batch).losses.items() if not name.startswith("imdr_mi_fit"))


def test_edrl_own_losses_by_hand():
    model, results, losses, y_one, _ = own_losses("edrl")
    points, both = model.network["dme"].points, results["both"]
    assert torch.allclose(losses["edrl_divergence"], 0.01 * (points[0].divergence() + points[1].divergence()))
    matching = sum(prototype_loss(results[m]["similarity"][m], results[m]["across"][m], y_one[m]) for m in (0, 1))
    assert torch.allclose(losses["edrl_matching"], 0.3 * matching)
    assert torch.allclose(losses["edrl_correlation"], 0.001 * correlation_loss(both["common"], both["unique"]))


def test_edrl_without_the_divergence_keeps_all_other_losses(monkeypatch):
    whole, check = own_losses("edrl"), own_losses("edrl_no_js")
    assert set(whole[2]) == set(check[2])
    model, results, losses, _, y_pair = check
    _, batch, _ = pairs_of("edrl_no_js")
    pair = model.usable("dme", batch)
    for m in (0, 1):
        place = [i for i, eye in enumerate(torch.nonzero(pair[:, m]).flatten().tolist()) if pair[eye].all()]
        assert len(place) == len(y_pair)
        features, js = multi_kernel_mmd(results[m]["features"][place], results["both"]["features"]), js_logits(results[m]["logits"][place], results["both"]["logits"])
        assert torch.allclose(losses[f"edrl_distil_{m}"], 0.5 * features) and js > 0
        monkeypatch.setattr(model, "js_weight", 1.0)
        again = model._losses("dme", batch["dme"], pair, results)
        assert torch.allclose(again[f"edrl_distil_{m}"], 0.5 * (features + js))
        assert all(torch.equal(again[n], losses[n]) for n in losses if "distil" not in n)
        monkeypatch.undo()


def test_edrl_joint_point_is_the_product_of_the_two():
    model, _, tokens = pairs_of("edrl")
    network, seen, draws = model.eval().network["dr"], [], []
    network.guide_common.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
    for points in network.points:
        points.draw = lambda chosen, draw=points.draw: draws.append(draw(chosen)) or draws[-1]
    with torch.no_grad():
        network("both", tokens, (True, True))
    (m0, s0, _), (m1, s1, _) = draws
    assert torch.allclose(seen[0], (m0 / s0**2 + m1 / s1**2) / (1 / s0**2 + 1 / s1**2), atol=1e-4)


def test_edrl_both_branches_answer_with_the_point_of_one_class():
    model, _, tokens = pairs_of("edrl")
    network, asked = model.eval().network["dr"], []
    for m, similarity in enumerate(([0.0, 0.6, 0.5, 0.0, 0.0], [0.0, 0.1, 0.5, 0.0, 0.0])):
        points = network.points[m]
        points.similarity = lambda direction, row=torch.tensor(similarity): row.expand(len(direction), -1)
        points.draw = lambda chosen, draw=points.draw: (asked.append(chosen), draw(chosen))[1]
    with torch.no_grad():
        network("both", tokens, (True, True))
        assert len(asked) == 2 and all((chosen == 2).all() for chosen in asked)  # the photograph alone would choose class 1
        for m, on in enumerate(((True, False), (False, True))):
            one = network(m, tokens, on)
            assert len(one["common"]) == len(one["unique"]) == 2
            assert all((one[part][1 - m].abs().sum(-1) > 0).all() for part in ("common", "unique"))  # also for the missing image


def test_edrl_statistics_belong_to_the_images_shown():
    model, _, tokens = pairs_of("edrl")
    network = model.train().network["dr"]
    for key, on in (("both", (True, True)), (0, (True, False)), (1, (False, True))):
        before = {name: norm.running_mean.clone() for name, norm in network.norm.items()}
        network(key, tokens, on)
        assert {name for name, norm in network.norm.items() if not torch.equal(norm.running_mean, before[name])} == {f"{key}_0", f"{key}_1"}


def test_edrl_self_distillation_teaches_both_answers():
    model, batch, _ = pairs_of("edrl")
    _, results = model.train().answer_by_rows("dr", model.encode(batch), batch, model.network["dr"])
    losses = model._losses("dr", batch["dr"], model.usable("dr", batch), results)
    for answer in (results["both"], results[0]):
        assert all(g.abs().sum() > 0 for g in torch.autograd.grad(losses["edrl_distil_0"], [answer["features"], answer["logits"]], retain_graph=True))
    x, y = torch.randn(8, 5, requires_grad=True), torch.randn(8, 5, requires_grad=True)
    a, b = torch.autograd.grad(multi_kernel_mmd(x, y), (x, y))
    assert abs((x * a).sum() + (y * b).sum()) < 1e-5 < a.abs().sum()  # longer features do not lower the discrepancy


def test_edrl_discrepancy_alone_teaches_both_features(monkeypatch):
    """The logits follow from the features, so the divergence of the logits would hide a fixed target of the discrepancy."""
    monkeypatch.setattr("models.published.js_logits", lambda a, b: a.new_zeros(()))
    _, results, losses, _, _ = own_losses("edrl")
    for answer in (results["both"], results[0]):
        assert torch.autograd.grad(losses["edrl_distil_0"], answer["features"], retain_graph=True)[0].abs().sum() > 0


def test_edrl_correlation_by_hand():
    a, b, c, d = torch.randn(4, 50, 3, generator=torch.Generator().manual_seed(0))
    cross = lambda x, y: torch.corrcoef(torch.cat([x, y], 1).T)[:3, 3:]
    expected = 0.0
    for matrix, aim in ((cross(a, b), 1.0), (cross(c, d), 0.0)):
        expected += 0.5 * sum((matrix[i, j] - aim) ** 2 if i == j else 0.0051 * matrix[i, j] ** 2 for i in range(3) for j in range(3))
    assert torch.allclose(correlation_loss([a, b], [c, d]), expected, atol=1e-5)


def test_edrl_correlation_and_discrepancy():
    torch.manual_seed(0)
    x, noise = torch.randn(400, 6), torch.randn(400, 6)
    aligned = correlation_loss([x, x], [x, noise])
    crossed = correlation_loss([x, noise], [x, x])
    assert aligned < 0.6 < 5 < crossed  # common features equal and unique ones unrelated is the goal
    assert torch.allclose(multi_kernel_mmd(x[:50], x[:50]), torch.tensor(0.0), atol=1e-6)
    assert multi_kernel_mmd(x[:50], x[50:100] + 2.0) > 10 * multi_kernel_mmd(x[:50], x[50:100]) > 0


def test_focus_alignment_and_grounding():
    x = torch.randn(50, 8)
    assert torch.allclose(central_moments(x, x), torch.tensor(0.0), atol=1e-6)
    first = (torch.tanh(x).mean(0) - torch.tanh(x + 1).mean(0)).norm() / 2
    assert central_moments(x, x + 1) > first > 0
    anchor, on = torch.eye(4), torch.tensor([True, True, True, False])
    loss = grounding(anchor * 3.0, anchor, on)
    expected = -torch.log_softmax(torch.tensor([10.0, 0.0, 0.0]), 0)[0]  # the row without an image is neither query nor key
    assert torch.allclose(loss, expected, atol=1e-5)


def test_focus_reads_the_vector_of_the_anchor_exactly():
    """One vector per image and the frozen fusion give the same joint feature as the anchor itself."""
    torch.manual_seed(0)
    anchor = BaselineModel(DualEncoder(PrecomputedTokens(WIDTH), PrecomputedTokens(WIDTH), DIM), TASKS, CFG | {"fusion": "concat"}).eval()
    torch.nn.init.normal_(anchor.joint.missing)
    batch = without_last_token(token_batch())
    fusion = AnchorFusion(DIM, CFG)
    fusion.load(anchor)
    with torch.no_grad():
        tokens = anchor.encode(batch)
        fundus = tokens.fundus.mean(1)
        scans = tokens.oct.view(6, 3, 9, DIM).mean(2)
        for keep in (batch["available"], batch["available"] * torch.tensor([1.0, 0.0])):
            expected = anchor.joint(tokens, (tokens.fundus, tokens.oct), keep)
            assert torch.allclose(fusion(fundus, scans, keep, batch["slice_mask"]), expected, atol=1e-5)
    assert not fusion.train().training and not any(p.requires_grad for p in fusion.parameters())


def test_focus_routes_around_missing_images():
    model, batch = model_of("focus").eval(), token_batch()
    tokens = model.encode(batch)
    x = [tokens.pooled(tokens.fundus, 0), tokens.pooled(tokens.oct, 1)]
    anchors = batch["fundus"][:, -1, :DIM], batch["oct"][:, :, -1, :DIM]
    weight = model._answer(x, batch["available"], anchors, batch["slice_mask"])["weight"]
    assert torch.allclose(weight.sum(-1), torch.ones(6, 10)) and weight.shape == (6, 10, 4)
    assert (weight[4, :, 3] == 0).all() and (weight[5, :, 2] == 0).all() and (weight[:4] > 0).all()


# ------------------------------------------------------------------------------------ inside the pipeline

@pytest.fixture(scope="module")
def anchor_files(cfg, tokens):
    """The toy encoders of stage 1 already are ResNet-18, so they serve as those of the anchor."""
    folder = resolve(cfg["paths"]["checkpoints"])
    for kind in ("fundus", "oct"):
        shutil.copy(folder / f"pretrain_{kind}.pt", folder / f"pretrain_{kind}_scratch.pt")
        build_views(cfg, kind, log=lambda text: None)  # checks the stored images against the tokens


def test_focus_runs_with_its_anchor(cfg, store, tokens, anchor_files):
    short = apply_overrides(cfg, {"model.fusion": "focus", "model.evidential": False, "model.split": False, "loss.kd": 0.0, "loss.quality": 0.0,
                                  "train.steps": 12, "train.validate_every": 12, "evaluation.sets": cfg["evaluation"]["sets"][:1]})
    source, anchor, info = anchored(short, store, tokens, log=lambda text: None)
    rows = store.select("paired", "test")[:6]
    batch = store.batch(rows, source)
    plain = store.batch(rows, tokens)
    assert torch.equal(batch["fundus"][:, :-1], plain["fundus"]) and torch.equal(batch["oct"][:, :, :-1], plain["oct"])
    expected = source.vectors["fundus"][tokens.table["fundus"]["clean"][store.fundus_index[rows]]]
    assert np.allclose(batch["fundus"][:, -1, : expected.shape[1]].cpu().numpy(), expected, atol=1e-3)
    assert info["history"] and isinstance(anchor, BaselineModel)

    if DEVICE.type == "cuda":  # a recorded step has to train the same network
        states = []
        for record in (False, True):
            again = apply_overrides(short, {"train.record": record})
            seed_everything(0)
            model = build_model(again, source.dims)
            model.anchor.load(anchor)
            states.append(fit(again, store, model, source, log=lambda text: None)[0].state_dict())
        moved = (states[0]["router.0.weight"] - build_model(short, source.dims).to(DEVICE).router[0].weight).abs().max()
        assert max((a.float() - b.float()).abs().max().item() for a, b in zip(*(s.values() for s in states))) < 0.02 * moved

    results = run(short, "toy_focus", store, tokens, log=lambda text: None)
    saved = read_json(run_folder(short, "toy_focus") / "training.json")
    assert np.isfinite(results["sets"]["paired"]["complete"]["dr"]["qwk"]) and saved["anchor"]["seconds"] > 0
    assert {"missing_fundus", "missing_oct"} <= set(results["sets"]["paired"])


def test_building_a_published_model_from_the_configuration(cfg, tokens):
    for kind in PUBLISHED:
        model = build_model(apply_overrides(cfg, settings_of(kind)), tokens.dims)
        assert type(model).__name__.lower().startswith(kind[:4]) and not hasattr(model, "fusion")
    assert isinstance(build_model(apply_overrides(cfg, {"model.fusion": "focus"}), tokens.dims), Focus)
    assert isinstance(tokens, TokenSource) and DEVICE.type in ("cuda", "cpu")
