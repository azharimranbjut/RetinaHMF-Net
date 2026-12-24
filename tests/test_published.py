"""The rebuilt published models: formulas against hand calculations, and the same rules as for all other methods."""
import math
import shutil

import numpy as np
import pytest
import torch
from torch.distributions import Normal, StudentT, kl_divergence

from models.backbone import DualEncoder, Tokens
from models.baselines import BaselineModel
from models.build import build_model
from models.encoders import PrecomputedTokens
from models.published import (
    PUBLISHED, AnchorFusion, ClassProxies, Club, Focus, central_moments, class_relation, correlation_loss, fuse_students, grounding,
    js_logits, kl_rows, multi_kernel_mmd, nig_nll, prototype_loss, student_nll, student_t,
)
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


def same(a, b, rows=slice(None), atol=1e-4):
    return all(torch.allclose(a.tasks[t].full.prob[rows], b.tasks[t].full.prob[rows], atol=atol) for t in TASKS)


# ------------------------------------------------------------------------------------- rules of the study

@pytest.mark.parametrize("kind", PUBLISHED)
def test_every_parameter_of_a_published_model_is_trained(kind):
    model = model_of(kind)
    model.train()
    logs = train_step(model, Objective(load_config(), TASKS), TaskBalancer(TASKS), inputs_for(kind, token_batch()), 1.0, CPU)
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


def test_eyemost_ranking_counts_only_correct_images():
    model = model_of("eyemost").train()
    y = torch.tensor([[1.0, 0, 0, 0, 0]] * 2)
    right, wrong = torch.tensor([[0.9, 0.1, 0, 0, 0]] * 2), torch.tensor([[0.1, 0.9, 0, 0, 0]] * 2)
    pair_answer = torch.tensor([[0.6, 0.4, 0, 0, 0]] * 2)
    nig = [(torch.zeros(2, 5), torch.ones(2, 5), 2 * torch.ones(2, 5), torch.ones(2, 5))] * 2
    fused = student_t(*nig[0])
    on, pair, scheme = torch.ones(2, 2, dtype=torch.bool), torch.ones(2, dtype=torch.bool), torch.ones(2, 6, dtype=torch.bool)
    both, neither = (model._loss("dr", y, scheme, on, pair, nig, fused, [p, p, pair_answer]) for p in (right, wrong))
    likelihood_only = model._loss("dr", y, scheme, on, ~pair, nig, fused, [right, right, pair_answer])
    assert both > neither  # a confident correct image is pushed below the pair, a wrong one is not
    assert math.isclose(float(both - neither) - float(likelihood_only - model._loss("dr", y, scheme, on, ~pair, nig, fused, [wrong, wrong, pair_answer])), 2 * 2 * 10 * 0.3 / 0.5, rel_tol=1e-4)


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
    expected = kl_divergence(Normal(mean, std), Normal(torch.zeros(6), torch.ones(6))).sum(-1).mean()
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
        model = build_model(apply_overrides(cfg, {"model.fusion": kind}), tokens.dims)
        assert type(model).__name__.lower().startswith(kind[:4]) and not hasattr(model, "fusion")
    assert isinstance(build_model(apply_overrides(cfg, {"model.fusion": "focus"}), tokens.dims), Focus)
    assert isinstance(tokens, TokenSource) and DEVICE.type in ("cuda", "cpu")
