"""Properties of the evidence algebra that the paper states as propositions."""
import pytest
import torch

from losses.label_space import DME_BINARY, aggregate
from models.uncertainty_fusion import (
    RULES, FusionRule, Opinion, combine_evidence, dempster, js_divergence, redundant_evidence, to_evidence, trust_factor,
)

NO_CONFLICT = FusionRule(conflict="none")


def random_sources(n=2000, k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    evidence = [torch.rand(n, k, generator=g).pow(3) * 30 for _ in range(5)]
    reliability = torch.rand(n, 2, generator=g)
    return evidence, reliability


def two_opinions(f, o, rule=FusionRule()):
    """Fusion of two private opinions, fully reliable and without shared evidence."""
    f, o = torch.tensor([f]), torch.tensor([o])
    zero = torch.zeros_like(f)
    return combine_evidence(f, o, zero, zero, zero, torch.ones(1, 2), torch.ones(1, 2), rule)


def test_exponential_evidence_is_bounded_and_needs_smaller_logits_than_softplus():
    extreme = to_evidence(torch.tensor([-500.0, 0.0, 5.0, 10.0, 500.0]), "exp")
    assert torch.isfinite(extreme).all() and (extreme >= 0).all() and extreme[3] == extreme[4]
    clear = torch.tensor([5.0, -5.0, -5.0, -5.0, -5.0])
    assert Opinion(1 + to_evidence(clear, "exp")).prob[0] > 0.95
    assert Opinion(1 + to_evidence(clear, "softplus")).prob[0] < 0.65
    with pytest.raises(ValueError):
        to_evidence(clear, "relu")


def test_trust_discount_acts_on_belief_uncertainty_and_probability():
    (e, *_), rel = random_sources()
    tau = rel[:, :1]
    before, after = Opinion(1 + e), Opinion(1 + e * trust_factor(e, tau))
    assert torch.allclose(1 - after.uncertainty, tau[:, 0] * (1 - before.uncertainty), atol=1e-5)
    assert torch.allclose(after.prob, tau * before.prob + (1 - tau) / 5, atol=1e-5)


def test_missing_modality_equals_unimodal_opinion():
    ev, rel = random_sources()
    both = combine_evidence(*ev, rel, torch.ones(len(rel), 2))
    only_f = combine_evidence(*ev, rel, torch.tensor([1.0, 0.0]).expand(len(rel), 2))
    only_o = combine_evidence(*ev, rel, torch.tensor([0.0, 1.0]).expand(len(rel), 2))
    assert torch.allclose(only_f.full.alpha, both.fundus.alpha)
    assert torch.allclose(only_o.full.alpha, both.oct.alpha)
    assert (only_f.conflict == 0).all() and (only_o.conflict == 0).all()


@pytest.mark.parametrize("name", [None, *RULES])
def test_every_rule_returns_the_present_modality_alone(name):
    ev, rel = random_sources(50)
    rule = RULES[name] if name else FusionRule()
    fused = combine_evidence(*ev, rel, torch.tensor([0.0, 1.0]).expand(50, 2), rule)
    assert torch.allclose(fused.full.prob, fused.oct.prob, atol=1e-4)
    neither = combine_evidence(*ev, rel, torch.zeros(50, 2), rule)
    assert torch.allclose(neither.full.uncertainty, torch.ones(50), atol=1e-4)


@pytest.mark.parametrize("redundancy", ["once", "max", "sum"])
def test_adding_a_modality_never_raises_uncertainty_without_conflict(redundancy):
    ev, rel = random_sources()
    fused = combine_evidence(*ev, rel, torch.ones(len(rel), 2), FusionRule(redundancy, "none"))
    assert (fused.full.uncertainty <= torch.minimum(fused.fundus.uncertainty, fused.oct.uncertainty) + 1e-6).all()


def test_exact_condition_for_lower_uncertainty_under_conflict():
    ev, rel = random_sources()
    ones = torch.ones(len(rel), 2)
    fused, plain = combine_evidence(*ev, rel, ones), combine_evidence(*ev, rel, ones, NO_CONFLICT)
    single = torch.minimum(fused.fundus.uncertainty, fused.oct.uncertainty)
    margin = (1 - fused.conflict) * (1 - plain.full.uncertainty) - (1 - single)
    clear = margin.abs() > 1e-5
    assert ((fused.full.uncertainty <= single) == (margin >= 0))[clear].all()
    assert (margin < 0).any() and (margin > 0).any()  # both cases occur


def test_redundant_evidence_is_counted_once():
    ev, rel = random_sources()
    zero, ones = torch.zeros_like(ev[0]), torch.ones(len(rel), 2)
    same = [zero, zero, ev[2], ev[2], zero]
    once = combine_evidence(*same, ones, ones)
    assert torch.allclose(once.full.alpha, once.fundus.alpha, rtol=1e-4)
    double = combine_evidence(*same, ones, ones, FusionRule("sum"))
    assert (double.full.uncertainty < once.full.uncertainty).all()


def test_a_copy_adds_nothing_only_if_it_is_fully_trusted():
    """OCT repeats the shared evidence of fundus exactly and has nothing of its own."""
    ev, _ = random_sources()
    zero, ones = torch.zeros_like(ev[0]), torch.ones(len(ev[0]), 2)
    copy = [ev[0], zero, ev[2], ev[2], zero]
    trusted = combine_evidence(*copy, ones, ones, NO_CONFLICT)
    assert torch.allclose(trusted.full.alpha, trusted.fundus.alpha, rtol=1e-4)
    # With partial trust the second, simpler opinion is discounted less, so the copy can lower u a little.
    doubted = combine_evidence(*copy, 0.5 * ones, ones, NO_CONFLICT)
    assert (doubted.full.uncertainty < doubted.fundus.uncertainty - 1e-3).any()
    assert (doubted.full.uncertainty <= doubted.fundus.uncertainty + 1e-6).all()


def test_disagreeing_shared_evidence_does_not_exceed_its_larger_source():
    _, _, a, b, _ = random_sources()[0]
    both = torch.ones(len(a), 1, dtype=torch.bool)
    total = redundant_evidence(a, b, both, "once").sum(-1)
    assert torch.allclose(total, torch.maximum(a.sum(-1), b.sum(-1)), rtol=1e-5)
    assert (redundant_evidence(a, b, both, "max").sum(-1) > total + 1e-3).float().mean() > 0.9  # the plain maximum does
    split = redundant_evidence(torch.tensor([[5.0, 0.0]]), torch.tensor([[0.0, 5.0]]), both[:1], "once")
    assert torch.allclose(split, torch.tensor([[2.5, 2.5]]))


def test_certain_contradiction_leads_to_abstention():
    """The more certain two contradictory opinions are, the closer u comes to 1."""
    fused = [two_opinions([n, 0.0], [0.0, n]).full.uncertainty.item() for n in (98.0, 1e3, 1e4, 1e5)]
    assert fused[0] == pytest.approx(0.884, abs=1e-3)
    assert fused == sorted(fused) and fused[-1] > 0.995
    # Scaling the evidence by kappa fails: the fused opinion becomes certain although the sources contradict.
    scaled = two_opinions([1e4, 0.0], [0.0, 1e4], FusionRule(conflict="evidence"))
    assert scaled.full.uncertainty.item() < 0.1


def test_only_a_disagreement_about_the_decision_is_a_conflict():
    """Both images show DME with certainty but differ on whether the centre is involved."""
    spared, centre = torch.tensor([[0.0, 100.0, 0.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 100.0, 0.0, 0.0]])
    zero, ones = torch.zeros(1, 5), torch.ones(1, 2)
    fused = combine_evidence(spared, centre, zero, zero, zero, ones, ones, decision=DME_BINARY)
    assert fused.conflict.item() == pytest.approx(0.0, abs=1e-6)
    assert aggregate(fused.full.prob, DME_BINARY)[0, 1] > 0.97
    fine = combine_evidence(spared, centre, zero, zero, zero, ones, ones)
    assert aggregate(fine.full.prob, DME_BINARY)[0, 1] < 0.6  # on the fine classes the diagnosis would be lost


def test_agreement_is_not_discounted():
    fused = two_opinions([40.0, 1.0], [40.0, 1.0])
    assert fused.conflict.item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(fused.full.alpha, torch.tensor([[81.0, 3.0]]), rtol=1e-4)


def test_js_is_bounded_and_symmetric():
    p, q = torch.rand(100, 5).softmax(-1), torch.rand(100, 5).softmax(-1)
    assert torch.allclose(js_divergence(p, q), js_divergence(q, p), atol=1e-6)
    assert js_divergence(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])).item() == pytest.approx(1.0, abs=1e-4)


def test_dempster_matches_hand_computed_case():
    a, b = Opinion(torch.tensor([[5.0, 1.0]])), Opinion(torch.tensor([[3.0, 2.0]]))
    # b1=(4/6,0) u1=2/6 ; b2=(2/5,1/5) u2=2/5 ; conflict = 4/6*1/5
    conflict = 4 / 6 / 5
    belief0 = (4 / 6 * 2 / 5 + 4 / 6 * 2 / 5 + 2 / 5 * 2 / 6) / (1 - conflict)
    u = (2 / 6 * 2 / 5) / (1 - conflict)
    out = dempster(a, b, torch.ones(1, 2))
    assert out.uncertainty.item() == pytest.approx(u, rel=1e-4)
    assert (out.alpha[0, 0].item() - 1) / out.alpha.sum().item() == pytest.approx(belief0, rel=1e-4)
    alone = dempster(a, b, torch.tensor([[1.0, 0.0]]))
    assert torch.allclose(alone.alpha, a.alpha, atol=1e-4)


@pytest.mark.parametrize("rule, expected", [("sum", [[7.0, 2.0]]), ("max", [[5.0, 2.0]]), ("mean", [[4.0, 1.5]])])
def test_whole_opinion_rules_match_hand_computed_cases(rule, expected):
    fused = two_opinions([4.0, 0.0], [2.0, 1.0], FusionRule(whole=rule))
    assert torch.allclose(fused.full.alpha, torch.tensor(expected), atol=1e-4)
