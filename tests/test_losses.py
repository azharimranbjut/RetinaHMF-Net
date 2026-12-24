import math

import numpy as np
import pytest
import torch

from losses.contrastive_loss import cross_correlation_penalty, masked_info_nce
from losses.distillation_loss import belief_distillation
from losses.evidential_loss import (
    dirichlet_kl_to_uniform,
    masked_mean,
    misleading_evidence_kl,
    partition_nll_dirichlet,
    partition_nll_softmax,
    set_nll_dirichlet,
    set_nll_softmax,
)
from losses.label_space import DME_BINARY, DR_THREE, SPACES, VIEWS, LabelSpace, aggregate, view_label

DR, DME = SPACES["dr"], SPACES["dme"]


def sets(space, *labels):
    return torch.tensor(np.stack([space.encode(x) for x in labels]))


def test_label_encoding():
    assert DR.encode("3").tolist() == [0, 0, 0, 1, 0]
    assert DR.encode("1|2|3").tolist() == [0, 1, 1, 1, 0]
    assert DR.encode("").tolist() == [1] * 5
    assert DR.encode(float("nan")).tolist() == [1] * 5
    assert DR.encode(2.0).tolist() == [0, 0, 1, 0, 0]
    with pytest.raises(ValueError):
        DR.encode("7")


def test_invalid_partition_is_rejected():
    with pytest.raises(ValueError):
        LabelSpace("bad", ("a", "b", "c"), (((0,), (1,)),), ((0,), (1, 2)))


def test_view_label_marks_what_a_label_cannot_resolve():
    labels = sets(DR, "3", "1|2|3", "")
    assert view_label(labels, VIEWS["dr_five"]).tolist() == [3, -1, -1]
    assert view_label(labels, VIEWS["dr_three"]).tolist() == [1, 1, -1]
    # The two macular label styles: "no DME" in a diabetic cohort, and the four OCT2017 classes.
    macula = sets(DME, "0|3|4", "0", "1|2", "3", "2", "")
    assert view_label(macula, VIEWS["dme_binary"]).tolist() == [0, 0, 1, 0, 1, -1]
    assert view_label(macula, VIEWS["dme_centre"]).tolist() == [0, 0, -1, 0, 2, -1]
    assert view_label(macula, VIEWS["oct_four"]).tolist() == [-1, 0, 1, 2, 1, -1]


def test_closed_form_matches_monte_carlo():
    """The digamma expression equals E[-log p_block] under the Dirichlet."""
    torch.manual_seed(0)
    alpha = torch.tensor([[1.3, 2.0, 4.0, 1.1, 2.5]])
    p = torch.distributions.Dirichlet(alpha[0].double()).sample((400_000,))
    terms = [-(p[:, 3]).log().mean()]
    for k in range(4):
        block = p[:, k + 1 :] if 3 > k else p[:, : k + 1]
        terms.append(-block.sum(-1).log().mean())
    terms.append(-p[:, 1:4].sum(-1).log().mean())  # grade 3 is NPDR
    nll, labelled = partition_nll_dirichlet(alpha, sets(DR, "3"), DR)
    assert labelled.item()
    assert nll.item() == pytest.approx(torch.stack(terms).mean().item(), abs=5e-3)


def test_coarse_label_supervises_only_what_it_resolves():
    alpha = torch.tensor([[1.3, 2.0, 4.0, 1.1, 2.5]])
    s = alpha.sum()
    above_none = torch.digamma(s) - torch.digamma(alpha[0, 1:].sum())   # y > 0 is known
    below_pdr = torch.digamma(s) - torch.digamma(alpha[0, :4].sum())    # y <= 3 is known
    npdr = torch.digamma(s) - torch.digamma(alpha[0, 1:4].sum())        # the block NPDR itself
    nll, _ = partition_nll_dirichlet(alpha, sets(DR, "1|2|3"), DR)
    assert nll.item() == pytest.approx(((above_none + below_pdr + npdr) / 3).item(), rel=1e-5)


def test_dme_label_from_oct2017_leaves_the_centre_question_open():
    """A four-class DME label must not push evidence between centre spared and centre involved."""
    alpha = torch.tensor([[1.0, 3.0, 5.0, 1.0, 1.0]], requires_grad=True)
    nll, labelled = partition_nll_dirichlet(alpha, sets(DME, "1|2"), DME)
    nll.sum().backward()
    assert labelled.item()
    assert alpha.grad[0, 1].item() == pytest.approx(alpha.grad[0, 2].item(), rel=1e-6)
    assert alpha.grad[0, 1] < 0 < alpha.grad[0, 0]


def test_a_dataset_is_scored_on_the_partitions_that_all_its_labels_resolve():
    def names(space, *labels):
        flags = space.scheme(np.stack([space.encode(x) for x in labels]))
        return [space.partitions[i] for i in np.flatnonzero(flags)]

    assert names(DR, "0", "1", "2", "3", "4", "") == list(DR.partitions)
    assert names(DR, "0", "1|2|3", "4", "") == [((0,), (1, 2, 3, 4)), ((0, 1, 2, 3), (4,)), DR_THREE]
    assert names(DME, "0", "1|2", "3", "4") == [DME_BINARY, VIEWS["oct_four"]]        # OCT2017
    assert names(DME, "0|3|4", "1", "2") == [DME_BINARY, VIEWS["dme_centre"]]         # graded DME
    assert names(DME, "0|3|4", "1|2") == [DME_BINARY] and names(DME, "", "") == []


@pytest.mark.parametrize("truth", [(0.5, 0.45, 0.05), (0.3, 0.5, 0.2)])
def test_scheme_loss_recovers_the_truth_and_label_wise_partitions_do_not(truth):
    """Best prediction for eyes labelled only as No DR, NPDR or PDR."""
    labels, p = sets(DR, "0", "1|2|3", "4"), torch.tensor(truth)
    scheme = torch.tensor(DR.scheme(labels.numpy())).expand(3, -1)

    def best(loss):
        logit = torch.zeros(1, 5, requires_grad=True)
        optimiser = torch.optim.LBFGS([logit], max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            optimiser.zero_grad()
            value = (p * loss(logit)).sum()
            value.backward()
            return value

        optimiser.step(closure)
        return logit.detach()

    def softmax(flags):
        prob = best(lambda z: partition_nll_softmax(z.softmax(-1).expand(3, -1), labels, DR, flags)[0]).softmax(-1)
        return aggregate(prob, DR_THREE)[0]

    assert torch.allclose(softmax(scheme), p, atol=2e-3)
    assert (softmax(None) - p).abs().max() > 0.04

    def dirichlet(kl):
        def loss(z):
            alpha = (1 + torch.nn.functional.softplus(z)).expand(3, -1)
            return partition_nll_dirichlet(alpha, labels, DR, scheme)[0] + kl * misleading_evidence_kl(alpha, labels)

        alpha = 1 + torch.nn.functional.softplus(best(loss))
        return aggregate(alpha / alpha.sum(-1, keepdim=True), DR_THREE)[0]

    # The penalty on misleading evidence shrinks the probabilities; the configured weight keeps that small.
    weak, strong = ((dirichlet(kl) - p).abs().max() for kl in (0.01, 0.1))
    assert weak < 0.02 and weak < strong / 2


@pytest.mark.parametrize("space", [DR, DME])
def test_missing_label_gives_zero_loss_and_gradient(space):
    alpha = (torch.rand(4, space.num_classes) * 5 + 1).requires_grad_()
    label = sets(space, "", "", "", "")
    nll, labelled = partition_nll_dirichlet(alpha, label, space)
    loss = masked_mean(nll + 0.5 * misleading_evidence_kl(alpha, label), labelled)
    loss.backward()
    assert not labelled.any()
    assert loss.item() == 0.0
    assert alpha.grad.abs().max().item() == 0.0


def test_unlabelled_rows_do_not_change_the_batch_loss():
    alpha = torch.rand(3, 5) * 5 + 1
    only = masked_mean(*partition_nll_dirichlet(alpha[:1], sets(DR, "2"), DR))
    mixed = masked_mean(*partition_nll_dirichlet(alpha, sets(DR, "2", "", ""), DR))
    assert mixed.item() == pytest.approx(only.item(), rel=1e-6)


def test_loss_grows_with_ordinal_distance():
    """Equal confidence, equal wrongness, larger grade error -> larger loss."""
    alpha = torch.ones(4, 5)
    alpha[torch.arange(4), torch.tensor([3, 2, 1, 0])] = 20.0
    nll, _ = partition_nll_dirichlet(alpha, sets(DR, "4", "4", "4", "4"), DR)
    assert torch.all(nll[1:] > nll[:-1])


def test_softmax_variant_reduces_to_cross_entropy():
    binary = LabelSpace("binary", ("no", "yes"), (((0,), (1,)),), ((0,), (1,)))
    logits = torch.randn(6, 2)
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    nll, _ = partition_nll_softmax(logits.softmax(-1), sets(binary, *y.tolist()), binary)
    assert nll.mean().item() == pytest.approx(torch.nn.functional.cross_entropy(logits, y).item(), rel=1e-5)


def test_partial_label_loss_uses_the_probability_of_the_set():
    alpha = torch.tensor([[1.3, 2.0, 4.0, 1.1, 2.5]]).expand(3, -1)
    prob = alpha / alpha.sum(-1, keepdim=True)
    label = sets(DR, "3", "1|2|3", "")
    evidential, known = set_nll_dirichlet(alpha, label)
    assert known.tolist() == [True, True, False]
    expected = [torch.digamma(alpha[0].sum()) - torch.digamma(a) for a in (alpha[0, 3], alpha[0, 1:4].sum())]
    assert evidential[:2].tolist() == pytest.approx([x.item() for x in expected], rel=1e-5)
    assert set_nll_softmax(prob, label)[0].exp().tolist() == pytest.approx([10.9 / 1.1, 10.9 / 7.1, 1.0], rel=1e-4)
    # Its only blind spot, and the reason for the partition loss: it cannot see the size of an ordinal error.
    near, far = torch.ones(1, 5), torch.ones(1, 5)
    near[0, 3], far[0, 0] = 20.0, 20.0
    assert set_nll_dirichlet(near, sets(DR, "4"))[0].item() == pytest.approx(set_nll_dirichlet(far, sets(DR, "4"))[0].item())


def test_kl_is_zero_only_without_misleading_evidence():
    assert dirichlet_kl_to_uniform(torch.ones(2, 5)).abs().max().item() < 1e-5
    assert (dirichlet_kl_to_uniform(torch.rand(20, 5) * 9 + 1.1) > 0).all()
    alpha = torch.tensor([[1.0, 9.0, 7.0, 3.0, 1.0]])
    assert misleading_evidence_kl(alpha, sets(DR, "1|2|3")).item() == pytest.approx(0.0, abs=1e-5)
    assert misleading_evidence_kl(alpha, sets(DR, "1")).item() > 0.1


def test_aggregation_is_consistent_for_probabilities_and_alpha():
    alpha = torch.rand(5, 5) * 9 + 1
    prob = alpha / alpha.sum(-1, keepdim=True)
    for partition in (DR_THREE, DME_BINARY):
        coarse = aggregate(alpha, partition)
        assert torch.allclose(coarse / coarse.sum(-1, keepdim=True), aggregate(prob, partition))


def test_info_nce_matches_a_reference_without_false_negatives():
    """Negatives exclude other eyes of the patient and pairs with the same joint diagnosis."""
    torch.manual_seed(1)
    f, o = torch.randn(5, 8), torch.randn(5, 8)
    patient = [0, 0, 1, 2, 3]
    diagnosis = [4, 1, 4, -1, -1]          # rows 0 and 2 look alike; -1 means not exactly known
    unit_f, unit_o = f / f.norm(dim=1, keepdim=True), o / o.norm(dim=1, keepdim=True)
    s = (unit_f @ unit_o.t() / 0.1).tolist()

    def allowed(i, j):
        same_diagnosis = diagnosis[i] == diagnosis[j] and diagnosis[i] >= 0
        return i == j or not (patient[i] == patient[j] or same_diagnosis)

    def direction(score):
        rows = [math.log(sum(math.exp(score(i, j)) for j in range(5) if allowed(i, j))) - score(i, i) for i in range(5)]
        return sum(rows) / len(rows)

    expected = (direction(lambda i, j: s[i][j]) + direction(lambda i, j: s[j][i])) / 2
    loss = masked_info_nce(f, o, torch.tensor(patient), torch.tensor(diagnosis), temperature=0.1)
    assert loss.item() == pytest.approx(expected, rel=1e-4)


def test_info_nce_without_any_negative_is_zero():
    f, o = torch.randn(4, 8), torch.randn(4, 8)
    assert masked_info_nce(f, o, torch.arange(4), label_key=torch.full((4,), 3)).item() == 0.0
    assert masked_info_nce(f[:1], o[:1], torch.arange(1)).item() == 0.0


def test_cross_correlation_penalty_ignores_scale_and_detects_copies():
    torch.manual_seed(2)
    x, y = torch.randn(256, 16), torch.randn(256, 16)
    independent = cross_correlation_penalty(x, y)
    assert cross_correlation_penalty(x * 50, y * 50).item() == pytest.approx(independent.item(), rel=1e-2)
    assert cross_correlation_penalty(x, x).item() > 5 * independent.item()


def test_unweighted_distillation_recovers_the_marginal_and_confidence_weighting_does_not():
    """The student of E[KL(teacher || student) | x_f] must equal E[teacher | x_f]."""
    # One fundus appearance; the unseen OCT is decisive in 30% of the eyes and uninformative otherwise.
    teacher = torch.tensor([[0.98, 0.02]] * 3 + [[0.40, 0.60]] * 7)
    uncertainty = torch.tensor([0.04] * 3 + [0.80] * 7)
    marginal = teacher.mean(0)

    def fit(**kwargs):
        logit = torch.zeros(1, 2, requires_grad=True)
        optimiser = torch.optim.LBFGS([logit], max_iter=100)

        def closure():
            optimiser.zero_grad()
            loss = belief_distillation(teacher, logit.softmax(-1).expand(10, -1), torch.ones(10), **kwargs)
            loss.backward()
            return loss

        optimiser.step(closure)
        return logit.detach().softmax(-1)[0]

    assert torch.allclose(fit(), marginal, atol=1e-3)
    assert fit(teacher_uncertainty=uncertainty)[0] > marginal[0] + 0.1


def test_distillation_ignores_rows_without_a_pair():
    teacher = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    student = torch.tensor([[0.9, 0.1], [0.9, 0.1]])
    assert belief_distillation(teacher, student, torch.tensor([1.0, 0.0])).item() == pytest.approx(0.0, abs=1e-6)
    assert belief_distillation(teacher, student, torch.zeros(2)).item() == 0.0
