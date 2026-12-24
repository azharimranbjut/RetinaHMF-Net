"""Shape, masking and gradient behaviour of the networks (small random backbones)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from losses.evidential_loss import masked_mean, partition_nll_dirichlet, partition_nll_softmax
from losses.label_space import SPACES
from models.backbone import DualEncoder
from models.baselines import DECISION_LEVEL, FEATURE_LEVEL, BaselineModel, EarlyFusionEncoder
from models.encoders import ImageEncoder, PrecomputedTokens
from models.retinahmf import RetinaHMF
from models.uncertainty_fusion import SoftmaxOpinion, combine_evidence
from training.engine import train_step
from training.gradient_balancing import TaskBalancer, project_conflicts
from training.objective import Objective
from utils.common import cosine_schedule
from utils.config import apply_overrides, load_config

TASKS = ("dr", "dme")
CPU = SimpleNamespace(device=torch.device("cpu"), half_precision=False)
CFG = dict(
    dropout=0.0, heads=4, queries=2, split=True, reliability=True, conflict="opinion", synergy=True,
    redundancy="once", fusion="concat", evidential=False, evidence="exp",
)


def image_encoder():
    return ImageEncoder("test_convnext", 64, pretrained=False, drop_path=0.0)


def encoder():
    return DualEncoder(image_encoder(), image_encoder(), dim=32)


def make_batch(seed=0):
    """Four paired eyes, one fundus-only and one OCT-only eye, up to three B-scans."""
    g = torch.Generator().manual_seed(seed)
    available = torch.tensor([[1, 1]] * 4 + [[1, 0], [0, 1]], dtype=torch.float32)
    slices = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=torch.bool)
    encode = lambda task, cells: torch.tensor([SPACES[task].encode(x).tolist() for x in cells])
    labels = {
        "dr": encode("dr", ("0", "3", "1|2|3", "4", "2", "")),
        "dme": encode("dme", ("0|3|4", "1|2", "", "2", "", "3")),
    }
    schemes = {  # the paired eyes come from one dataset, the others from datasets with exact labels
        f"{task}_scheme": torch.from_numpy(np.stack([space.scheme(labels[task][:4].numpy())] * 4 + [space.scheme(np.eye(5))] * 2))
        for task, space in SPACES.items()
    }
    return labels | schemes | {
        "fundus": torch.randn(6, 3, 64, 64, generator=g) * available[:, 0, None, None, None],
        "oct": torch.randn(6, 3, 3, 64, 64, generator=g) * slices[:, :, None, None, None],
        "shown": available > 0,
        "available": available,
        "slice_mask": slices,
        "quality": torch.rand(6, 2, generator=g),
        "patient": torch.tensor([0, 0, 1, 2, 3, 4]),
        "label_key": torch.tensor([0, 3, -1, 5, -1, -1]),
        "weight": torch.ones(6),
    }


def loss_of(out, model, batch):
    total = 0
    for task in TASKS:
        fused, space = out.tasks[task].full, SPACES[task]
        nll = partition_nll_dirichlet(fused.alpha, batch[task], space) if model.evidential else partition_nll_softmax(fused.prob, batch[task], space)
        total = total + masked_mean(*nll)
    return total


@pytest.mark.parametrize("split", [True, False])
def test_subset_opinions_equal_masked_inputs(split):
    """The unimodal opinion reported for a pair is what the model gives without the other image."""
    torch.manual_seed(0)
    model = RetinaHMF(encoder(), TASKS, CFG | {"split": split}).eval()
    batch = make_batch()
    with torch.no_grad():
        full = model(batch)
        for m, name in enumerate(("fundus", "oct")):
            keep = torch.zeros(6, 2)
            keep[:, m] = batch["available"][:, m]
            masked = model(batch | {"available": keep})
            for task in TASKS:
                assert torch.allclose(masked.tasks[task].full.alpha, getattr(full.tasks[task], name).alpha, atol=1e-4)


def test_absent_slices_do_not_influence_the_output():
    torch.manual_seed(0)
    model = RetinaHMF(encoder(), TASKS, CFG).eval()
    batch = make_batch()
    noisy = batch["oct"].clone()
    noisy[~batch["slice_mask"]] = 1e3
    with torch.no_grad():
        a, b = model(batch), model(batch | {"oct": noisy})
    assert torch.allclose(a.tasks["dme"].full.alpha, b.tasks["dme"].full.alpha, atol=1e-4)


def test_cached_tokens_give_the_same_output_as_the_images():
    torch.manual_seed(0)
    live = RetinaHMF(encoder(), TASKS, CFG).eval()
    cached = RetinaHMF(DualEncoder(PrecomputedTokens(live.encoder.fundus_encoder.dim), PrecomputedTokens(live.encoder.oct_encoder.dim), 32), TASKS, CFG).eval()
    cached.load_state_dict({k: v for k, v in live.state_dict().items() if "encoder.backbone" not in k})
    batch = make_batch()
    with torch.no_grad():
        fundus = live.encoder.fundus_encoder(batch["fundus"])
        scans = live.encoder.oct_encoder(batch["oct"].flatten(0, 1)).unflatten(0, (6, 3))
        a, b = live(batch), cached(batch | {"fundus": fundus, "oct": scans})
    for task in TASKS:
        assert torch.allclose(a.tasks[task].full.alpha, b.tasks[task].full.alpha, atol=1e-4)


@pytest.mark.parametrize("fusion", ["evidence", "average", "product", "dempster", "concat", "transformer"])
def test_unsupervised_modality_has_no_vote(fusion):
    """Trained on unpaired data, OCT never saw a DR label: DR must equal the fundus opinion."""
    torch.manual_seed(0)
    model = (RetinaHMF if fusion == "evidence" else BaselineModel)(encoder(), TASKS, CFG | {"fusion": fusion}).eval()
    model.support.set({"dr": (True, False, False), "dme": (True, True, False)})
    batch = make_batch()
    with torch.no_grad():
        out = model(batch)
        blind = model(batch | {"oct": batch["oct"] * 0 + 3.0})
    for task, same in (("dr", True), ("dme", False)):
        fused = out.tasks[task]
        assert torch.allclose(fused.full.prob, fused.fundus.prob, atol=1e-5) == same
        assert torch.allclose(fused.full.prob, blind.tasks[task].full.prob, atol=1e-5) == same
    if fusion not in FEATURE_LEVEL:  # an eye with only an OCT scan has no DR evidence at all
        assert torch.allclose(out.tasks["dr"].full.prob[5], torch.full((5,), 0.2), atol=1e-5)


def test_synergy_needs_supervised_pairs():
    """Without a labelled pair the synergy head is untrained and must stay silent."""
    torch.manual_seed(0)
    model = RetinaHMF(encoder(), TASKS, CFG).eval()
    batch = make_batch()
    masses = {}
    for joint in (True, False):
        model.support.set({"dr": (True, True, joint), "dme": (True, True, joint)})
        with torch.no_grad():
            masses[joint] = model(batch).tasks["dme"].contributions[:, 3]
    assert (masses[True][:4] > 0).all() and (masses[True][4:] == 0).all()
    assert (masses[False] == 0).all()


def test_token_order_matters():
    """Attention alone cannot tell a lesion at the fovea from one in the periphery."""
    torch.manual_seed(0)
    model = RetinaHMF(DualEncoder(PrecomputedTokens(48), PrecomputedTokens(48), 32), TASKS, CFG).eval()
    batch = make_batch() | {"fundus": torch.randn(6, 16, 48), "oct": torch.randn(6, 3, 9, 48)}
    with torch.no_grad():
        a, b = model(batch), model(batch | {"fundus": batch["fundus"].flip(1)})
    assert not torch.allclose(a.tasks["dme"].fundus.alpha[:5], b.tasks["dme"].fundus.alpha[:5], atol=1e-3)


def test_every_parameter_is_trained():
    torch.manual_seed(0)
    model = RetinaHMF(encoder(), TASKS, CFG)
    batch = make_batch()
    objective = Objective(load_config(), TASKS)
    train_step(model, objective, TaskBalancer(TASKS), batch, 1.0, CPU)
    unused = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert unused == []


def test_attention_maps_are_distributions():
    model = RetinaHMF(encoder(), TASKS, CFG).eval()
    batch = make_batch()
    with torch.no_grad():
        plain, mapped = model(batch), model(batch, return_attention=True)
    assert torch.allclose(plain.tasks["dr"].full.alpha, mapped.tasks["dr"].full.alpha, atol=1e-4)
    assert torch.allclose(mapped.attention["dr_fundus_private"].sum(-1), torch.ones(6), atol=1e-4)


@pytest.mark.parametrize("kind", FEATURE_LEVEL + DECISION_LEVEL)
@pytest.mark.parametrize("split", [False, True])
def test_baselines_run_and_ignore_missing_inputs(kind, split):
    if kind == "early" and split:
        pytest.skip("early fusion has a single stream")
    torch.manual_seed(0)
    enc = EarlyFusionEncoder("test_convnext", 64, 32, False, 0.0, False) if kind == "early" else encoder()
    model = BaselineModel(enc, TASKS, CFG | {"fusion": kind, "split": split})
    batch = make_batch()
    out = model(batch)
    loss_of(out, model, batch).backward()
    for task in TASKS:
        prob = out.tasks[task].full.prob
        assert torch.isfinite(prob).all()
        assert torch.allclose(prob.sum(-1), torch.ones(6), atol=1e-4)
    model.eval()
    garbage = batch["fundus"].clone()
    garbage[5] = 50.0  # row 5 has no fundus image
    with torch.no_grad():
        a, b = model(batch), model(batch | {"fundus": garbage})
    assert torch.allclose(a.tasks["dr"].full.prob[5], b.tasks["dr"].full.prob[5], atol=1e-4)


@pytest.mark.parametrize("kind", ["evidence", *(k for k in FEATURE_LEVEL if k != "early"), *DECISION_LEVEL])
def test_an_answer_does_not_depend_on_the_rest_of_the_batch(kind):
    """The longest OCT volume of a batch sets the padding, which must not reach the other eyes."""
    torch.manual_seed(0)
    model = (RetinaHMF if kind == "evidence" else BaselineModel)(encoder(), TASKS, CFG | {"fusion": kind}).eval()
    if hasattr(model, "joint"):
        torch.nn.init.normal_(model.joint.missing)  # starts at zero
    batch = make_batch()
    with torch.no_grad():
        together = model(batch)
        for row in (2, 4, 5):  # one B-scan and a fundus image, fundus only, OCT only
            alone = model({k: v[row : row + 1, :1] if k in ("oct", "slice_mask") else v[row : row + 1] for k, v in batch.items()})
            for task in TASKS:
                assert torch.allclose(alone.tasks[task].full.prob[0], together.tasks[task].full.prob[row], atol=1e-4), (row, task)


def test_the_label_of_an_eye_counts_once():
    """A pair trains three answers and a hidden pair two rows, but neither may outweigh an eye with one image."""
    batch, prob = make_batch(), torch.randn(6, 5, generator=torch.Generator().manual_seed(1)).softmax(-1)

    def losses(rows, weight, **settings):
        answer = SoftmaxOpinion(prob[rows])
        tasks = {t: SimpleNamespace(full=answer, fundus=answer, oct=answer) for t in TASKS}
        objective = Objective(apply_overrides(load_config(), {"loss.kd": 0.0} | settings), TASKS)
        part = {k: v[rows] for k, v in batch.items()} | {"weight": torch.tensor(weight)}
        return torch.stack(list(objective(SimpleNamespace(tasks=tasks, embeddings={}, quality=None), part, 1.0)[0].values()))

    alone = losses([0, 1, 2, 3, 4, 5], [1.0] * 6, **{"train.subset_training": False})
    assert torch.allclose(losses([0, 1, 2, 3, 4, 5], [1.0] * 6), alone)
    assert torch.allclose(losses([0, 1, 2, 3, 0, 1, 2, 3, 4, 5], [0.5] * 8 + [1.0] * 2), alone)


def test_label_loss_lowers_the_trust_in_a_wrong_image_only():
    """The reliability has no target of its own: the labels decide which image it should believe."""
    evidence = lambda c: 50.0 * torch.nn.functional.one_hot(torch.tensor([c]), 5).float()
    trust, none = torch.tensor([[0.8, 0.8]], requires_grad=True), torch.zeros(1, 5)
    fused = combine_evidence(evidence(4), evidence(0), none, none, none, trust, torch.ones(1, 2), decision=SPACES["dr"].decision)
    label = torch.tensor([SPACES["dr"].encode("0").tolist()])  # OCT is right, the photograph is wrong
    batch = {"dr": label, "dr_scheme": torch.from_numpy(SPACES["dr"].scheme(np.eye(5)))[None], "available": torch.ones(1, 2), "weight": torch.ones(1)}
    objective = Objective(apply_overrides(load_config(), {"model.tasks": ["dr"]}), ("dr",))
    objective.label_losses(SimpleNamespace(tasks={"dr": fused}), batch, 1.0)["dr"].backward()
    assert trust.grad[0, 0] > 0 > trust.grad[0, 1]


def gradients(method):
    torch.manual_seed(0)
    model = RetinaHMF(encoder(), TASKS, CFG)
    balancer = TaskBalancer(TASKS, method)
    train_step(model, Objective(load_config(), TASKS), balancer, make_batch(), 1.0, CPU)
    return {n: p.grad for n, p in model.named_parameters()}, balancer


def test_separate_task_gradients_add_up_to_the_plain_backward(monkeypatch):
    """Without any conflict handling the two code paths must agree."""
    plain, _ = gradients("equal")
    monkeypatch.setattr(TaskBalancer, "_balance", lambda self, grads, losses: None)
    separate, _ = gradients("pcgrad")
    for name, grad in plain.items():
        assert torch.allclose(separate[name], grad, atol=1e-5, rtol=1e-3), name


@pytest.mark.parametrize("method", ["pcgrad", "gradnorm", "uncertainty"])
def test_other_balancers_give_finite_gradients(method):
    grads, balancer = gradients(method)
    assert balancer.steps == (method != "uncertainty")
    assert all(torch.isfinite(g).all() for g in grads.values() if g is not None)


def balanced(method):
    """Gradients of two linear tasks that share one weight vector and have one own weight each."""
    shared, own_a, own_b = (torch.nn.Parameter(torch.zeros(n)) for n in (2, 1, 1))
    losses = {"dr": shared @ torch.tensor([3.0, 0.0]) + 6 * own_a.sum() + 1, "dme": shared @ torch.tensor([-1.0, 1.0]) + own_b.sum() + 1}
    TaskBalancer(TASKS, method).backward(losses, 0.5 * shared.sum(), [shared, own_a, own_b])
    return shared.grad - 0.5, own_a.grad.item(), own_b.grad.item()


def test_balancing_reaches_every_shared_parameter():
    """PCGrad projects the shared gradients only, GradNorm weights the whole loss of a task."""
    grad, a, b = balanced("pcgrad")
    assert torch.allclose(grad, torch.tensor([1.5 + 0.0, 1.5 + 1.0])) and (a, b) == (6.0, 1.0)
    grad, a, b = balanced("gradnorm")
    mean = (3.0 + 2**0.5) / 2  # both shared gradients get the mean norm
    assert torch.allclose(grad, torch.tensor([mean - mean / 2**0.5, mean / 2**0.5]))
    assert (a, b) == pytest.approx((6 * mean / 3, mean / 2**0.5))


def test_uncertainty_weights_can_follow_the_losses():
    """The optimum of exp(-s) L + s / 2 is a weight of 1 / (2 L); 800 steps must be enough to get close."""
    balancer, losses = TaskBalancer(TASKS, "uncertainty"), {"dr": torch.tensor(1.5), "dme": torch.tensor(0.3)}
    optimizer = torch.optim.AdamW(balancer.parameters(), lr=balancer.LOG_VAR_LR, weight_decay=0.0)
    for step in range(800):
        optimizer.param_groups[0]["lr"] = balancer.LOG_VAR_LR * cosine_schedule(step, 800, 50)
        balancer.total(losses).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert torch.exp(-balancer.log_var).tolist() == pytest.approx([1 / 3, 5 / 3], rel=0.05)


def test_pcgrad_removes_the_opposing_component():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    (pa, pb), conflict = project_conflicts([a, b])
    assert conflict
    assert (pa * b).sum().item() == pytest.approx(0, abs=1e-6)
    assert (pb * a).sum().item() == pytest.approx(0, abs=1e-6)
    same, conflict = project_conflicts([a, torch.tensor([1.0, 1.0])])
    assert not conflict and torch.equal(same[0], a)
