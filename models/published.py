"""Published fusion models, rebuilt from their papers on the encoders and data of this study.

    eyemost   EyeMoSt+ (Zou et al., Medical Image Analysis 2024): fusion of Student's t distributions
    imdr      IMDR (Liu et al., AAAI 2025): class proxies, product of experts, teacher and student
    edrl      EDRL (Wang et al., MICCAI 2025): essence points, common and unique features, self-distillation
    focus     FOCUS (Zeng et al., AAAI 2027): general and specific features, synergy anchor, class-wise routing

Each follows the equations of its paper and, where the paper leaves something open, its released
code. No code was copied. Every model keeps the frozen encoders, the adapters, the training images,
the label losses, the number of steps and the calibration of all other methods, so that only the
network after the adapters and its own losses differ. The label loss of the study replaces the
cross-entropy of the paper. The own losses keep the weights of the paper or, where it states none, of
its code. Three choices are made here: the Jensen-Shannon divergence of EDRL, which its code switches
off, has the weight 1; the bound on the mutual information of IMDR, whose weight the paper leaves open
and which its code never uses, has the weight 0.001; and the three weights of FOCUS, which has no code
and does not state them, are 0.1.

Changes that this study needs, the same for every model:
  * A label is the set of classes that it allows. Among these, the class whose prototype is most
    similar to the tokens counts as the right one, and a missing label adds no term. The regression
    of EyeMoSt+ needs the value of every class, so this model has only the reported classes, which
    every label settles, and its label loss scores these.
  * The label loss scores the answers from each image alone and the unpaired eyes too, so the answers
    from both images take only a part of it. The own losses of EyeMoSt+, IMDR and EDRL are scaled by
    this part (``pair_share``) and so keep their published weight against the cross-entropy of these answers.
    Only the loss that teaches the estimators of the mutual information of IMDR is not scaled, as it reaches no other parameter.
  * No label enters a forward pass whose answer is scored. The prototype that guides a fusion is the
    most similar one, in training as well as in the test. The label decides only in the losses.
  * B-scans of a volume are weighted by the slice attention of the study.
  * In the test every random draw is replaced by its mean, or by fixed noise where only samples exist.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from losses.evidential_loss import masked_mean
from losses.label_space import SPACES

from .backbone import DualEncoder, Tokens
from .baselines import BaselineModel, FeatureFusion
from .encoders import SliceAttention
from .retinahmf import ModelOutput, TaskSupport
from .uncertainty_fusion import FusedTask, SoftmaxOpinion

PUBLISHED = ("eyemost", "imdr", "edrl", "focus")
MODALITIES = (0, 1)  # fundus, OCT


@lru_cache(maxsize=None)  # a recorded training step goes on reading these tensors, so none may be dropped
def _rows(flags: tuple[bool, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor([i for i, flag in enumerate(flags) if flag], dtype=torch.long, device=device)


def rows_of(flags: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Numbers of the flagged rows; the flags stay on the CPU, so that nothing waits for the GPU."""
    return _rows(tuple(flags.tolist()), device)


def allowed_classes(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Flags of the allowed classes (B, K) and of the rows whose label rules something out (B,)."""
    allowed = y > 0
    return allowed, ~allowed.all(-1)


JOINT_SHARE = 0.5  # of the answer from both images in the label loss of a pair, see loss.subset


def pair_share(on: torch.Tensor, labelled: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weight that the cross-entropy of the answers from both images has in the label loss of a batch.

    ``on`` (B, 2) flags the images of every eye, ``labelled`` (B,) the eyes that the label loss averages.
    """
    return JOINT_SHARE * masked_mean(on.all(-1).float(), weight * (labelled & on.any(-1)))


def fill(base: torch.Tensor, rows: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """``base`` with the given rows replaced by the answers of a network that saw only these rows."""
    return base.index_copy(0, rows, prob) if len(rows) else base


class PublishedModel(nn.Module):
    """Encoder, three answers per eye and bookkeeping shared by the four models.

    A subclass implements ``answers(tokens, batch)``, which returns the probabilities (both images,
    fundus alone, OCT alone) of every task and, during training, a dictionary of its own losses.
    """

    evidential = False

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__()
        self.encoder = encoder
        self.tasks = tuple(tasks)
        self.support = TaskSupport(self.tasks)
        self.classes = {t: SPACES[t].num_classes for t in self.tasks}

    def encode(self, batch: dict) -> Tokens:
        return self.encoder(batch["fundus"], batch["oct"], batch["available"], batch["slice_mask"])

    def forward(self, batch: dict, return_attention: bool = False) -> ModelOutput:
        tokens = self.encode(batch)
        answers, losses = self.answers(tokens, batch)
        both, tasks = tokens.available.float(), {}
        for t in self.tasks:
            full, fundus, oct_only = (SoftmaxOpinion(p) for p in answers[t])
            tasks[t] = FusedTask(full, fundus, oct_only, both, both.new_zeros(len(both)), both.new_zeros(len(both), 4))
        return ModelOutput(tasks, None, {}, {}, losses if self.training else {})

    def usable(self, task: str, batch: dict) -> torch.Tensor:
        """Which images of every row (B, 2) are shown and belong to a modality that knows the task, on the CPU."""
        return batch["shown"] & torch.tensor([flag > 0 for flag in self.support.modalities(task)])

    def answers(self, tokens: Tokens, batch: dict) -> tuple[dict[str, tuple], dict[str, torch.Tensor]]:
        raise NotImplementedError

    def scaled(self, task: str, batch: dict, own: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """The own losses of a task with their published weight against the cross-entropy of the answers from both images."""
        on = batch["available"] * self.support.mask[self.tasks.index(task), :2] > 0  # on the device, unlike ``usable``
        share = pair_share(on, allowed_classes(batch[task])[1], batch["weight"])
        return {f"{name}_{task}": share * value for name, value in own.items()}

    def answer_by_rows(self, task: str, tokens: Tokens, batch: dict, network) -> tuple[tuple, dict]:
        """Ask ``network(key, tokens, on)`` separately about the eyes with both images, with fundus and with OCT.

        The key is "both", 0 or 1, and ``tokens`` holds only the rows of these eyes. Returns the three
        answers of every row and the raw results by key.
        """
        usable, k, device = self.usable(task, batch), self.classes[task], tokens.fundus.device
        pair, results = usable.all(1), {}
        for key, rows, on in (("both", pair, (True, True)), (0, usable[:, 0], (True, False)), (1, usable[:, 1], (False, True))):
            index = rows_of(rows, device)
            if len(index):
                results[key] = network(key, rows_of_tokens(tokens, index), on)
        uniform = tokens.fundus.new_full((len(usable), k), 1.0 / k)
        prob = lambda key: results[key]["logits"].softmax(-1)
        alone = [fill(uniform, rows_of(usable[:, m], device), prob(m)) if m in results else uniform for m in MODALITIES]
        full = uniform
        for m in MODALITIES:
            only = rows_of(usable[:, m] & ~pair, device)
            full = fill(full, only, alone[m][only])
        if "both" in results:
            full = fill(full, rows_of(pair, device), prob("both"))
        return (full, *alone), results


# ------------------------------------------------------------------------------------------ EyeMoSt+

ETA_WEIGHT, FUSED_CE, RANKING = 0.01, 0.5, 10.0  # weights of the modulated cross-entropy, the fused cross-entropy and the ranking loss (Eqs. 14, 17 and 18)


class NormalInverseGamma(nn.Module):
    """gamma, delta, alpha and beta of one image, one normal-inverse-gamma distribution per class."""

    def __init__(self, dim: int, classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.ReLU(), nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, classes)) for _ in range(4)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        gamma, delta, alpha, beta = (head(x).float() for head in self.heads)
        return gamma, F.softplus(delta).clamp(1e-3, 20.0), (F.softplus(alpha) + 1.0).clamp(max=20.0), F.softplus(beta) + 0.2


def student_t(gamma, delta, alpha, beta) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Location, squared scale and degrees of freedom of the marginal Student's t distribution."""
    return gamma, beta * (1.0 + delta) / (delta * alpha), 2.0 * alpha


def fuse_students(first: tuple, second: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The two distributions become one whose degrees of freedom are those of the less certain image.

    The less certain image is the one with fewer degrees of freedom in most classes.
    """
    (u1, s1, v1), (u2, s2, v2) = first, second
    fewer = (v1 < v2).sum(-1, keepdim=True), (v2 < v1).sum(-1, keepdim=True)
    lower = v1.amin(-1, keepdim=True) <= v2.amin(-1, keepdim=True)
    is_first = (fewer[0] > fewer[1]) | ((fewer[0] == fewer[1]) & lower)
    pick = lambda a, b: torch.where(is_first, a, b)
    sa, sb, va, vb = pick(s1, s2), pick(s2, s1), pick(v1, v2), pick(v2, v1)
    location = (v1 * u1 + v2 * u2) / (v1 + v2)
    scale = 0.5 * (sa + sb * vb * (va - 2.0) / (va * (vb - 2.0).clamp_min(1e-3)))
    return location, scale.clamp_min(1e-6), va


def nig_nll(y: torch.Tensor, gamma, delta, alpha, beta) -> torch.Tensor:
    """Negative log-likelihood of a value under the marginal distribution (Amini et al., 2020), element by element."""
    omega = 2.0 * beta * (1.0 + delta)
    return (
        0.5 * math.log(math.pi) - 0.5 * delta.log() - alpha * omega.log()
        + (alpha + 0.5) * (delta * (y - gamma) ** 2 + omega).log() + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)
    )


def student_nll(y: torch.Tensor, location, scale, freedom) -> torch.Tensor:
    return (
        0.5 * scale.log() + 0.5 * (math.pi * freedom).log() + 0.5 * (freedom + 1.0) * (1.0 + (y - location) ** 2 / (freedom * scale)).log()
        + torch.lgamma(0.5 * freedom) - torch.lgamma(0.5 * (freedom + 1.0))
    )


class EyeMoStPlus(PublishedModel):
    """EyeMoSt+: every image gives a Student's t distribution per class, and the two are fused.

    The classes are those of the report, three for DR and two for DME. The likelihoods regress every class
    to 0 or 1, and only for these classes does each label give all values. Finer classes would also lose the
    decision: with locations of 0 and 1, three summed NPDR grades always beat a single class. The runs set
    ``train.partitions: decision``, so that the label loss scores the same classes. The probability of a class
    is stored in the first of its fine classes, which leaves the calibration as it is for a softmax.

    The own terms are the likelihoods, the cross-entropy weighted by the evidence and the ranking loss, which
    keeps the confidence of a correct image below that of the pair. The equations describe one eye, so every
    term is a mean over the eyes. The label loss of the study replaces the cross-entropy of the fused answer.
    Single images and unpaired eyes take a part of that loss, so the own terms are scaled to keep their
    published weight against the cross-entropy of the fused answer.
    """

    ranking = RANKING
    over_batch = staticmethod(masked_mean)

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__(encoder, tasks, cfg)
        self.heads = nn.ModuleDict()
        for t in self.tasks:
            blocks = SPACES[t].decision
            members, first = torch.zeros(len(blocks), self.classes[t]), torch.zeros(len(blocks), self.classes[t])
            for own, block in enumerate(blocks):
                members[own, list(block)], first[own, block[0]] = 1.0, 1.0
            self.register_buffer(f"members_{t}", members, persistent=False)  # the fine classes of every class (J, K)
            self.register_buffer(f"first_{t}", first, persistent=False)
            self.heads[t] = nn.ModuleList(NormalInverseGamma(encoder.dim, len(blocks)) for _ in MODALITIES)

    def answers(self, tokens: Tokens, batch: dict) -> tuple[dict, dict]:
        pooled = [tokens.pooled(tokens.fundus, 0), tokens.pooled(tokens.oct, 1)]
        out, losses = {}, {}
        for t, heads in self.heads.items():
            on = batch["available"] * self.support.mask[self.tasks.index(t), :2]  # on the device, only for the masks below
            nig = [head(x) for head, x in zip(heads, pooled)]
            single = [student_t(*parameters) for parameters in nig]
            fused = fuse_students(*single)
            own = [s[0].softmax(-1) for s in (*single, fused)]
            prob = [p @ self.get_buffer(f"first_{t}") for p in own]
            uniform = torch.full_like(prob[0], 1.0 / self.classes[t])
            alone = [torch.where(on[:, m, None] > 0, prob[m], uniform) for m in MODALITIES]
            pair = (on > 0).all(-1)
            full = torch.where(pair[:, None], prob[2], torch.where(on[:, :1] > 0, alone[0], alone[1]))
            out[t] = (full, alone[0], alone[1])
            if self.training:
                allowed = batch[t] @ self.get_buffer(f"members_{t}").T > 0
                losses[f"eyemost_{t}"] = self._loss(allowed, batch["weight"], on > 0, pair, nig, fused, own)
        return out, losses

    def _loss(self, allowed: torch.Tensor, weight: torch.Tensor, on: torch.Tensor, pair: torch.Tensor, nig, fused, prob) -> torch.Tensor:
        """``allowed`` (B, J) flags the classes that a label leaves open: one, or all of them if the label is missing."""
        labelled = allowed.sum(-1) == 1
        target, known = allowed.float(), labelled[:, None].expand_as(allowed)
        total = 0.0
        for m in MODALITIES:
            gamma, delta, alpha, beta = nig[m]
            total = total + masked_mean(nig_nll(target, gamma, delta, alpha, beta), known & on[:, m, None])
            cross_entropy = -(target * prob[m].clamp_min(1e-7).log()).sum(-1)
            eta = (alpha + delta + 1.0 / beta).mean(-1)
            total = total + ETA_WEIGHT * masked_mean(eta * cross_entropy, labelled & on[:, m])
        total = total + masked_mean(student_nll(target, *fused), known & pair[:, None])
        confidence, correct = [p.amax(-1) for p in prob], [target.gather(-1, p.argmax(-1, keepdim=True)).squeeze(-1) for p in prob]
        ranking = sum(F.relu(confidence[m] - confidence[2]) * correct[m] for m in MODALITIES)  # one value for every eye, Eqs. 11 and 12
        return pair_share(on, labelled, weight) / FUSED_CE * (total + self.ranking * self.over_batch(ranking, labelled & pair))


class EyeMoStSummedRanking(EyeMoStPlus):
    """A check of the comparison: the released code adds up the ranking loss of a batch and averages all other terms, so with 16 pairs it is 16 times as strong."""

    over_batch = staticmethod(lambda ranking, rows: (ranking * rows).sum())


class EyeMoStNoRanking(EyeMoStPlus):
    """A check of the comparison: the ranking loss has ten times the weight of the other terms, so a weak result could come from it alone."""

    ranking = 0.0


# ------------------------------------------------------------------------------- prototypes of a class

class Prototypes(nn.Module):
    """A Gaussian per class, compared with the tokens of an image through sampled points.

    The similarity to a class is the mean cosine between the tokens and those of its points that are
    most similar to them. The noise is redrawn in every training step and fixed in the test.
    """

    def __init__(self, classes: int, dim: int, samples: int, top: int, seed: int) -> None:
        super().__init__()
        self.top = top
        noise = torch.randn(classes, samples, dim, generator=torch.Generator().manual_seed(seed))
        self.register_buffer("noise", noise, persistent=False)

    def gaussians(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and standard deviation of every class, (K, D) each."""
        raise NotImplementedError

    def similarity(self, direction: torch.Tensor) -> torch.Tensor:
        """``direction`` (B, D) is the mean of the unit tokens of an image; returns (B, K)."""
        mean, std = self.gaussians()
        noise = torch.randn_like(self.noise) if self.training else self.noise
        points = F.normalize(mean[:, None] + std[:, None] * noise, dim=-1)
        return torch.einsum("bd,ksd->bks", direction, points).topk(self.top, dim=-1).values.mean(-1)

    def draw(self, chosen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mean, standard deviation and a sample (the mean in the test) of the chosen class of every row."""
        mean, std = (x[chosen] for x in self.gaussians())
        return mean, std, mean + std * torch.randn_like(mean) if self.training else mean

    def divergence(self) -> torch.Tensor:
        """KL divergence to the standard normal distribution, sum over the classes and mean over the dimensions.

        The papers of IMDR and EDRL do not mention this term. Their released code has it and reduces it in this way.
        """
        mean, std = self.gaussians()
        return 0.5 * (std**2 + mean**2 - 1.0 - 2.0 * std.log()).mean(-1).sum()


class ClassProxies(Prototypes):
    """IMDR: mean and spread of every class are parameters."""

    def __init__(self, classes: int, dim: int, samples: int, top: int, seed: int) -> None:
        super().__init__(classes, dim, samples, top, seed)
        self.proxies = nn.Parameter(nn.init.xavier_uniform_(torch.empty(classes, 2 * dim)))

    def gaussians(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw = self.proxies.chunk(2, -1)
        return mean, F.softplus(raw)


class EssencePoints(Prototypes):
    """EDRL: an MLP predicts mean and spread of a class from its embedding."""

    def __init__(self, classes: int, dim: int, samples: int, top: int, seed: int) -> None:
        super().__init__(classes, dim, samples, top, seed)
        self.embedding = nn.Parameter(nn.init.xavier_uniform_(torch.empty(classes, dim)))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 2 * dim))

    def gaussians(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw = self.mlp(self.embedding).chunk(2, -1)
        return mean, F.softplus(raw)


def direction_of(tokens: torch.Tensor, reader, modality: int) -> torch.Tensor:
    """Mean of the unit tokens; its product with a unit point is the mean cosine over the tokens."""
    return reader.pooled(F.normalize(tokens, dim=-1), modality)


def prototype_loss(own: torch.Tensor, others: torch.Tensor | None, y: torch.Tensor) -> torch.Tensor:
    """Similarity to the wrong classes minus similarity to the right one, mean over the labelled rows.

    ``own`` (B, K) are the similarities to the points of the same modality. With ``others``, those of the
    other modality, all its classes are negatives as well. For an exact label these are 2K - 1 points, the
    number in Eq. 1 of EDRL, and the point of the right class in the other modality is one of them.
    """
    allowed, labelled = allowed_classes(y)
    right = own.masked_fill(~allowed, -torch.inf).amax(-1)
    wrong, count = (own * ~allowed).sum(-1), (~allowed).sum(-1)
    if others is not None:
        wrong, count = wrong + others.sum(-1), count + others.shape[-1]
    return masked_mean(wrong / count.clamp_min(1) - right, labelled)


# ---------------------------------------------------------------------------------------------- attention

def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, d = x.shape
    return x.view(b, n, heads, d // heads).transpose(1, 2)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor | None, heads: int) -> torch.Tensor:
    """Multi-head attention of (B, N, D) inputs; ``bias`` (B, keys) is added to the logits, -inf hides a key."""
    mask = None if bias is None else bias[:, None, None, :].to(q.dtype)
    q, k, v = (split_heads(x, heads) for x in (q, k, v))
    if q.shape[2] == 1:  # written out, because the kernel of PyTorch needs about eight times as long for a single query
        logits = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        h = (logits if mask is None else logits + mask).softmax(-1) @ v
    else:
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return h.transpose(1, 2).flatten(2)


def token_bias(tokens: Tokens, modality: int) -> torch.Tensor:
    return tokens.oct_bias if modality else tokens.fundus.new_zeros(tokens.fundus.shape[:2])


def rows_of_tokens(tokens: Tokens, rows: torch.Tensor) -> Tokens:
    return Tokens(tokens.fundus[rows], tokens.oct[rows], tokens.oct_bias[rows], tokens.available[rows])


# -------------------------------------------------------------------------------------------------- IMDR

IMDR_POINTS, IMDR_TOP, IMDR_DIM = 750, 150, 256
MI_WEIGHT, PROXY_WEIGHT, PROXY_KL = 0.001, 1.0, 0.01
IMDR_TAU = 4.0  # best value in the paper's own test (Fig. 6b); the released code has 2


def mlp_norm(dim_in: int, dim_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim_in, dim_out), nn.BatchNorm1d(dim_out), nn.ReLU(), nn.Linear(dim_out, dim_out))


class ImdrNetwork(nn.Module):
    """IMDR for one task: joint proxies, product of experts and disentangled attention; teacher and student have one each.

    A student rebuilds the feature of the missing image from the shared feature and that of its own image.
    """

    def __init__(self, dim: int, classes: int, dropout: float, seed: int, student: bool = False, heads: int = 8) -> None:
        super().__init__()
        z = IMDR_DIM
        self.heads = heads
        self.tokens = nn.ModuleList(
            nn.Sequential(
                nn.Linear(dim, 2 * z), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * z, 2 * z), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * z, z)
            ) for _ in MODALITIES
        )
        self.proxies = nn.ModuleList(ClassProxies(classes, z, IMDR_POINTS, IMDR_TOP, seed + m) for m in MODALITIES)
        self.mean = nn.ModuleList(mlp_norm(z, dim) for _ in MODALITIES)
        self.log_var = nn.ModuleList(mlp_norm(z, dim) for _ in MODALITIES)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)  # one projector for the fused sample and both images
        self.out = nn.Linear(dim, dim)
        self.rebuild = nn.ModuleList(nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim)) for _ in MODALITIES) if student else None
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(3 * dim, 64), nn.ReLU(), nn.Linear(64, classes))

    def forward(self, tokens: Tokens, on: tuple[bool, bool]) -> dict:
        streams, similarity = (tokens.fundus, tokens.oct), {}
        precision = 1.0  # of the standard normal prior
        weighted = 0.0
        for m in MODALITIES:
            if on[m]:
                similarity[m] = self.proxies[m].similarity(direction_of(self.tokens[m](streams[m]), tokens, m))
                _, _, point = self.proxies[m].draw(similarity[m].argmax(-1))
                inverse = (-self.log_var[m](point).float().clamp(-10.0, 10.0)).exp()
                precision, weighted = precision + inverse, weighted + inverse * self.mean[m](point).float()
        mean, std = weighted / precision, precision ** -0.5
        joint = mean + std * torch.randn_like(mean) if self.training else mean
        q_s, k_s, v_s = self.qkv(joint[:, None]).chunk(3, -1)
        parts, keys, values, biases = {}, [k_s], [v_s], [joint.new_zeros(len(joint), 1)]
        for m in MODALITIES:
            if on[m]:
                q, k, v = self.qkv(streams[m]).chunk(3, -1)
                bias = token_bias(tokens, m)
                parts[m] = tokens.pooled(self.out(attend(q, k, v, bias, self.heads)), m)
                keys, values = [*keys, k], [*values, v]
                biases = [*biases, bias - bias.logsumexp(-1, keepdim=True)]  # the sample and each image start with the same weight
        shared = self.out(attend(q_s, torch.cat(keys, 1), torch.cat(values, 1), torch.cat(biases, 1), self.heads))[:, 0]
        images = [parts[m] if on[m] else self.rebuild[m](torch.cat([shared, parts[1 - m]], -1)) for m in MODALITIES]
        features = torch.cat([shared, *images], -1)
        return {"logits": self.head(features).float(), "features": features, "similarity": similarity, "shared": shared, "images": images}

    def divergence(self) -> torch.Tensor:
        return sum(proxies.divergence() for proxies in self.proxies)


class Club(nn.Module):
    """Upper bound of the mutual information of two vectors (CLUB, Cheng et al., ICML 2020) with unit variance.

    Mutual information is never negative. An estimate below zero only shows that the estimator lags behind the
    features, and it counts as zero, because otherwise longer and longer features would lower the loss without end.
    """

    def __init__(self, dim_x: int, dim_y: int, hidden: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim_x, hidden), nn.ReLU(), nn.Linear(hidden, dim_y))

    def bound(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The estimator is held fixed; only x and y receive a gradient."""
        frozen = {name: p.detach() for name, p in self.net.named_parameters()}
        guess = torch.func.functional_call(self.net, frozen, (x,))
        own = -0.5 * (guess - y).pow(2).sum(-1)
        every = -0.5 * (guess[:, None] - y[None]).pow(2).sum(-1)
        return (own.mean() - every.mean()).clamp_min(0.0)

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Teaches the estimator. A mean over the dimensions keeps its gradient small, because all gradients are clipped together."""
        return 0.5 * (self.net(x.detach()) - y.detach()).pow(2).mean()


def class_relation(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """Log of the softmax over the cosines between the columns of the logits of a batch (C, C)."""
    columns = F.normalize(logits, dim=0)
    return F.log_softmax(columns.T @ columns / tau, dim=-1)


def kl_rows(target: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """KL(target || value) of every row of two log-probability matrices; the target gets no gradient."""
    return (target.detach().exp() * (target.detach() - value)).sum(-1)


class Imdr(PublishedModel):
    """IMDR: a teacher answers eyes with both images, a student with the same network eyes with one; they train together.

    The student learns from the same labels, the similarity of its features to those of the teacher
    and the relation between the classes in the teacher's logits.
    """

    mi_weight = MI_WEIGHT

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__(encoder, tasks, cfg)
        dim, dropout = encoder.dim, cfg["dropout"]
        self.teacher = nn.ModuleDict({t: ImdrNetwork(dim, self.classes[t], dropout, 10 * i) for i, t in enumerate(self.tasks)})
        self.student = nn.ModuleDict({t: ImdrNetwork(dim, self.classes[t], dropout, 10 * i + 5, student=True) for i, t in enumerate(self.tasks)})
        if self.mi_weight:
            self.shared_images = nn.ModuleDict({t: Club(dim, 2 * dim) for t in self.tasks})  # I(shared, [R_f, R_o])
            self.between_images = nn.ModuleDict({t: Club(dim, dim) for t in self.tasks})     # I(R_f, R_o)

    def answers(self, tokens: Tokens, batch: dict) -> tuple[dict, dict]:
        out, losses = {}, {}
        for t in self.tasks:
            ask = lambda key, part, on, t=t: (self.teacher if key == "both" else self.student)[t](part, on)
            out[t], results = self.answer_by_rows(t, tokens, batch, ask)
            if self.training:
                losses |= self.scaled(t, batch, self._losses(t, batch[t], self.usable(t, batch), results))
                if self.mi_weight and "both" in results:
                    losses[f"imdr_mi_fit_{t}"] = self._fit(t, results["both"])
        return out, losses

    def _fit(self, t: str, both: dict) -> torch.Tensor:
        """Teaches only the two estimators of the mutual information. It shares nothing with the other losses but the clipping of the gradients."""
        shared, images = both["shared"], both["images"]
        return self.shared_images[t].fit(shared, torch.cat(images, -1)) + self.between_images[t].fit(images[0], images[1])

    def _losses(self, t: str, y: torch.Tensor, usable: torch.Tensor, results: dict) -> dict:
        device, networks, pair = y.device, [self.teacher[t], self.student[t]], usable.all(1)
        both, single = results.get("both"), {m: results[m] for m in MODALITIES if m in results}
        losses = {"imdr_divergence": PROXY_KL * sum(n.divergence() for n in networks)}
        proxy = []
        if both is not None:
            y_pair = y[rows_of(pair, device)]
            proxy.append(0.5 * sum(prototype_loss(both["similarity"][m], None, y_pair) for m in MODALITIES))
        if single:
            proxy.append(sum(prototype_loss(one["similarity"][m], None, y[rows_of(usable[:, m], device)]) for m, one in single.items()) / len(single))
        losses["imdr_proxy"] = PROXY_WEIGHT * sum(proxy) if proxy else y.sum() * 0.0
        if both is None:
            return losses
        shared, images = both["shared"], both["images"]
        if self.mi_weight:
            losses["imdr_mi"] = self.mi_weight * (
                self.shared_images[t].bound(shared, torch.cat(images, -1)) + self.between_images[t].bound(images[0], images[1])
            )
        for m, one in single.items():
            place = rows_of(pair[usable[:, m]], device)  # the pairs within the rows of this student answer
            if len(place) == 0:
                continue
            feature = kl_rows((both["features"] / IMDR_TAU).log_softmax(-1), (one["features"][place] / IMDR_TAU).log_softmax(-1)).mean()
            relation = kl_rows(class_relation(both["logits"], IMDR_TAU), class_relation(one["logits"][place], IMDR_TAU)).sum()  # over the classes, Eq. 2
            losses[f"imdr_feature_{m}"], losses[f"imdr_relation_{m}"] = 0.5 * feature, 0.5 * relation  # mean over the two incomplete inputs
        return losses


class ImdrNoBound(Imdr):
    """A check of the comparison: the paper leaves the weight of the bound on the mutual information open, so a weak result could come from the choice made here."""

    mi_weight = 0.0


# -------------------------------------------------------------------------------------------------- EDRL

EDRL_POINTS, EDRL_TOP = 800, 100
MATCHING, EDRL_KL, DECORRELATION, OFF_DIAGONAL, DISTIL = 0.3, 0.01, 0.001, 0.0051, 1.0


class GuidedAttention(nn.Module):
    """A guiding token reads the tokens of an image: attention, feed-forward layer and residual connections."""

    def __init__(self, dim: int, heads: int = 8, expand: int = 3) -> None:
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim) for _ in range(4))
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, expand * dim), nn.ReLU(), nn.Linear(expand * dim, dim))

    def forward(self, query: torch.Tensor, tokens: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        q = query[:, None]
        h = self.out(attend(self.q(q), self.k(tokens), self.v(tokens), bias, self.heads))
        h = self.norm(h + q)
        return F.relu(h + self.ffn(h))[:, 0]


class EdrlNetwork(nn.Module):
    """EDRL for one task: essence points, then common and unique features of both images.

    The points are learned, so both branches answer in any case. The branch of a missing image reads one empty token.
    """

    def __init__(self, dim: int, classes: int, seed: int) -> None:
        super().__init__()
        guide = lambda: nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.points = nn.ModuleList(EssencePoints(classes, dim, EDRL_POINTS, EDRL_TOP, seed + m) for m in MODALITIES)
        self.project = nn.ModuleList(nn.Linear(dim, 2 * dim) for _ in MODALITIES)  # one half unique, one half common
        self.guide_unique, self.guide_common = nn.ModuleList(guide() for _ in MODALITIES), guide()
        self.unique = nn.ModuleList(GuidedAttention(dim) for _ in MODALITIES)
        self.common = nn.ModuleList(GuidedAttention(dim) for _ in MODALITIES)
        # The released code normalizes the unique features over the batch. The answers from both images, from the
        # photograph and from OCT have statistics of their own, because one training step computes them apart.
        self.norm = nn.ModuleDict({f"{key}_{m}": nn.BatchNorm1d(dim, affine=False) for key in ("both", *MODALITIES) for m in MODALITIES})
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(3 * dim, 64), nn.ReLU(), nn.Linear(64, classes))

    def forward(self, key: str | int, tokens: Tokens, on: tuple[bool, bool]) -> dict:
        streams, similarity, across = (tokens.fundus, tokens.oct), {}, {}
        for m in MODALITIES:
            if on[m]:
                direction = direction_of(streams[m], tokens, m)
                similarity[m], across[m] = (self.points[i].similarity(direction) for i in (m, 1 - m))
        chosen = sum(similarity.values()).argmax(-1)  # the joint distribution combines the points of one class
        mean, std, point = zip(*(points.draw(chosen) for points in self.points))
        inverse = [x.clamp_min(1e-4) ** -2 for x in std]
        precision = inverse[0] + inverse[1]
        joint = (mean[0] * inverse[0] + mean[1] * inverse[1]) / precision
        joint = self.guide_common(joint + precision**-0.5 * torch.randn_like(joint) if self.training else joint)
        unique, common = [], []
        for m in MODALITIES:
            stream, bias = (streams[m], token_bias(tokens, m)) if on[m] else (streams[m].new_zeros(len(joint), 1, joint.shape[-1]), None)
            own, shared = self.project[m](stream).chunk(2, -1)
            unique.append(self.norm[f"{key}_{m}"](self.unique[m](self.guide_unique[m](point[m]), own, bias).float()))
            common.append(self.common[m](joint, shared, bias))
        features = torch.cat([unique[0], common[0] + common[1], unique[1]], -1)
        return {
            "logits": self.head(features).float(), "features": features, "similarity": similarity, "across": across,
            "unique": unique, "common": common,
        }


def standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0, unbiased=False).clamp_min(1e-4)


def correlation_loss(common: list[torch.Tensor], unique: list[torch.Tensor]) -> torch.Tensor:
    """Common features of the two images should correlate, unique ones not (cross-correlation as in Barlow Twins)."""
    total = 0.0
    for (a, b), same in ((common, 1.0), (unique, 0.0)):
        a, b = standardise(a.float()), standardise(b.float())
        c = a.T @ b / len(a)
        diagonal = torch.diagonal(c)
        total = total + (same - diagonal).pow(2).sum() + OFF_DIAGONAL * (c.pow(2).sum() - diagonal.pow(2).sum())
    return 0.5 * total


def multi_kernel_mmd(x: torch.Tensor, y: torch.Tensor, kernels: int = 5, factor: float = 2.0) -> torch.Tensor:
    """Maximum mean discrepancy with a sum of Gaussian kernels whose widths follow the mean distance (Long et al., 2015).

    As in the released code, the gradient also passes through the widths, so a common scale of all features has no effect.
    """
    joined = torch.cat([x, y]).float()
    distance = (joined[:, None] - joined[None]).pow(2).sum(-1)
    n = len(joined)
    width = (distance.sum() / (n * n - n)).clamp_min(1e-6) / factor ** (kernels // 2)
    kernel = sum(torch.exp(-distance / (width * factor**i)) for i in range(kernels))
    p = len(x)
    return kernel[:p, :p].mean() + kernel[p:, p:].mean() - 2.0 * kernel[:p, p:].mean()


def js_logits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    p, q = a.log_softmax(-1), b.log_softmax(-1)
    mix = torch.logsumexp(torch.stack([p, q]), 0) - math.log(2.0)
    return 0.5 * ((p.exp() * (p - mix)).sum(-1) + (q.exp() * (q - mix)).sum(-1)).mean()


class Edrl(PublishedModel):
    """EDRL: one network answers complete and incomplete eyes, and a self-distillation brings these answers together."""

    js_weight = 1.0  # of the Jensen-Shannon divergence between the answers

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__(encoder, tasks, cfg)
        self.network = nn.ModuleDict({t: EdrlNetwork(encoder.dim, self.classes[t], 10 * i + 100) for i, t in enumerate(self.tasks)})

    def answers(self, tokens: Tokens, batch: dict) -> tuple[dict, dict]:
        out, losses = {}, {}
        for t, network in self.network.items():
            out[t], results = self.answer_by_rows(t, tokens, batch, network)
            if self.training:
                losses |= self.scaled(t, batch, self._losses(t, batch[t], self.usable(t, batch), results))
        return out, losses

    def _losses(self, t: str, y: torch.Tensor, usable: torch.Tensor, results: dict) -> dict:
        device, network, pair = y.device, self.network[t], usable.all(1)
        single = {m: results[m] for m in MODALITIES if m in results}
        matching = sum(
            prototype_loss(one["similarity"][m], one["across"][m], y[rows_of(usable[:, m], device)]) for m, one in single.items()
        ) if single else y.sum() * 0.0
        losses = {"edrl_matching": MATCHING * matching, "edrl_divergence": EDRL_KL * sum(points.divergence() for points in network.points)}
        full = results.get("both")
        if full is not None and len(full["logits"]) > 1:
            losses["edrl_correlation"] = DECORRELATION * correlation_loss(full["common"], full["unique"])
            for m, one in single.items():
                place = rows_of(pair[usable[:, m]], device)
                if len(place) == 0:
                    continue
                discrepancy = multi_kernel_mmd(one["features"][place], full["features"])  # as in the released code, both sides learn
                losses[f"edrl_distil_{m}"] = 0.5 * DISTIL * (discrepancy + self.js_weight * js_logits(one["logits"][place], full["logits"]))
        return losses


class EdrlNoJs(Edrl):
    """A check of the comparison: the released code switches off the Jensen-Shannon divergence of the paper and keeps only the discrepancy of the features."""

    js_weight = 0.0


# ------------------------------------------------------------------------------------------------- FOCUS

ROUTING_TEMPERATURE, GROUNDING_TEMPERATURE, MOMENTS = 1.0, 0.1, 5
GROUND, ORTHOGONAL, ALIGN = 0.1, 0.1, 0.1
FOCUS_HEADS, FOCUS_DROPOUT = 4, 0.1


class AnchorFusion(nn.Module):
    """The frozen fusion of the synergy anchor: from one vector per image to the vector of an eye.

    The anchor is a network with concatenated features, trained from scratch (training/anchor.py).
    Its encoders ran once for every image; only its slice attention and its fusion remain here.
    """

    def __init__(self, dim: int, cfg: dict) -> None:
        super().__init__()
        self.slice_attention, self.joint = SliceAttention(dim), FeatureFusion("concat", dim, cfg["heads"], cfg["dropout"])
        self.eval().requires_grad_(False)

    def load(self, anchor: BaselineModel) -> None:
        self.slice_attention.load_state_dict(anchor.encoder.slice_attention.state_dict())
        self.joint.load_state_dict(anchor.joint.state_dict())

    def train(self, mode: bool = True) -> AnchorFusion:
        return super().train(False)  # the anchor is finished, so its dropout stays off

    def forward(self, fundus: torch.Tensor, scans: torch.Tensor, mask: torch.Tensor, slice_mask: torch.Tensor) -> torch.Tensor:
        """fundus (B, D) and scans (B, S, D) are the mean tokens of the images; mask (B, 2) says which are used."""
        bias = self.slice_attention(scans, slice_mask.bool() & (mask[:, 1] > 0)[:, None])
        tokens = Tokens(fundus[:, None], scans, bias, mask)
        return self.joint(tokens, (tokens.fundus, tokens.oct), mask)


def orthogonality(g: torch.Tensor, s: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """Mean absolute cosine of the general and the specific feature of the images present, (B, M, D) and (B, M)."""
    per_row = (F.cosine_similarity(g, s, dim=-1).abs() * on).sum(1) / on.sum(1).clamp_min(1.0)
    return masked_mean(per_row, on.sum(1) > 0)


def central_moments(x: torch.Tensor, y: torch.Tensor, order: int = MOMENTS, width: float = 2.0) -> torch.Tensor:
    """Central moment discrepancy (Zellinger et al., 2017) of features that tanh keeps between -1 and 1."""
    x, y = torch.tanh(x), torch.tanh(y)
    mean_x, mean_y = x.mean(0), y.mean(0)
    total = (mean_x - mean_y).norm() / width
    for t in range(2, order + 1):
        total = total + ((x - mean_x) ** t).mean(0).sub(((y - mean_y) ** t).mean(0)).norm() / width**t
    return total


def grounding(fused: torch.Tensor, anchor: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """Every fused feature should find the anchor of its own eye among those of the batch (InfoNCE)."""
    similarity = F.normalize(fused.float(), dim=-1) @ F.normalize(anchor.float(), dim=-1).T / GROUNDING_TEMPERATURE
    log_prob = similarity.masked_fill(~on[None], -torch.inf).log_softmax(-1)
    return masked_mean(-torch.diagonal(log_prob).masked_fill(~on, 0.0), on)


class Focus(PublishedModel):
    """FOCUS: general and specific features, a frozen synergy anchor and routing for every class.

    The input tokens carry one more token per image, the vector of that image from the anchor.
    """

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__(encoder, tasks, cfg)
        dim, start = encoder.dim, 0
        self.slices = {}
        for t in self.tasks:
            self.slices[t], start = slice(start, start + self.classes[t]), start + self.classes[t]
        self.outputs = start
        mapper = lambda: nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(FOCUS_DROPOUT), nn.Linear(dim, dim))
        self.specific = nn.ModuleList(mapper() for _ in MODALITIES)
        self.general = mapper()  # shared by the modalities
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attention = nn.MultiheadAttention(dim, FOCUS_HEADS, FOCUS_DROPOUT, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.head_general, self.head_anchor = nn.Linear(dim, start), nn.Linear(dim, start)
        self.head_specific = nn.ModuleList(nn.Linear(dim, start) for _ in MODALITIES)
        self.router = nn.Sequential(nn.Linear(4 * dim, dim), nn.GELU(), nn.Linear(dim, 4 * start))
        self.anchor = AnchorFusion(dim, cfg)

    def encode(self, batch: dict) -> Tokens:
        return self.encoder(batch["fundus"][:, :-1], batch["oct"][:, :, :-1], batch["available"], batch["slice_mask"])

    def answers(self, tokens: Tokens, batch: dict) -> tuple[dict, dict]:
        available, d = tokens.available.float(), self.encoder.dim
        anchors = batch["fundus"][:, -1, :d].float(), batch["oct"][:, :, -1, :d].float()
        x, out, results = [tokens.pooled(tokens.fundus, 0), tokens.pooled(tokens.oct, 1)], {t: () for t in self.tasks}, []
        for alone in (torch.ones(2, device=available.device), *torch.eye(2, device=available.device)):
            mask = available * alone
            results.append(self._answer(x, mask, anchors, batch["slice_mask"]))
            for t, part in self.slices.items():
                prob = results[-1]["logits"][:, part].softmax(-1)
                out[t] += (torch.where(mask.sum(1, keepdim=True) > 0, prob, torch.full_like(prob, 1.0 / prob.shape[-1])),)
        if not self.training:
            return out, {}
        full, pair = results[0], rows_of(batch["shown"].all(1), available.device)
        losses = {
            "focus_ground": GROUND * grounding(full["fused"], full["anchor"], available.sum(1) > 0),
            "focus_orthogonal": ORTHOGONAL * orthogonality(full["general"], full["specific"], available),
        }
        if len(pair) > 1:
            losses["focus_align"] = ALIGN * central_moments(full["general"][pair, 0], full["general"][pair, 1])
        return out, losses

    def _answer(self, x: list[torch.Tensor], mask: torch.Tensor, anchors: tuple[torch.Tensor, torch.Tensor], slice_mask: torch.Tensor) -> dict:
        b, on = len(mask), mask[..., None]
        specific = torch.stack([phi(v) for phi, v in zip(self.specific, x)], 1) * on
        general = self.general(torch.stack(x, 1)) * on
        sequence = torch.cat([self.cls.expand(b, -1, -1), general], 1)
        hidden = torch.cat([torch.ones_like(mask[:, :1]), mask], 1) == 0
        summary = self.attention(sequence, sequence, sequence, key_padding_mask=hidden, need_weights=False)[0][:, 0]
        anchor = self.anchor(anchors[0], anchors[1], mask, slice_mask)
        fused = self.fuse(torch.cat([summary, specific.flatten(1)], -1))
        logits = torch.stack([self.head_general(summary), self.head_anchor(anchor), *(h(s) for h, s in zip(self.head_specific, specific.unbind(1)))], -1)
        scores = self.router(torch.cat([summary, anchor, specific.flatten(1)], -1)).view(b, self.outputs, 4)
        absent = torch.cat([torch.zeros_like(mask), 1.0 - mask], 1)[:, None] > 0  # the general and the anchor branch always answer
        weight = (scores / ROUTING_TEMPERATURE).masked_fill(absent, -torch.inf).softmax(-1)
        return {"logits": (weight * logits).sum(-1).float(), "general": general, "specific": specific, "anchor": anchor, "fused": fused, "weight": weight}


MODELS = {"eyemost": EyeMoStPlus, "imdr": Imdr, "edrl": Edrl, "focus": Focus, "eyemost_summed_ranking": EyeMoStSummedRanking, "eyemost_no_ranking": EyeMoStNoRanking, "imdr_no_bound": ImdrNoBound, "edrl_no_js": EdrlNoJs}
