"""Task-conditioned evidence algebra (contribution 3, TCUF).

For task t with K classes, modality m gives non-negative class evidence from a shared
stream s_m (what the other modality could also see) and a private stream p_m (what only
this modality sees). Every opinion can be discounted by a trust value tau in [0, 1]:

    D_tau(e) = tau e / (1 + (1 - tau) E / K),   E = sum(e)
             = belief tau b,  uncertainty 1 - tau (1 - u),  probability tau p + (1 - tau) / K

With availability a_m in {0, 1} and reliability rho_m in (0, 1) the fused opinion is

    (p'_m, s'_m) = a_m D_{rho_m}(p_m + s_m), split in the same proportion
    e = p'_f + p'_o                                    unique evidence      -> added
      + once(s'_f, s'_o)                               redundant evidence   -> counted once
      + a_f a_o D_{rho_f rho_o}(synergy)               synergistic evidence -> needs both
    e' = D_kappa(e),   alpha = 1 + e',   prob = alpha / S,   u = K / S,   S = sum(alpha)

    once(a, b) = max(a, b) * max(sum a, sum b) / sum(max(a, b))      class-wise maximum, total of the larger
    kappa      = 1 - JS(P_f, P_o) / ln 2 * (1 - u_f)(1 - u_o)        opinions after the discount

P_m are the probabilities of the classes between which a disagreement matters (LabelSpace.decision,
for example DME against no DME). Two images that agree on DME but not on the centre do not conflict.

Consequences used by the paper and checked in tests/test_fusion.py:
  * A missing modality adds exactly zero evidence and leaves the other opinion unchanged.
  * Without conflict (kappa = 1), adding a modality can never raise the uncertainty u. In
    general it does not exactly if kappa (1 - u_both) >= 1 - min(u_f, u_o).
  * Redundant evidence never exceeds the larger of its two sources, also if they disagree. An
    exact copy of the shared evidence adds nothing if both modalities are fully trusted.
  * Two certain but contradictory opinions drive kappa to 0 and u to 1 (abstain). Scaling
    the evidence by kappa instead does not do this, because certain opinions stay certain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from losses.label_space import SPACES, Partition, aggregate


@dataclass
class Opinion:
    """A Dirichlet opinion."""

    alpha: torch.Tensor

    @property
    def prob(self) -> torch.Tensor:
        return self.alpha / self.alpha.sum(-1, keepdim=True)

    @property
    def uncertainty(self) -> torch.Tensor:
        return self.alpha.shape[-1] / self.alpha.sum(-1)


@dataclass
class SoftmaxOpinion:
    """Softmax prediction with normalised entropy as its uncertainty."""

    prob: torch.Tensor

    @property
    def uncertainty(self) -> torch.Tensor:
        p = self.prob.clamp_min(1e-7)
        return -(p * p.log()).sum(-1) / math.log(p.shape[-1])


@dataclass(frozen=True)
class FusionRule:
    """How the opinions of the two modalities become one; the default is TCUF."""

    redundancy: str = "once"      # shared evidence: once | max | mean | min | sum
    conflict: str = "opinion"     # opinion = D_kappa, evidence = kappa * e, none
    whole: str | None = None      # rules that ignore the shared/private split, see pool_opinions


# Other rules on the same trained network, so that only the rule differs. Those with ``whole`` see the complete
# evidence of each modality and therefore use neither the synergy evidence nor the conflict discount.
RULES = {
    "probability_average": FusionRule(whole="average"),
    "product_of_experts": FusionRule(whole="product"),        # ProbEn (Chen et al., 2022)
    "dempster": FusionRule(whole="dempster"),                 # TMC (Han et al., 2021)
    "evidence_average": FusionRule(whole="mean"),             # averaging belief fusion, ECML (Xu et al., 2024)
    "evidence_sum": FusionRule(whole="sum"),                  # cumulative belief fusion (independent sources)
    "cautious": FusionRule(whole="max"),                      # normalised cautious rule (Denoeux, 2008)
    "shared_sum": FusionRule(redundancy="sum"),               # double counting
    "shared_max": FusionRule(redundancy="max"),               # cautious rule on the shared part
    "shared_mean": FusionRule(redundancy="mean"),             # partial dependence (Josang et al., 2006)
    "shared_min": FusionRule(redundancy="min"),               # only what both agree on
    "no_conflict": FusionRule(conflict="none"),
    "evidence_conflict": FusionRule(conflict="evidence"),
}


@dataclass
class FusedTask:
    full: Opinion                 # uses every available modality
    fundus: Opinion               # what the model reports when only fundus is given
    oct: Opinion                  # what the model reports when only OCT is given
    reliability: torch.Tensor     # (B, 2)
    conflict: torch.Tensor        # (B,)
    contributions: torch.Tensor   # (B, 4) evidence mass: fundus-unique, OCT-unique, redundant, synergy


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence normalised to [0, 1]."""
    p, q = p.float().clamp_min(1e-7), q.float().clamp_min(1e-7)
    m = 0.5 * (p + q)
    js = 0.5 * (p * (p / m).log()).sum(-1) + 0.5 * (q * (q / m).log()).sum(-1)
    return (js / math.log(2)).clamp(0.0, 1.0)


def trust_factor(evidence: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
    """Factor f with f * evidence = D_trust(evidence); trust (B, 1) in [0, 1]."""
    return trust / (1.0 + (1.0 - trust) * evidence.sum(-1, keepdim=True) / evidence.shape[-1])


def redundant_evidence(a: torch.Tensor, b: torch.Tensor, both: torch.Tensor, rule: str) -> torch.Tensor:
    """Evidence that the two modalities share. An absent modality has zero evidence."""
    if rule == "sum":
        return a + b
    if rule == "mean":
        return torch.where(both, 0.5 * (a + b), a + b)
    if rule == "min":
        return torch.where(both, torch.minimum(a, b), a + b)
    largest = torch.maximum(a, b)
    if rule == "max":
        return largest
    if rule == "once":
        total = torch.maximum(a.sum(-1, keepdim=True), b.sum(-1, keepdim=True))
        return largest * total / largest.sum(-1, keepdim=True).clamp_min(1e-8)
    raise ValueError(f"unknown redundancy rule: {rule}")


def dempster(a: Opinion, b: Opinion, available: torch.Tensor) -> Opinion:
    """Reduced Dempster rule for two Dirichlet opinions (Han et al., TMC)."""
    k = a.alpha.shape[-1]

    def split(op: Opinion, on: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = 1.0 + (op.alpha - 1.0) * on[:, None]
        s = alpha.sum(-1, keepdim=True)
        return (alpha - 1.0) / s, k / s

    (b1, u1), (b2, u2) = split(a, available[:, 0]), split(b, available[:, 1])
    conflict = b1.sum(-1, keepdim=True) * b2.sum(-1, keepdim=True) - (b1 * b2).sum(-1, keepdim=True)
    scale = 1.0 / (1.0 - conflict).clamp_min(1e-6)
    belief = scale * (b1 * b2 + b1 * u2 + b2 * u1)
    u = (scale * u1 * u2).clamp_min(1e-6)
    return Opinion(1.0 + belief * k / u)


def pool_probabilities(probs: list[torch.Tensor], on: torch.Tensor, rule: str) -> torch.Tensor:
    """Linear (average) or logarithmic (product) pooling over the modalities switched on.

    Without any modality the result is uniform.
    """
    stacked = torch.stack(probs, 1)
    if rule == "product":
        return ((stacked.clamp_min(1e-7).log() * on[:, :, None]).sum(1)).softmax(-1)
    count = on.sum(1, keepdim=True)
    mean = (stacked * on[:, :, None]).sum(1) / count.clamp_min(1.0)
    return torch.where(count > 0, mean, torch.full_like(mean, 1.0 / mean.shape[-1]))


def pool_opinions(a: Opinion, b: Opinion, available: torch.Tensor, rule: str) -> Opinion | SoftmaxOpinion:
    """Rules that see two complete opinions and nothing of the shared/private split."""
    if rule == "dempster":
        return dempster(a, b, available)
    if rule in ("average", "product"):
        return SoftmaxOpinion(pool_probabilities([a.prob, b.prob], available, rule))
    both = (available > 0).all(-1, keepdim=True)
    return Opinion(1.0 + redundant_evidence(a.alpha - 1.0, b.alpha - 1.0, both, rule))


def combine_evidence(
    private_f: torch.Tensor,
    private_o: torch.Tensor,
    shared_f: torch.Tensor,
    shared_o: torch.Tensor,
    synergy: torch.Tensor,
    reliability: torch.Tensor,
    available: torch.Tensor,
    rule: FusionRule = FusionRule(),
    decision: Partition | None = None,
) -> FusedTask:
    """Pure function implementing the algebra in the module docstring.

    Without ``decision`` every fine class counts as a different answer.
    """
    on = available.to(reliability.dtype)
    both = (available > 0).all(-1, keepdim=True)
    trust_f, trust_o = reliability[:, :1], reliability[:, 1:]
    r_f = on[:, :1] * trust_factor(private_f + shared_f, trust_f)
    r_o = on[:, 1:] * trust_factor(private_o + shared_o, trust_o)
    unique_f, unique_o, red_f, red_o = r_f * private_f, r_o * private_o, r_f * shared_f, r_o * shared_o
    redundant = redundant_evidence(red_f, red_o, both, rule.redundancy)
    joint = synergy * trust_factor(synergy, both * trust_f * trust_o)

    only_f = Opinion(1.0 + unique_f + red_f)
    only_o = Opinion(1.0 + unique_o + red_o)
    # An absent modality is vacuous (u = 1), so it never causes conflict.
    answers = [op.prob if decision is None else aggregate(op.prob, decision) for op in (only_f, only_o)]
    conflict = js_divergence(*answers) * (1.0 - only_f.uncertainty) * (1.0 - only_o.uncertainty)

    if rule.whole:
        full = pool_opinions(only_f, only_o, on, rule.whole)
    else:
        evidence, kappa = unique_f + unique_o + redundant + joint, (1.0 - conflict)[:, None]
        if rule.conflict == "opinion":
            evidence = evidence * trust_factor(evidence, kappa)
        elif rule.conflict == "evidence":
            evidence = evidence * kappa
        elif rule.conflict != "none":
            raise ValueError(f"unknown conflict rule: {rule.conflict}")
        full = Opinion(1.0 + evidence)
    contributions = torch.stack([x.sum(-1) for x in (unique_f, unique_o, redundant, joint)], dim=-1)
    return FusedTask(full, only_f, only_o, reliability * on, conflict, contributions)


class TaskReader(nn.Module):
    """Learnable queries of every task read one token stream by cross-attention.

    The tasks share keys and values and differ only in what they ask for.
    """

    def __init__(self, dim: int, tasks: int, queries: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.tasks = tasks
        self.heads = heads
        self.query = nn.Parameter(torch.randn(tasks * queries, dim) * 0.02)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.norm_out = nn.LayerNorm(dim)

    def forward(
        self, tokens: torch.Tensor, bias: torch.Tensor | None = None, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """tokens (B,N,D); bias (B,N) is added to the logits, -inf hides a token.

        Returns one vector per task (B,T,D) and, on request, attention maps (B,T,N).
        """
        b, _, d = tokens.shape
        q = self.to_q(self.query)[None].expand(b, -1, -1)
        q, k, v = (self._split(x) for x in (q, self.to_k(tokens), self.to_v(tokens)))
        mask = None if bias is None else bias[:, None, None, :].to(q.dtype)
        attention = None
        if return_attention:
            logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d // self.heads)
            if mask is not None:
                logits = logits + mask.float()
            attention = logits.softmax(-1)
            h = attention.to(v.dtype) @ v
            attention = attention.mean(1).unflatten(1, (self.tasks, -1)).mean(2)
        else:
            h = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
            )
        h = self.out(h.transpose(1, 2).reshape(b, -1, d))
        h = self.norm(h + self.query[None])
        h = self.norm_out(h + self.ffn(h))
        return h.unflatten(1, (self.tasks, -1)).mean(2), attention

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        return x.view(b, n, self.heads, d // self.heads).transpose(1, 2)


LOGIT_LIMIT = 10.0  # one head gives at most e^10 units of evidence to a class


def to_evidence(logits: torch.Tensor, activation: str) -> torch.Tensor:
    """Non-negative evidence per class.

    Where the evidence is low, the exponential function gives larger gradients than softplus
    (Pandey and Yu, ICML 2023). Softplus evidence also grows only linearly with the logit, so that
    a confident answer needs a large logit. In the 800 steps of the fusion stage it did not learn
    the five DR grades well.
    """
    if activation == "exp":
        return logits.float().clamp(max=LOGIT_LIMIT).exp()
    if activation == "softplus":
        return F.softplus(logits.float())
    raise ValueError(f"unknown model.evidence: {activation}")


def evidence_head(dim_in: int, num_classes: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim_in, dim_in // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_in // 2, num_classes)
    )


class TaskHeads(nn.Module):
    """Evidence heads and reliability of one task, combined by ``combine_evidence``."""

    def __init__(self, num_classes: int, dim: int, dropout: float, cfg: dict, decision: Partition | None = None) -> None:
        super().__init__()
        self.decision = decision
        self.activation = cfg["evidence"]
        self.private = nn.ModuleList(evidence_head(dim, num_classes, dropout) for _ in range(2))
        # One classifier serves the shared space of both modalities. Labels that exist only for
        # unpaired fundus images therefore also train the pathway used by OCT, and vice versa.
        self.shared = evidence_head(dim, num_classes, dropout) if cfg["split"] else None
        width = dim * (2 if cfg["split"] else 1)
        self.reliability = (
            nn.ModuleList(nn.Sequential(nn.Linear(width + 2, 64), nn.GELU(), nn.Linear(64, 1)) for _ in range(2))
            if cfg["reliability"] else None
        )
        self.interact = nn.ModuleList(nn.Linear(width, dim) for _ in range(2)) if cfg["synergy"] else None
        self.synergy = evidence_head(dim, num_classes, dropout) if cfg["synergy"] else None

    def forward(
        self, private: list[torch.Tensor], shared: list[torch.Tensor] | None, quality: torch.Tensor,
        available: torch.Tensor, joint_support: torch.Tensor | float = 1.0, rule: FusionRule = FusionRule(), discount: bool = True,
    ) -> FusedTask:
        """private and shared hold one (B, D) vector per modality. Without ``discount`` both are trusted fully."""
        unique = [to_evidence(head(h), self.activation) for head, h in zip(self.private, private)]
        if self.shared is None:
            # One stream per modality: the redundancy rule then applies to all of its evidence.
            common, unique, features = unique, [torch.zeros_like(e) for e in unique], private
        else:
            common = list(to_evidence(self.shared(torch.stack(shared, 1)), self.activation).unbind(1))
            features = [torch.cat(pair, -1) for pair in zip(private, shared)]

        trust = torch.ones_like(quality)
        if self.reliability is not None and discount:
            alone = [Opinion(1.0 + p + s) for p, s in zip(unique, common)]
            cues = [torch.stack([quality[:, m].float(), alone[m].uncertainty.detach()], -1) for m in range(2)]
            logits = [self.reliability[m](torch.cat([features[m].float(), cues[m]], -1)) for m in range(2)]
            trust = torch.sigmoid(torch.cat(logits, -1).float())
        if self.synergy is not None:
            mixed = torch.tanh(self.interact[0](features[0])) * torch.tanh(self.interact[1](features[1]))
            joint = joint_support * to_evidence(self.synergy(mixed), self.activation)
        else:
            joint = torch.zeros_like(unique[0])

        return combine_evidence(*unique, *common, joint, trust, available, rule, self.decision)


class EvidenceFusion(nn.Module):
    """Task queries read both modalities; the evidence is combined separately for every task."""

    def __init__(self, names: tuple[str, ...], dim: int, cfg: dict) -> None:
        super().__init__()
        self.rule = FusionRule(cfg["redundancy"], cfg["conflict"])
        self.discount = True  # switched off until the evidence has been learned, see training/engine.py
        queries, heads, dropout = cfg["queries"], cfg["heads"], cfg["dropout"]
        self.read_private = nn.ModuleList(TaskReader(dim, len(names), queries, heads, dropout) for _ in range(2))
        self.read_shared = TaskReader(dim, len(names), queries, heads, dropout) if cfg["split"] else None
        self.tasks = nn.ModuleDict({t: TaskHeads(SPACES[t].num_classes, dim, dropout, cfg, SPACES[t].decision) for t in names})

    def reliability_heads(self) -> nn.ModuleList:
        return nn.ModuleList(heads.reliability for heads in self.tasks.values())

    def forward(
        self,
        private: tuple[torch.Tensor, torch.Tensor],
        shared: tuple[torch.Tensor, torch.Tensor] | None,
        oct_bias: torch.Tensor,
        quality: torch.Tensor,
        available: torch.Tensor,
        support,
        return_attention: bool = False,
    ) -> tuple[dict[str, FusedTask], dict[str, torch.Tensor]]:
        bias = (None, oct_bias)
        read = {"private": [self.read_private[m](private[m], bias[m], return_attention) for m in range(2)]}
        if shared is not None:
            read["shared"] = [self.read_shared(shared[m], bias[m], return_attention) for m in range(2)]
        out, attention = {}, {}
        for t, (name, heads) in enumerate(self.tasks.items()):
            features = {stream: [vectors[:, t] for vectors, _ in pair] for stream, pair in read.items()}
            out[name] = heads(
                features["private"], features.get("shared"), quality, support(name, available), support.joint(name), self.rule, self.discount
            )
            if return_attention:
                attention |= {
                    f"{name}_{modality}_{stream}": pair[m][1][:, t]
                    for stream, pair in read.items() for m, modality in enumerate(("fundus", "oct"))
                }
        return out, attention