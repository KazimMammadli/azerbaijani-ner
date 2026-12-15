import torch
from torch import nn

from src.config import LABELS

_FORBIDDEN_SCORE = -1e4


def build_iob2_constraints(labels: list[str] = LABELS) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (allowed_start[K], allowed_trans[K, K]) boolean IOB2 constraint masks."""
    k = len(labels)
    allowed_start = torch.tensor(
        [lab == "O" or lab.startswith("B-") for lab in labels],
        dtype=torch.bool,
    )
    allowed_trans = torch.zeros((k, k), dtype=torch.bool)
    for j, lj in enumerate(labels):
        if lj == "O" or lj.startswith("B-"):
            allowed_trans[:, j] = True
        elif lj.startswith("I-"):
            typ = lj[2:]
            for i, li in enumerate(labels):
                if li in (f"B-{typ}", f"I-{typ}"):
                    allowed_trans[i, j] = True
    return allowed_start, allowed_trans


def _viterbi_decode(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    trans: torch.Tensor,
) -> list[list[int]]:
    """Decode highest-scoring valid tag paths via batched float32 Viterbi."""
    em = emissions.float()
    m = mask.bool()
    bsz, w_max, _ = em.shape
    if w_max == 0:
        return [[] for _ in range(bsz)]

    viterbi = start.unsqueeze(0) + em[:, 0]
    backpointers: list[torch.Tensor] = []
    for t in range(1, w_max):
        scores_t = viterbi.unsqueeze(2) + trans.unsqueeze(0)
        best_prev_score, best_prev_tag = scores_t.max(dim=1)
        next_viterbi = best_prev_score + em[:, t]
        viterbi = torch.where(m[:, t].unsqueeze(1), next_viterbi, viterbi)
        backpointers.append(best_prev_tag)

    viterbi = viterbi + end.unsqueeze(0)
    best_last_tags = viterbi.argmax(dim=1).tolist()
    lengths = m.sum(dim=1).tolist()

    paths: list[list[int]] = []
    for b, length in enumerate(lengths):
        if length == 0:
            paths.append([])
            continue
        tag = int(best_last_tags[b])
        path = [tag]
        for t in range(length - 2, -1, -1):
            tag = int(backpointers[t][b, tag].item())
            path.append(tag)
        path.reverse()
        paths.append(path)
    return paths


class LinearChainCRF(nn.Module):
    """Word-level linear-chain CRF with hard structural IOB2 transition masks."""

    def __init__(self, labels: list[str] = LABELS) -> None:
        super().__init__()
        self.labels = list(labels)
        k = len(self.labels)
        g = torch.Generator().manual_seed(42)
        self.start_transitions = nn.Parameter(torch.empty(k).uniform_(-0.05, 0.05, generator=g))
        self.end_transitions = nn.Parameter(torch.empty(k).uniform_(-0.05, 0.05, generator=g))
        self.transitions = nn.Parameter(torch.empty(k, k).uniform_(-0.05, 0.05, generator=g))

        allowed_start, allowed_trans = build_iob2_constraints(self.labels)
        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer("allowed_trans", allowed_trans)

    def _constrained_scores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = self.start_transitions.float().masked_fill(~self.allowed_start, _FORBIDDEN_SCORE)
        end = self.end_transitions.float()
        trans = self.transitions.float().masked_fill(~self.allowed_trans, _FORBIDDEN_SCORE)
        return start, end, trans

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean negative log-likelihood over non-empty sequences in the batch."""
        em = emissions.float()
        m = mask.bool()
        if em.shape[1] == 0 or not m.any():
            return em.sum() * 0.0

        valid_rows = m.sum(dim=1) > 0
        em = em[valid_rows]
        m = m[valid_rows]
        safe_tags = tags[valid_rows].long().masked_fill(~m, 0)

        start, end, trans = self._constrained_scores()
        w_max = em.shape[1]

        t0_tags = safe_tags[:, 0]
        score = start[t0_tags] + em[:, 0].gather(1, t0_tags.unsqueeze(1)).squeeze(1)
        alpha = start.unsqueeze(0) + em[:, 0]

        for t in range(1, w_max):
            mt = m[:, t]
            prev_tags = safe_tags[:, t - 1]
            curr_tags = safe_tags[:, t]
            emit_t = em[:, t].gather(1, curr_tags.unsqueeze(1)).squeeze(1)
            trans_t = trans[prev_tags, curr_tags]
            score = score + (emit_t + trans_t) * mt.float()

            next_alpha = torch.logsumexp(
                alpha.unsqueeze(2) + trans.unsqueeze(0) + em[:, t].unsqueeze(1),
                dim=1,
            )
            alpha = torch.where(mt.unsqueeze(1), next_alpha, alpha)

        last_idx = m.sum(dim=1) - 1
        last_tags = safe_tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        score = score + end[last_tags]

        log_z = torch.logsumexp(alpha + end.unsqueeze(0), dim=1)
        return (log_z - score).mean()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """Return Viterbi-decoded IOB2 tag index lists for each sequence."""
        start, end, trans = self._constrained_scores()
        return _viterbi_decode(emissions, mask, start, end, trans)


def viterbi_iob2_constrained(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    labels: list[str] = LABELS,
) -> list[list[int]]:
    """Zero-parameter Viterbi decoding enforcing hard IOB2 transition constraints."""
    allowed_start, allowed_trans = build_iob2_constraints(labels)
    device = emissions.device
    allowed_start = allowed_start.to(device)
    allowed_trans = allowed_trans.to(device)
    start = torch.where(allowed_start, 0.0, _FORBIDDEN_SCORE)
    end = torch.zeros(len(labels), device=device, dtype=torch.float32)
    trans = torch.where(allowed_trans, 0.0, _FORBIDDEN_SCORE)
    return _viterbi_decode(emissions, mask, start, end, trans)


def pack_word_tensors(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pack valid subword positions into contiguous word-level (emissions, mask, tags)."""
    bsz, _, num_labels = logits.shape
    mask = valid_mask.bool()
    counts = mask.sum(dim=1).tolist()
    w_max = max(counts, default=0)

    word_emissions = logits.new_zeros((bsz, w_max, num_labels))
    word_mask = torch.zeros((bsz, w_max), dtype=torch.bool, device=logits.device)
    word_tags = (
        torch.zeros((bsz, w_max), dtype=torch.long, device=labels.device)
        if labels is not None
        else None
    )

    if w_max == 0:
        return word_emissions, word_mask, word_tags

    for b, n in enumerate(counts):
        if n == 0:
            continue
        idx = mask[b]
        word_emissions[b, :n] = logits[b, idx]
        word_mask[b, :n] = True
        if word_tags is not None and labels is not None:
            word_tags[b, :n] = labels[b, idx]

    return word_emissions, word_mask, word_tags
