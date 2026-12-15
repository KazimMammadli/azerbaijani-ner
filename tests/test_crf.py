import itertools

import pytest
import torch

from src.config import LABELS
from src.crf import (
    LinearChainCRF,
    build_iob2_constraints,
    pack_word_tensors,
    viterbi_iob2_constrained,
)


def _is_valid_iob2(seq: list[int], labels: list[str] = LABELS) -> bool:
    prev_type: str | None = None
    for idx in seq:
        lab = labels[idx]
        if lab == "O":
            prev_type = None
        elif lab.startswith("B-"):
            prev_type = lab[2:]
        elif lab.startswith("I-"):
            if prev_type != lab[2:]:
                return False
        else:
            return False
    return True


def test_build_iob2_constraints():
    allowed_start, allowed_trans = build_iob2_constraints(LABELS)
    assert allowed_start.shape == (len(LABELS),)
    assert allowed_trans.shape == (len(LABELS), len(LABELS))
    assert allowed_start.dtype == torch.bool
    assert allowed_trans.dtype == torch.bool

    for j, lj in enumerate(LABELS):
        assert bool(allowed_start[j]) is (lj == "O" or lj.startswith("B-"))

    for i, li in enumerate(LABELS):
        for j, lj in enumerate(LABELS):
            if lj == "O" or lj.startswith("B-"):
                expected = True
            else:
                expected = li in (f"B-{lj[2:]}", f"I-{lj[2:]}")
            assert bool(allowed_trans[i, j]) is expected


def test_crf_exact_partition_sum_and_invalid_prob():
    torch.manual_seed(42)
    crf = LinearChainCRF(LABELS)
    with torch.no_grad():
        crf.start_transitions.normal_(0.0, 0.5)
        crf.end_transitions.normal_(0.0, 0.5)
        crf.transitions.normal_(0.0, 0.5)

    emissions = torch.randn(1, 3, len(LABELS))
    mask = torch.ones(1, 3, dtype=torch.bool)

    valid_prob_sum = 0.0
    max_invalid_prob = 0.0
    for seq in itertools.product(range(len(LABELS)), repeat=3):
        tags = torch.tensor([list(seq)], dtype=torch.long)
        with torch.no_grad():
            nll = crf(emissions, tags, mask)
            prob = float(torch.exp(-nll).item())
        if _is_valid_iob2(list(seq)):
            valid_prob_sum += prob
        else:
            max_invalid_prob = max(max_invalid_prob, prob)

    assert valid_prob_sum == pytest.approx(1.0, abs=1e-4)
    assert max_invalid_prob < 1e-6


def test_adversarial_viterbi_constraints():
    idx = {l: i for i, l in enumerate(LABELS)}
    # Row 0: orphan I-ORG at 0, B-PER at 1, invalid I-LOC at 2, invalid I-ORG at 3
    # Row 1: O at 0, invalid I-ORG at 1, B-LOC at 2, valid I-LOC at 3
    logits = torch.zeros(2, 4, len(LABELS))
    logits[0, 0, idx["I-ORG"]] = 100.0
    logits[0, 1, idx["B-PER"]] = 100.0
    logits[0, 2, idx["I-LOC"]] = 100.0
    logits[0, 3, idx["I-ORG"]] = 100.0

    logits[1, 0, idx["O"]] = 100.0
    logits[1, 1, idx["I-ORG"]] = 100.0
    logits[1, 2, idx["B-LOC"]] = 100.0
    logits[1, 3, idx["I-LOC"]] = 100.0

    mask = torch.ones(2, 4, dtype=torch.bool)
    crf = LinearChainCRF(LABELS)

    for decoded in (crf.decode(logits, mask), viterbi_iob2_constrained(logits, mask)):
        assert len(decoded) == 2
        assert all(len(seq) == 4 for seq in decoded)
        assert _is_valid_iob2(decoded[0])
        assert _is_valid_iob2(decoded[1])
        assert decoded[0][1] == idx["B-PER"]
        assert decoded[1][0] == idx["O"]
        assert decoded[1][2] == idx["B-LOC"]
        assert decoded[1][3] == idx["I-LOC"]


def test_crf_gradient_convergence():
    torch.manual_seed(0)
    idx = {l: i for i, l in enumerate(LABELS)}
    crf = LinearChainCRF(LABELS)
    feats = torch.randn(4, 5, 16)
    proj = torch.nn.Linear(16, len(LABELS))
    tags = torch.tensor(
        [
            [idx["B-PER"], idx["I-PER"], idx["O"], idx["B-LOC"], idx["O"]],
            [idx["O"], idx["B-ORG"], idx["I-ORG"], idx["I-ORG"], idx["O"]],
            [idx["B-LOC"], idx["O"], idx["B-PER"], idx["O"], idx["O"]],
            [idx["O"], idx["O"], idx["O"], idx["B-ORG"], idx["O"]],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, True, False],
            [True, True, True, False, False],
            [True, True, True, True, True],
        ]
    )

    opt = torch.optim.Adam(list(proj.parameters()) + list(crf.parameters()), lr=0.1)
    init_loss = float(crf(proj(feats), tags, mask).item())
    for _ in range(100):
        opt.zero_grad()
        loss = crf(proj(feats), tags, mask)
        loss.backward()
        opt.step()

    final_loss = float(loss.item())
    assert final_loss < init_loss * 0.2
    for p in crf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    preds = crf.decode(proj(feats), mask)
    for b in range(4):
        seq_len = int(mask[b].sum().item())
        assert preds[b] == tags[b, :seq_len].tolist()


def test_crf_fp16_stability():
    torch.manual_seed(7)
    crf = LinearChainCRF(LABELS)
    emissions = (torch.randn(3, 6, len(LABELS)) * 10.0).half().requires_grad_(True)
    tags = torch.zeros(3, 6, dtype=torch.long)
    mask = torch.ones(3, 6, dtype=torch.bool)

    loss = crf(emissions, tags, mask)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert emissions.grad is not None and torch.isfinite(emissions.grad).all()

    decoded = crf.decode(emissions.detach(), mask)
    assert all(len(s) == 6 and _is_valid_iob2(s) for s in decoded)


def test_crf_empty_single_word_and_masked_tags():
    crf = LinearChainCRF(LABELS)

    # W == 0
    em0 = torch.randn(2, 0, len(LABELS), requires_grad=True)
    tags0 = torch.zeros(2, 0, dtype=torch.long)
    mask0 = torch.zeros(2, 0, dtype=torch.bool)
    loss0 = crf(em0, tags0, mask0)
    assert float(loss0.item()) == 0.0
    loss0.backward()
    assert crf.decode(em0, mask0) == [[], []]

    # All-False mask with W > 0
    em_all_false = torch.randn(2, 3, len(LABELS), requires_grad=True)
    tags_all_false = torch.full((2, 3), -100, dtype=torch.long)
    mask_all_false = torch.zeros(2, 3, dtype=torch.bool)
    loss_af = crf(em_all_false, tags_all_false, mask_all_false)
    assert float(loss_af.item()) == 0.0
    assert crf.decode(em_all_false, mask_all_false) == [[], []]

    # Mixed batch: len 3, len 0, len 1 with -100 at masked tag positions
    em_mix = torch.randn(3, 3, len(LABELS))
    tags_mix = torch.tensor(
        [
            [1, 2, 0],
            [-100, -100, -100],
            [3, -100, -100],
        ],
        dtype=torch.long,
    )
    mask_mix = torch.tensor(
        [
            [True, True, True],
            [False, False, False],
            [True, False, False],
        ]
    )
    loss_mix = crf(em_mix, tags_mix, mask_mix)
    assert torch.isfinite(loss_mix)
    decoded_mix = crf.decode(em_mix, mask_mix)
    assert [len(s) for s in decoded_mix] == [3, 0, 1]
    assert _is_valid_iob2(decoded_mix[0])
    assert _is_valid_iob2(decoded_mix[2])


def test_pack_word_tensors():
    logits = torch.randn(2, 6, len(LABELS), requires_grad=True)
    labels = torch.tensor(
        [
            [-100, 1, 2, -100, 0, -100],
            [-100, 3, -100, 4, -100, -100],
        ],
        dtype=torch.long,
    )
    valid_mask = labels != -100

    word_em, word_mask, word_tags = pack_word_tensors(logits, valid_mask, labels)
    assert word_em.shape == (2, 3, len(LABELS))
    assert word_mask.shape == (2, 3) and word_mask.dtype == torch.bool
    assert word_tags is not None and word_tags.shape == (2, 3) and word_tags.dtype == torch.long

    assert torch.allclose(word_em[0, :3], logits[0, [1, 2, 4]])
    assert torch.allclose(word_em[1, :2], logits[1, [1, 3]])
    assert word_mask[0].tolist() == [True, True, True]
    assert word_mask[1].tolist() == [True, True, False]
    assert word_tags[0].tolist() == [1, 2, 0]
    assert word_tags[1, :2].tolist() == [3, 4]

    # Gradient check: only valid positions receive gradient
    (word_em * word_mask.unsqueeze(-1).float()).sum().backward()
    assert logits.grad is not None
    assert (logits.grad[~valid_mask] == 0).all()
    assert (logits.grad[valid_mask] == 1).all()

    # Without labels
    word_em_nolab, word_mask_nolab, word_tags_nolab = pack_word_tensors(logits.detach(), valid_mask)
    assert word_tags_nolab is None
    assert torch.allclose(word_em_nolab, word_em.detach())
    assert torch.equal(word_mask_nolab, word_mask)

    # Empty valid_mask
    empty_em, empty_mask, empty_tags = pack_word_tensors(
        logits.detach(), torch.zeros_like(valid_mask), labels
    )
    assert empty_em.shape == (2, 0, len(LABELS))
    assert empty_mask.shape == (2, 0)
    assert empty_tags is not None and empty_tags.shape == (2, 0)
