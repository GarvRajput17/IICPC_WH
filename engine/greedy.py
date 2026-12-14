from __future__ import annotations

import torch


def greedy_lowest_token(logits_row: torch.Tensor) -> int:
    """Return the greedy token, breaking argmax ties by the lowest token ID.

    ``torch.argmax`` does not promise a tie order on every device.  The scoring
    contract explicitly requires the lowest ID to win an exact tie, so we find
    the maximum value and then take the first index equal to it.
    """

    if logits_row.ndim != 1:
        raise ValueError(f"expected a 1-D logits row, got shape {tuple(logits_row.shape)}")

    max_value = torch.max(logits_row)
    candidates = torch.nonzero(logits_row == max_value, as_tuple=False)
    if candidates.numel() == 0:
        raise RuntimeError("logits row has no value equal to its maximum (NaN logits?)")
    return int(candidates[0, 0].item())


def greedy_lowest_token_batch(logits_2d: torch.Tensor) -> list[int]:
    """Batched greedy argmax preserving exact lowest-ID tie breaking in one D2H sync."""

    if logits_2d.ndim != 2:
        raise ValueError(f"expected a 2-D logits batch, got shape {tuple(logits_2d.shape)}")
    if logits_2d.shape[0] == 0:
        return []

    max_values = logits_2d.max(dim=-1, keepdim=True).values
    ties = logits_2d == max_values
    tie_counts = ties.sum(dim=-1)
    cand_ids = logits_2d.argmax(dim=-1)
    counts_cpu, ids_cpu = torch.stack((tie_counts, cand_ids), dim=0).tolist()

    tokens: list[int] = []
    for row_idx, count in enumerate(counts_cpu):
        if count == 0:
            raise RuntimeError("logits row has no value equal to its maximum (NaN logits?)")
        if count == 1:
            tokens.append(int(ids_cpu[row_idx]))
        else:
            candidates = torch.nonzero(ties[row_idx], as_tuple=False)
            tokens.append(int(candidates[0, 0].item()))
    return tokens
