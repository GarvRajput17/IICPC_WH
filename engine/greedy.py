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
