import random
import torch


def make_random_length_collate(L_min, L_max):
    assert L_min > 0 and L_min <= L_max, "Require 0 < L_min <= L_max"

    def collate(batch):
        # batch is a list of dicts: {"bold": (L_max, K), "tr_text": [str]*L_max}
        batch_size = len(batch)
        if batch_size == 0:
            return {"bold": torch.empty(0), "text": []}

        max_len_available = min(item["bold"].shape[0] for item in batch)
        L_hi = min(L_max, max_len_available)
        if L_hi < L_min:
            raise ValueError(
                f"Not enough timepoints in batch to support L_min={L_min}. "
                f"Got max_len_available={max_len_available}"
            )

        # Sample L for this batch
        L = random.randint(L_min, L_hi)

        bold_batch = []
        text_batch = []

        for item in batch:
            bold = item["bold"]          # (L_max_i, K)
            tr_text = item["tr_text"]    # list[str] length L_max_i
            T = bold.shape[0]

            if T < L:
                raise ValueError(f"Sample with T={T} < L={L}")

            # random crop inside this sample's window
            max_start = T - L
            start = random.randint(0, max_start)
            end = start + L

            seg_bold = bold[start:end]           # (L, K)
            seg_tr_text = tr_text[start:end]     # list[str] length L

            # aggregate text over this sub-window
            tokens = [t for t in seg_tr_text if t]
            text = " ".join(tokens).strip() or "."

            bold_batch.append(seg_bold)
            text_batch.append(text)

        bold_batch = torch.stack(bold_batch, dim=0)  # (B, L, K)
        return {"bold": bold_batch, "text": text_batch}

    return collate
