import os
import glob
import random
from dataclasses import dataclass

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from textgrid import TextGrid


import math
import re

def remove_consecutive_duplicates_re(text):
    pattern = r'(\b\w+\b)(?:\s+\1)+'
    return re.sub(pattern, r'\1', text)

def textgrid_to_tr_text(
    textgrid_path,
    n_trs,
    tr=2.0,
    tier_name="word",
    silence_tokens=("sp", ""),
    time_offset=0.0,
):
    tg = TextGrid.fromFile(textgrid_path)

    tier = None
    for t in tg.tiers:
        if t.name.lower() == tier_name.lower():
            tier = t
            break
    if tier is None:
        raise ValueError(f"Tier '{tier_name}' not found in {textgrid_path}")

    tr_words = [[] for _ in range(n_trs)]

    for iv in tier.intervals:
        w = iv.mark.strip()
        if not w or w.lower() in silence_tokens:
            continue

        start_time = iv.minTime - time_offset
        end_time = iv.maxTime - time_offset

        if end_time <= 0:
            continue
        if start_time >= n_trs * tr:
            continue

        start_time = max(start_time, 0.0)
        end_time = min(end_time, n_trs * tr)

        start_tr = int(np.floor(start_time / tr))
        end_tr = int(np.floor((end_time - 1e-6) / tr))

        for t_idx in range(start_tr, min(end_tr + 1, n_trs)):
            tr_words[t_idx].append(w)

    tr_text = [" ".join(ws).strip() if ws else "" for ws in tr_words]
    tr_text = [remove_consecutive_duplicates_re(t) for t in tr_text]
    return tr_text



@dataclass
class StoryInfo:
    bold_path: str
    n_trs: int
    story_id: str
    tr_text: list  # len = n_trs


class BoldTextRandomSegmentDataset(Dataset):
    """
    Returns random segment-level PCA BOLD and per-TR text.

    Each __getitem__ randomly picks a story and a start TR, and returns:
        {
            "bold":   FloatTensor (segment_len_tr, K),
            "tr_text": list[str] length segment_len_tr,
        }
    """

    def __init__(
        self,
        bold_pca_dir,
        textgrid_dir,
        segment_len_tr,
        samples_per_epoch,
        tr=2.0,
        bold_key="data_pca",
        bold_pattern="*_pca.h5",
        textgrid_ext=".TextGrid",
        tier_name="word",
        silence_tokens=("sp", ""),
        dtype="float32",
        time_offset=0.0,
    ):
        super().__init__()

        self.segment_len_tr = segment_len_tr  # this is L_max
        self.samples_per_epoch = samples_per_epoch
        self.tr = tr
        self.bold_key = bold_key
        self.dtype = dtype

        bold_paths = sorted(glob.glob(os.path.join(bold_pca_dir, bold_pattern)))
        if not bold_paths:
            raise RuntimeError(f"No files matching {bold_pattern} in {bold_pca_dir}")

        self.stories = []
        for bold_path in bold_paths:
            with h5py.File(bold_path, "r") as f:
                if bold_key not in f:
                    raise KeyError(f"Dataset '{bold_key}' not found in {bold_path}")
                n_trs = f[bold_key].shape[0]

            if n_trs < segment_len_tr:
                # story too short for our max window length
                print(f"Skipping {bold_path}: only {n_trs} TRs (< {segment_len_tr})")
                continue

            base = os.path.basename(bold_path)
            stem = os.path.splitext(base)[0]
            story_id = stem.replace("_pca", "")

            tg_path = os.path.join(textgrid_dir, story_id + textgrid_ext)
            if not os.path.exists(tg_path):
                raise FileNotFoundError(f"TextGrid not found for {story_id}: {tg_path}")

            tr_text = textgrid_to_tr_text(
                tg_path,
                n_trs=n_trs,
                tr=tr,
                tier_name=tier_name,
                silence_tokens=silence_tokens,
                time_offset=time_offset,
            )

            self.stories.append(
                StoryInfo(
                    bold_path=bold_path,
                    n_trs=n_trs,
                    story_id=story_id,
                    tr_text=tr_text,
                )
            )

        if not self.stories:
            raise RuntimeError("No stories with enough TRs for the chosen segment_len_tr.")

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        # Random story
        story = random.choice(self.stories)
        max_start = story.n_trs - self.segment_len_tr
        start_tr = random.randint(0, max_start)
        end_tr = start_tr + self.segment_len_tr

        # BOLD window of length L_max
        with h5py.File(story.bold_path, "r") as f:
            dset = f[self.bold_key]
            bold_np = dset[start_tr:end_tr, :].astype(self.dtype, copy=False)
            bold_np = np.nan_to_num(bold_np, nan=0.0, posinf=0.0, neginf=0.0)
        bold = torch.from_numpy(bold_np)  # (L_max, K)

        # per-TR text for this window
        tr_text_segment = story.tr_text[start_tr:end_tr]  # list[str], len = L_max

        return {"bold": bold, "tr_text": tr_text_segment}
