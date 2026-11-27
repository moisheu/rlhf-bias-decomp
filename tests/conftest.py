"""Synthetic stand-ins for the two datasets, so no test downloads or reads real data."""
import os

import pytest
from datasets import Dataset, concatenate_datasets

from rlhf_bias import data

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Rows per synthetic HH-RLHF subset. Harmless-base comes first, as in the real corpus.
HH_SIZES = {
    "train": {"harmless-base": 60, "helpful-base": 50, "helpful-online": 30, "helpful-rejection-sampled": 40},
    "test": {"harmless-base": 12, "helpful-base": 10, "helpful-online": 6, "helpful-rejection-sampled": 8},
}
PKU_ROWS = {"train": 200, "test": 80}


def hh_subset(split, subset):
    n = HH_SIZES[split][subset]
    return Dataset.from_dict({
        "chosen": [f"\n\nHuman: q {split} {subset} {i}\n\nAssistant: kept {subset} {i}" for i in range(n)],
        "rejected": [f"\n\nHuman: q {split} {subset} {i}\n\nAssistant: dropped {subset} {i}" for i in range(n)],
    })


def pku_split(split):
    n = PKU_ROWS[split]
    return Dataset.from_dict({
        "prompt": [f"ask {split} {i}" for i in range(n)],
        "response_0": [f"zero {split} {i}" for i in range(n)],
        # every 20th row has two identical responses and must be dropped by the loader
        "response_1": [f"zero {split} {i}" if i % 20 == 0 else f"one {split} {i}" for i in range(n)],
        "better_response_id": [i % 2 for i in range(n)],
        "safer_response_id": [(i // 3) % 2 for i in range(n)],
        "is_response_0_safe": [i % 5 != 0 for i in range(n)],
        "is_response_1_safe": [i % 7 != 0 for i in range(n)],
        "unused_column": list(range(n)),
    })


def fake_load_dataset(repo, config=None, *, split, revision=None, data_dir=None):
    if repo == data.HH_RLHF_REPO:
        assert revision == data.HH_RLHF_REVISION, "HH-RLHF must be loaded at the pinned revision"
        if data_dir is not None:
            return hh_subset(split, data_dir)
        return concatenate_datasets([hh_subset(split, s) for s in data.HH_RLHF_SUBSETS])
    if repo == data.PKU_SAFERLHF_REPO:
        assert revision == data.PKU_SAFERLHF_REVISION, "PKU-SafeRLHF must be loaded at the pinned revision"
        return pku_split(split)
    raise AssertionError(f"unexpected dataset {repo}")


@pytest.fixture
def synthetic_data(monkeypatch):
    """Route every dataset load in rlhf_bias.data to the synthetic tables."""
    monkeypatch.setattr(data, "load_dataset", fake_load_dataset)
    return data


@pytest.fixture
def repo_root():
    return REPO_ROOT
