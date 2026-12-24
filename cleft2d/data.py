"""Volume loading, slice dataset, seeding and fold assignment."""
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, Sampler

from augmentation import augment


def case_file(folder, case):
    return Path(folder) / f"case{case}.nii.gz"   # Change to your data setting


def load_image(path):
    """Load a preprocessed volume and min-max normalize it to [0, 1] per volume."""
    img = nib.load(str(path))
    x = np.asanyarray(img.dataobj).astype(np.float32)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x, img


def load_mask(path):
    return (np.asanyarray(nib.load(str(path)).dataobj) > 0).astype(np.uint8)


def fold_assignment(cases, n_folds, seed):
    """Patient-level k-fold split. Returns [(train_cases, val_cases), ...].
    Uses the order of `cases` as given in config.DATASETS."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [([cases[i] for i in tr], [cases[i] for i in va]) for tr, va in kf.split(cases)]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EpochSampler(Sampler):
    """Shuffles the slices with a generator seeded by (seed, epoch) and yields
    (epoch, index) pairs, so every slice's augmentation is fixed by
    (seed, epoch, index): results do not depend on the number of workers, the
    operating system or interruptions."""

    def __init__(self, n, seed):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n

    def __iter__(self):
        order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n)
        return iter([(self.epoch, int(i)) for i in order])


class SliceDataset(Dataset):
    """All 2D slices along `axis` of the given cases.

    images/masks: dict case -> 3D array (already loaded and normalized). Each
    volume is stored once, in shared memory, with the slicing axis first, so a
    slice is one contiguous block and worker processes read it without copying."""

    def __init__(self, cases, images, masks, axis, augment_prob=0.0, seed=0):
        first = lambda v: torch.from_numpy(np.ascontiguousarray(np.moveaxis(v, axis, 0))).share_memory_()
        self.images = {c: first(images[c]) for c in cases}
        self.masks = {c: first(masks[c].astype(np.uint8)) for c in cases}
        self.augment_prob, self.seed = augment_prob, seed
        self.index = [(c, k) for c in cases for k in range(self.images[c].shape[0])]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        epoch, i = key
        case, k = self.index[i]
        img = self.images[case][k].numpy()
        msk = self.masks[case][k].numpy().astype(np.float32)
        if self.augment_prob > 0:
            rng = np.random.default_rng([self.seed, epoch, i])
            img, msk = augment(img, msk, rng, self.augment_prob)
        return (torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(msk, dtype=np.float32))[None],
                case, k)
