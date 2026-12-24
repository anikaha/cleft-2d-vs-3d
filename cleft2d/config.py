"""Experiment configuration.
"""

# Training cases of each experimental dataset. Datasets 3 and 4 are disjoint; Dataset 5 = 3 + 4.
DATASETS = {
    "dataset1": [2, 9, 10, 11, 15, 21, 22, 27, 29, 45, 47, 52, 53, 57, 63, 64],        # bilateral only
    "dataset2": [3, 5, 6, 12, 13, 14, 17, 20, 36, 39, 43, 46, 49, 50, 51, 61],          # unilateral only
    "dataset3": [2, 3, 5, 6, 9, 10, 11, 12, 13, 14, 17, 21, 22, 27, 29, 36],            # mixed subset 1
    "dataset4": [15, 20, 39, 43, 45, 46, 47, 49, 50, 51, 52, 53, 57, 61, 63, 64],       # mixed subset 2
    "dataset5": [2, 3, 5, 6, 9, 10, 11, 12, 13, 14, 15, 17, 20, 21, 22, 27, 29, 36,
                 39, 43, 45, 46, 47, 49, 50, 51, 52, 53, 57, 61, 63, 64],               # all training data
}

# Held-out test cases, identical for all datasets; never used for training,
# Main test set: 4 bilateral (7, 8, 37, 73) and 4 unilateral (1, 48, 55, 58).
TEST_CASES = [7, 8, 37, 73, 1, 48, 55, 58]

# Additional test set: 22 unilateral cases, segmented with the same protocol.
ADDITIONAL_CASES = [4, 16, 18, 19, 23, 25, 26, 28, 30, 31, 38, 44, 54, 56,
                    59, 60, 62, 65, 66, 70, 71, 72]

# Slicing axis of the preprocessed (reoriented) volumes for each plane.
PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}

TRAIN = dict(
    n_folds=5,              # patient-level k-fold cross-validation
    fold_seed=42,           # seed of the fold assignment (same as the original runs)
    seed=42,                # global seed: weights, augmentation, data order
    epochs=100,             # fixed number of epochs, no early stopping
    batch_size=8,
    optimizer="adam",
    lr=1e-4,                # constant learning rate
    weight_decay=0.0,
    loss_w_dice=0.7,        # loss = 0.7 * Dice + 0.3 * BCE
    loss_w_bce=0.3,
    bce_pos_weight=5.0,     # weight of the cleft (positive) class in BCE
    features=(64, 128, 256, 512),
    dropout=0.3,
    aug_prob=0.7,           # probability that a slice is augmented
    select="last",          # model used for inference: final epoch ("last") or best validation Dice ("best")
    threshold=0.5,          # on the averaged sigmoid probability
    amp=True,               # mixed precision (float16) on GPU
    val_every=5,            # validate every 5 epochs (and after the last one)
    ckpt_every=5,           # resume checkpoint every 5 epochs
    num_workers=4,          # data-loading processes per training
)
