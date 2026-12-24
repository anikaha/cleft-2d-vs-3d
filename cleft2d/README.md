# 2D U-Net for alveolar cleft segmentation on CT/CBCT

Code for the 2D approach of *Deep Learning Segmentation and Volume Estimation of Alveolar Clefts on CT/CBCT: A Comparison of 2D and 3D Approaches*. 

## Files

| File | Content |
|---|---|
| `config.py` | Datasets 1–5, test cases, planes and the training settings |
| `model.py` | 2D U-Net |
| `augmentation.py` | Slice-wise data augmentation |
| `data.py` | Loading, intensity normalization, patient-level folds, seeding |
| `losses.py` | Dice + BCE loss, 3D Dice |
| `train.py` | Patient-level 5-fold cross-validation training |
| `predict.py` | Test-set ensemble, out-of-fold prediction, plane combination |
| `run_all.sh` | Every training and prediction run of the study |

## Input data

Preprocessed volumes (resampled to 0.25 mm isotropic voxels, cropped or padded to
288 × 256 × 192, reoriented so that axes 0/1/2 correspond to the sagittal/coronal/axial
planes) named `case<N>.nii.gz`, one folder for images and one for masks
(cleft = any label > 0).

## Usage

pip install -r requirements.txt

# train one dataset (all planes, all folds)
python train.py --dataset dataset5 --images data/images --masks data/masks --out runs

# a single plane or fold, e.g. to split work over several GPUs
python train.py --dataset dataset5 --plane axial --folds 0 1 --images data/images --masks data/masks --out runs

# test-set prediction (5-fold ensemble) and out-of-fold prediction
python predict.py --mode test --dataset dataset5 --images data/images --runs runs --out preds
python predict.py --mode oof  --dataset dataset5 --images data/images --runs runs --out preds

An interrupted fold resumes from its last checkpoint (saved every 5 epochs) when the
same command is run again; finished folds are skipped.

## Evaluation

Put every model's predictions in `<root>/<dataset>/<approach>/` (file names ending in the
case number; nnU-Net outputs can be copied in as they are, e.g. as `preds/test/dataset5/nnUNet/`), then:

python ../evaluation/evaluate.py --gt gt_folder --pred-root preds/test --meta metadata.csv --out results/test
python ../evaluation/evaluate.py --gt gt_folder --pred-root preds/oof  --meta metadata.csv --out results/oof

Outputs: `per_case.csv` (DSC, volumes, differences, HD95, ASSD), `per_cleft.csv` (each cleft of
bilateral cases separately), `summary.csv` and `summary_by_cleft_type.csv` (means with bootstrap
95% CIs, Bland–Altman bias and limits of agreement, ICC(2,1) with 95% CI),
`comparisons.csv` (paired Wilcoxon signed-rank tests, Holm-adjusted), and Bland–Altman plots.
