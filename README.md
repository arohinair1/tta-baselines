# Sequential test-time adaptation for cardiac cine MRI

Code for the senior thesis *When does test-time adaptation help? Sequential energy and
pseudolabel adaptation for cardiac MRI segmentation* (Yale, CS/Economics, 2027).

The question: a UNet trained on ACDC is applied to M&Ms scans from scanners it has never
seen. Does adapting it frame by frame along the cine sequence, using an energy loss
(PTTEA), a motion-propagated pseudolabel loss, or both, beat adapting each image on its
own? And for which slices does adaptation help at all?

The pipeline walks each slice from end-diastole to end-systole and back, adapts only the
BatchNorm scale/shift parameters at each visited frame, and scores the end frame against
ground truth. Five arms are compared on every slice: no adaptation, BN statistics switch
only, energy loss, pseudolabel loss, and energy + pseudolabel. The per-sequence gains are
then analysed with patient-clustered regressions.

## Layout

```
tta-baselines/
├── external/                 unmodified upstream code, as git submodules
│   ├── pttea_seg/            PTTEA (Zhang et al., ICCV 2025): UNet + energy model + ACDC checkpoints
│   ├── pseudolabel/          pseudolabel TTA fork of pttea_seg (eval_tta.py, Demons/affine registration)
│   └── AdaCS/                AdaCS (Zhang et al., ECCV 2024): VoxelMorph-style motion model + training script
├── tta_wrapper/              thin wrapper around external/; nothing in external/ is edited
│   ├── _bootstrap.py         sys.path + Python 3.11 / torch 2.x compat patches
│   ├── losses.py             energy loss, pseudolabel CE / GCE, entropy, energy-model training loss
│   ├── adapt.py              TENT-style adaptation loop (adapt_slice), BN param-delta, energy cleanup
│   ├── flow.py               FlowRegistrar: AdaCS/VoxelMorph flow + warp, drop-in for Demons/affine
│   ├── models.py, data.py, metrics.py, interface.py
├── scripts/                  the pipeline, in the order the thesis uses it (see below)
├── bash/                     Slurm jobs for Bouchet (Yale HPC) that run the scripts
├── tests/                    wrapper == upstream code; flow/warp sanity checks
├── reference/                PTTEA Table 1 numbers for the reproduction check
├── scripts/legacy/, bash/legacy/   diagnosis-phase tools not used by the thesis pipeline
└── results/                  (gitignored) every run writes RESULTS.md / metrics.json / per_frame.csv here
```

## Setup

```bash
git clone --recurse-submodules <this repo>
cd tta-baselines
pip install -r requirements.txt
python -m pytest tests -q
```

On Bouchet: `module load PyTorch/2.9.1-foss-2024a-CUDA-12.8.0 torchvision/0.24.1-foss-2024a-CUDA-12.8.0`,
then `pip install --user SimpleITK monai h5py nibabel neurite pystrum scikit-image statsmodels`.
Every `bash/*.sh` is a Slurm job: `mkdir -p slurm_logs && sbatch bash/<job>.sh`.

Data (not in the repo): M&Ms (`OpenDataset/Testing/<patient>/<patient>_sa.nii.gz` + `_sa_gt`,
plus the metadata csv for vendor), MyoPS processed slices, and the ACDC example slices
bundled in `external/pttea_seg/example_data`.

## Pipeline

Each step names the thesis section it produces.

**1. Baseline reproduction (§5.1).** PTTEA's Table 1 with the released checkpoints,
per slice and per volume, under the paper's settings and the per-slice settings used
in the thesis.

```bash
sbatch bash/reproduce_gpu.sh --dataset mnm   --data ~/Dataset/MnM/OpenDataset/Testing --only no_adapt pttea --batch_size 24 --lr 1e-2 --energy_mask --out results/upstream_mnm
sbatch bash/reproduce_gpu.sh --dataset mnm   --data ~/Dataset/MnM/OpenDataset/Testing --only no_adapt pttea --batch_size 1  --lr 1e-3 --energy_mask --out results/final_mnm_crop
sbatch bash/reproduce_gpu.sh --dataset myops --data ~/Dataset/MyoPS_Processed/all     --only no_adapt pttea --batch_size 1  --lr 1e-3 --energy_mask --out results/final_myops_crop
bash bash/sweep_myops.sh && python scripts/collect_sweep.py myops          # lr x batch sweep behind the "thesis settings"
```
`scripts/reproduce.py` appends a "vs PTTEA Table 1" block to each RESULTS.md.

**2. Prepare M&Ms cine (§3.2, §3.3).** Resample to 1 mm, one 256x256 crop window per
slice shared by all frames, ED/ES pairs for motion-model training and full frame
sequences for adaptation. `--crop_from pred` centres the crop on the source model's own
ED prediction (no ground truth used); the GT-centred crop is the upstream protocol.

```bash
python scripts/prep_mnm_cine.py --data ~/Dataset/MnM/OpenDataset/Testing --out ~/Dataset/MnM_cine      --holdout 36
python scripts/prep_mnm_cine.py --data ~/Dataset/MnM/OpenDataset/Testing --out ~/Dataset/MnM_cine_pred --holdout 36 --crop_from pred --only_holdout
```

**3. Train the motion model (§4.3).** AdaCS `train_vxm.py` unchanged, on the ED/ES pairs
of the 100 training patients. The 36 hold-out patients are never seen.

```bash
sbatch bash/adacs_train.sh ~/Dataset/MnM_cine/pairs_edes ~/adacs_mnm 180      # checkpoint: ls ~/adacs_mnm | tail -1
python scripts/chain_flow.py --frames ~/Dataset/MnM_cine/frames/holdout --flow_ckpt ~/adacs_mnm/motion_0160.pt --stride 5   # stride choice: warp GT_ED -> ES
```

**4. Sequential adaptation, all arms (§5.2 to §5.4).** `scripts/run_cine_tta.py` walks
each slice with `--stride 5`, both directions, five arms, and writes per-frame and
per-slice csvs plus RESULTS.md. `bash/final_runs.sh` runs the final configuration
(carried state, lambda_P = 5) on both crops and builds the regression dataset.

```bash
sbatch bash/final_runs.sh ~/adacs_mnm/motion_0160.pt
```

**5. Sensitivity (§5.5) and pseudolabel reliability (§5.7).**

```bash
sbatch bash/cine_sweep.sh ~/adacs_mnm/motion_0160.pt            # 14 settings, ED->ES, GT crop   -> results/cine_sweep/*/metrics.json
sbatch bash/energy_weight_sweep.sh ~/adacs_mnm/motion_0160.pt   # energy calibration + energy-weighted pseudolabel -> results/energy_calib, results/ew_sweep
```
`scripts/energy_calibration.py` writes CALIBRATION.md (patch energy vs patch IoU, AUC);
the sweep summary loop at the bottom of each bash script prints the per-arm table.

**6. Error analysis (§5.6).**

```bash
python scripts/error_saliency.py --frames ~/Dataset/MnM_cine/frames/holdout --flow_ckpt ~/adacs_mnm/motion_0160.pt --device cuda --out results/error_saliency
```

**7. Econometrics (§3.4, §6).** One row per patient x slice x direction x arm, outcome
= end-frame Myo Dice minus no-adaptation Dice, covariates measured before adaptation,
OLS with patient-clustered SEs.

```bash
python scripts/build_week6.py   --runs results/final/predcrop_both --meta ~/Dataset/MnM/OpenDataset/*.csv --out results/week6_final_predcrop   # dataset + specs (1)-(3) -> REGRESSIONS.md
python scripts/week6_summary.py --dataset results/week6_final_predcrop/week6_dataset.csv   # covariate table, decile effects, top-coding, paired arm tests -> SUMMARY.md
python scripts/week6_robust.py  --dataset results/week6_final_predcrop/week6_dataset.csv   # median regression, direction interaction -> ROBUST.md
```

## Adaptation loop in one paragraph

For each visited frame the UNet is put in TENT mode: all weights frozen except the
BatchNorm scale and shift, running statistics dropped so each layer normalises with the
test image's own statistics (`adapt.configure_model_for_tent`). Up to 10 Adam steps
(lr 1e-3, early stop on the loss) minimise

    L = lambda_E * ( -mean softplus(E(softmax f(x))) )  +  lambda_P * CE(f(x), warp(y_prev))

where `E` is the frozen patch-wise energy model (16x16 patches on 256x256) and
`warp(y_prev)` is the previous visited frame's prediction moved by the AdaCS flow with
nearest-neighbour sampling. The adapted parameters carry forward to the next frame. The
arms are `(lambda_E, lambda_P)` = (0,0) BN only, (1,0) energy, (0,5) pseudolabel,
(1,5) energy + pseudolabel; no-adaptation keeps the ACDC statistics and takes no step.
PTTEA's energy cleanup (patches scoring below 0.5 set to background) is applied in every
adapted arm.

## Upstream code notes

`external/` is never edited. `tta_wrapper/_bootstrap.py` patches, at import time, the
things needed to run it on Python 3.11 / torch 2.x: `inspect.getargspec` in
`models/modelio.py`, `torch.load(weights_only=True)` on the pickled checkpoints, and the
6-vs-5 return-value mismatch in `pseudolabel/eval_tta.py`. `tests/test_losses.py` checks
that `adapt_slice` reproduces `eval_tta.adapt_and_predict` to 1e-6 and the loss trajectory
in `pttea_seg/demo.ipynb`.

## Citations

Zhang et al., *Progressive Test Time Energy Adaptation for Medical Image Segmentation*, ICCV 2025 (arXiv:2503.16616).
Zhang et al., *Adaptive Correspondence Scoring for Unsupervised Medical Image Registration*, ECCV 2024.
Campello et al., *Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation: The M&Ms Challenge*, IEEE TMI 2021.
Bernard et al., *Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis*, IEEE TMI 2018.
