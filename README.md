# RetinaHMF-Net

Joint diabetic retinopathy (DR) grading and macular edema (DME) detection from fundus photographs and OCT, trained on public datasets whose images are mostly **not** paired.

The central question of the study: *can unpaired public fundus images (with DR grades) and unpaired public OCT images (with macular labels) replace paired training data?* The network is trained with 0, 10, 25, 50 and 100 % of the paired training patients and always tested on eyes that have both images.

| Part | What it does | Code |
|---|---|---|
| HSL, heterogeneous supervision learning | Every label is the set of classes it still allows; a dataset is scored on the partitions that all its labels resolve | `losses/label_space.py`, `losses/evidential_loss.py` |
| PSPL, pathology-aware shared-private learning | Splits the tokens of each modality into a shared and a private stream | `models/pathology_disentanglement.py`, `losses/contrastive_loss.py` |
| TCUF, task-conditioned uncertainty fusion | Private evidence is added, shared evidence is counted once, unreliable or conflicting modalities raise the uncertainty | `models/uncertainty_fusion.py` |
| MMRD, missing-modality robust distillation | Trains the answers from one image on the same eyes | `losses/distillation_loss.py`, `training/objective.py` |

This repository holds the code, the settings and the plans of two later comparisons (`docs/`). It does not hold the paper (`paper/`), the images, the trained networks or the result files (`results/`). The commands below create the result files.

## Results

Test: 172 eyes of 92 patients with both images (for DR, the 168 eyes of 90 patients that have a grade), five folds by patient, mean of three seeds, 95 % intervals from resampled patients. The kappa is quadratically weighted and compares three DR levels.

| Paired training patients | DR, kappa | DR, kappa with fitted cuts | DME, AUROC |
|---|---|---|---|
| 0 % | 0.606 [0.511, 0.694] | 0.739 [0.657, 0.809] | 0.967 [0.938, 0.989] |
| 10 % | 0.654 [0.554, 0.733] | 0.691 [0.607, 0.762] | 0.965 [0.937, 0.987] |
| 25 % | 0.658 [0.556, 0.742] | 0.692 [0.592, 0.773] | 0.964 [0.935, 0.985] |
| 50 % | 0.683 [0.582, 0.767] | 0.716 [0.618, 0.789] | 0.969 [0.943, 0.988] |
| 100 % | 0.732 [0.641, 0.810] | 0.729 [0.634, 0.808] | 0.969 [0.939, 0.989] |

All paired training patients:

| Method | DR, kappa | DME, AUROC |
|---|---|---|
| Fundus only | 0.724 [0.622, 0.808] | 0.856 [0.788, 0.917] |
| OCT only | 0.661 [0.545, 0.758] | 0.982 [0.961, 0.995] |
| One fixed weight per task | 0.751 [0.671, 0.818] | 0.977 [0.953, 0.992] |
| Modality chosen on the validation fold | 0.683 [0.577, 0.773] | 0.982 [0.961, 0.995] |
| Concatenation | 0.776 [0.694, 0.846] | 0.973 [0.947, 0.991] |
| Gated multimodal unit | 0.747 [0.649, 0.821] | 0.979 [0.956, 0.993] |
| Low-rank bilinear | 0.766 [0.687, 0.827] | 0.972 [0.945, 0.990] |
| Cross-attention | 0.778 [0.699, 0.842] | 0.970 [0.943, 0.989] |
| Multimodal transformer | 0.748 [0.662, 0.817] | 0.960 [0.928, 0.986] |
| Probability average | 0.754 [0.675, 0.819] | 0.969 [0.935, 0.991] |
| Product of experts | 0.764 [0.687, 0.830] | 0.979 [0.954, 0.995] |
| Dempster's rule | 0.760 [0.677, 0.824] | 0.979 [0.955, 0.994] |
| Concatenation, joint answer only | 0.765 [0.688, 0.829] | 0.978 [0.956, 0.993] |
| Multimodal transformer, joint answer only | 0.765 [0.688, 0.829] | 0.960 [0.925, 0.986] |
| Early fusion, end to end on the pairs, from ImageNet weights | 0.719 [0.623, 0.796] | 0.962 [0.929, 0.986] |
| Concatenation, end to end on the pairs, from ImageNet weights | 0.736 [0.638, 0.806] | 0.943 [0.893, 0.980] |
| EyeMoSt+, reimplemented | 0.766 [0.685, 0.831] | 0.978 [0.954, 0.995] |
| IMDR, reimplemented | 0.756 [0.659, 0.830] | 0.973 [0.947, 0.991] |
| EDRL, reimplemented | 0.733 [0.649, 0.808] | 0.943 [0.902, 0.974] |
| FOCUS, reimplemented | 0.729 [0.610, 0.818] | 0.986 [0.968, 0.997] |
| RetinaHMF-Net | 0.732 [0.641, 0.810] | 0.969 [0.939, 0.989] |
| RetinaHMF-Net, no paired training eyes | 0.606 [0.511, 0.694] | 0.967 [0.938, 0.989] |

What the numbers say:

- Without paired training eyes, no loss in the AUROC was detected for DME (the interval allows a loss of up to 0.016), but the probabilities are worse (NLL higher by 0.081). The kappa for DR is lower by 0.126 (95 % interval [0.042, 0.211]). Without these eyes, the DR answer is that of the photograph alone.
- A part of this loss lies in the place of the cuts between the DR levels. Two cuts that 32 to 35 graded eyes of the validation fold set bring the kappa without paired training eyes to 0.739. This analysis is exploratory, and the macro F1-score did not gain detectably.
- No benefit of the pairing itself was detected. The same eyes with hidden pairing reach 0.732 and 0.970. The gain for DR seems to come from labeled images of the same source.
- With 10 % of the paired patients, the unpaired images in stage 3 raise the AUROC for DME by 0.026 (95 % interval [0.002, 0.053], not significant after the correction of Holm) over a network that learns in stage 3 from these pairs alone, and by 0.046 ([0.016, 0.079]) over the same network without a reliability. The kappa for DR is higher by 0.099 ([0.033, 0.170]) than that of the first network. Over the second one, no gain in the kappa was detected (the interval allows up to 0.071), but the NLL for DR is lower by 0.514 ([0.295, 0.749]) (table 13d).
- RetinaHMF-Net is **not** better than simpler fusion methods. With all pairs, concatenation reaches 0.776 and 0.973, and none of the differences between RetinaHMF-Net and these methods is significant after the correction of Holm. With half of the paired patients, concatenation and the product of experts reach a higher kappa for DR, and the product of experts already does so with a quarter of them (table 11d). For DME, OCT alone reaches 0.982.
- Four published models (EyeMoSt+, IMDR, EDRL and FOCUS) were reimplemented on the same encoders and not tuned (tables 06b to 06d). For DR, no difference from RetinaHMF-Net was detected. For DME, FOCUS has the highest AUROC of all fusion methods, 0.986. It is ahead of concatenation by 0.013 (95 % interval [0.004, 0.026]) and of RetinaHMF-Net by 0.017 ([0.002, 0.037], not significant after the correction of Holm). RetinaHMF-Net is ahead of EDRL by 0.026 ([0.006, 0.051]), but not significantly if these tests are corrected together with those of the other fusion methods. None of the four is significantly better than the better single image of a task.
- The unpaired images seem to be useful mainly where few pairs exist, although the following comparison concerns the whole procedure and not these images alone. A conventional network that starts from ImageNet weights and is trained end to end on the pairs alone reaches 0.468 and 0.846 with 10 % of the paired patients, and RetinaHMF-Net with the same patients is better by 0.186 (95 % interval [0.101, 0.270]) and 0.119 ([0.069, 0.174]) (table 13e). The encoders of stage 1 can explain this lead (table 13f). When the conventional network starts from them, its kappa rises by 0.135 ([0.079, 0.191]) and its AUROC by 0.096 ([0.058, 0.137]), and RetinaHMF-Net is not significantly better than any of the three versions of this network, which reach 0.602 to 0.663 and 0.942 to 0.962. With all pairs, the network from ImageNet weights reaches 0.736 and 0.943, and no difference from RetinaHMF-Net was detected (table 06).
- The learned reliability of an image is misleading for DR on a new dataset and should not be used as a warning.

## Start

Windows PowerShell, Python 3.12 and an NVIDIA GPU with 8 GB. Run all commands from this folder. The first two create the environment `.venv` next to this folder and are needed only once:

```powershell
py -3.12 -m venv ..\.venv
```

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The next command lists the steps of the study, and the one after it runs them:

```powershell
..\.venv\Scripts\python.exe -I run.py experiments.reproduce --list
```

```powershell
..\.venv\Scripts\python.exe -I run.py experiments.reproduce
```

The last of these commands runs the whole study: download (about 26 GB; the study needs about 60 GB of free disk space, with `.venv`), dataset audit, all encoders, all methods of the paper with 5 folds and 3 seeds, statistics, tables and figures. On a laptop with a GeForce RTX 4060 (8 GB), the trainings took about 20 hours in total. The command skips steps that are already finished, so it can be stopped and started again. `--start figures` repeats a step and everything after it. Finished runs of the grid always stay: delete `results/runs` first if the data, the encoders or the tokens have changed.

Tests (two to four minutes, no download needed, they build a small synthetic study). Do not hide the GPU with `CUDA_VISIBLE_DEVICES=-1`: the NVIDIA driver of the test laptop then crashes at the end of a Python process.

```powershell
powershell -ExecutionPolicy Bypass -File .\run_tests.ps1
```

## Single steps

| Step | Command after `..\.venv\Scripts\python.exe -I run.py` | Result |
|---|---|---|
| Download | `preprocessing.download_datasets` (`--only ddr`, `--list`) | `datasets/raw` |
| Records and splits | `preprocessing.build_manifest` | `metadata/raw_manifest.csv` |
| Harmonized images | `preprocessing.build_cache` | `datasets/cache`, `metadata/unified_manifest.csv` |
| Dataset audit | `preprocessing.audit_datasets` | `results/audit/audit.md` |
| Shortcut audit | `preprocessing.audit_shortcuts` | `results/audit/shortcuts.csv` |
| Scale of the photographs | `preprocessing.measure_field` | `results/audit/field_scale.csv`, `field_*.png` |
| Stage 1 | `training.pretrain --modality fundus` (or `oct`) | `checkpoints/pretrain_*.pt` |
| Another encoder for the comparison | `training.pretrain --modality fundus --name fundus_resnet50 --set model.fundus_backbone=resnet50.a1_in1k` | `results/stage1_fundus_resnet50.*` |
| Stage 2 | `training.extract_tokens` | `datasets/cache/tokens_*.npy` |
| Stage 3, one run | `training.train_multimodal --name test --set data.fold=1 train.paired_fraction=0.25` | `results/runs/test` |
| Stage 3, all methods | `experiments.run_experiments --workers 3` (`--groups`, `--seeds`, `--list`) | `results/runs` |
| Networks trained from the pixels of the paired eyes, with all and with fewer pairs | `experiments.run_experiments --groups endtoend` (one worker, needs the whole GPU) | `results/runs` |
| The same network from the encoders of stage 1 instead of ImageNet weights, with few pairs (plan in `docs/retinal_start.md`) | `experiments.run_experiments --groups start` (one worker, needs the whole GPU) | `results/runs` |
| Published fusion models (EyeMoSt+, IMDR, EDRL), rebuilt on the same encoders (`models/published.py`, settings and test plan in `docs/published_models.md`), and six checks: EyeMoSt+ with three times as many steps, with its ranking loss summed over a batch (two lengths) and without this loss, IMDR without its bound on the mutual information, EDRL without the Jensen-Shannon divergence that its released code switches off | `experiments.run_experiments --groups published published_check` | `results/runs` |
| FOCUS, which also trains a network from the pixels (`training/anchor.py`) | `experiments.run_experiments --groups focus --workers 2` (two workers fill 8 GB, so run nothing else on the GPU), after the steps `fundus_scratch`, `oct_scratch` and `views` of `experiments.reproduce` | `results/runs` |
| Evidence function and reliability, compared on held-out training images | `experiments.evidence_function` | `results/analysis/evidence_function.csv` |
| Statistics | `experiments.analyse --workers 6` | `results/analysis` |
| Counts and single eyes of the case study | `experiments.case_study` | `results/analysis/case_*.csv` |
| Explanations | `explainability.explain` | `results/explainability` |
| Operations and latency | `experiments.measure_complexity` (nothing else on the GPU) | `results/analysis/complexity.csv` |
| Tables, figures, paper | `experiments.make_tables`, `experiments.make_figures`, `experiments.make_diagrams`, `experiments.make_paper` | `results/tables`, `results/figures`, `paper` |
| PDF files of the paper | `experiments.make_paper --pdf` (needs MiKTeX or TeX Live) | `paper/submission` |

The grid can be stopped at any time and started again; finished runs are kept, and a worker that stops is replaced. The many small GPU operations of a training step are recorded once and then launched together (`training/recorded_step.py`). This makes a run several times faster and changes the result by no more than the rounding of the GPU; `--set train.record=false` switches it off. A repeated training of the full model is not identical to the last digit on the GPU: in four repetitions of one run, the probabilities of its 82 test eyes changed by at most 0.005, and no decision changed. All comparison methods use the training patients, the steps of the joint training and the label losses of the full model, but they have a softmax output without the evidence penalty (Dempster's rule keeps the evidence), no shared-private split, no distillation and no quality score. The exceptions are the networks trained from the pixels of the pairs, the two rows with the joint answer only, and the four published models. These keep the parts of their papers, for example the distillation of IMDR and EDRL and the split into common and specific features of IMDR, EDRL and FOCUS. EyeMoSt+ knows only the reported classes and therefore scores its labels on them. The full model keeps a quarter of the training patients for its reliability, which it learns in 300 further steps. The group `length` repeats six networks with three times the steps (table 20). The table numbers in this file are those of the files that the steps above write to `results/tables`, for example `20_training_length.csv`; the paper numbers its tables differently.

All main results take the most probable DR level. `experiments.analyse` also reports the level from two cuts on the expected level, which the validation eyes of each fold set (`level_cuts`, tables 11b and 11c). This analysis was added after the first results were known, so it is exploratory. Several groups of tests were also added after the values of the methods were known: missing and degraded images and the two parts of MMRD (table 08c), the DR cuts of the other fusion methods (11c), three other fusion methods with fewer pairs (11d), the gain over the training without pairs (11e), the unpaired images in stage 3 (13d) and the longer training without pairs (20b). The differences in the NLL before the calibration (13) and in the gain by the longer training (last rows of 20b), the difference between confidence and reliability (14), the effect of the discount on the answers from one image (14d), all intervals for images outside the scope (15) and the differences between the networks in the case study (21b) were added later too. The end-to-end network with fewer pairs (13e) was planned after its first results with all pairs. The comparisons with the three settings of earlier versions (whole wide-field photographs, softplus evidence, reliability learned with the evidence) and those on the wide-field eyes alone were planned after first results of these versions, but before the final runs. The comparisons with the four published models (tables 06b to 06d) were added when the results of all methods before them were known; their dated plan is in `docs/published_models.md`. The end-to-end network from the encoders of stage 1 (table 13f) came last of all; its settings, its tests and the rule for the wording were fixed in `docs/retinal_start.md` before the first of these runs. Table 16b lists every group of tests with its size.

Every setting is in `configs/default.yaml`, and every single step accepts `--set key=value`; for the whole study, change the file. Each ablation and baseline is a set of such overrides in `experiments/run_experiments.py`.

## Data

| Dataset | Role | Labels used | Terms |
|---|---|---|---|
| [OCT-AND-EYE-FUNDUS](https://github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET) | Paired eyes, 5-fold cross-validation | DR in three levels, DME | Academic use with attribution ([stated by the owner](https://github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET/issues/2)) |
| [DDR](https://github.com/nkicsl/DDR-dataset) | Fundus, training and test | DR grades 0 to 4 | CC BY-NC-SA 4.0 |
| [IDRiD](https://doi.org/10.5281/zenodo.17219542) | Fundus, training and test | DR grades 0 to 4, DME risk | CC BY 4.0 |
| [DeepDRiD](https://github.com/deepdrdoc/DeepDRiD) | Fundus, external test | DR grades 0 to 4 | CC BY-SA 4.0 |
| [OCT2017](https://doi.org/10.17632/rscbjbr9sj.3) (Kermany, version 3) | OCT, training and test | Normal, DME, CNV, drusen | CC BY 4.0 |
| [MMRDR](https://doi.org/10.6084/m9.figshare.29423747), OCT part | OCT, training and test | No DME, DME sparing or involving the center | CC BY 4.0 |
| [OCTDL](https://doi.org/10.17632/sncdhf53xc.4) | OCT, external test | DME, normal, others | CC BY 4.0 |
| [Duke](https://people.duke.edu/~sf59/Srinivasan_BOE_2014_dataset.htm) (Srinivasan 2014) | OCT volumes, external test | DME, AMD, normal | Research use, no redistribution |

Please cite the papers of the datasets that you use. The owners of the paired eyes name two references: Hughes-Cano et al., [Improved predictive diagnosis of diabetic macular edema based on hybrid models: An observational study](https://doi.org/10.1016/j.compbiomed.2024.107979), Computers in Biology and Medicine 170, 107979, 2024, and Hughes Cano, Olivares Pinto and Thébault, "Dataset of Eye Fundus and OCT Images for the Study of Diabetic Macular Edema and Diabetic Retinopathy".

Each raw folder holds a `SOURCE.json` with the title, the terms, a page and the date of the download. For OCT2017, DDR and OCTDL, this is the page of the original publication, but the files come from `zacharielegault/Kermany2017-OCT` and `ctmedtech/DDR-dataset` on Hugging Face and from record 10839556 on Zenodo. IDRiD comes from record 17219542 on Zenodo. The versions are fixed in `preprocessing/download_datasets.py`. Do not publish the processed images.

Five things to know before using the numbers:

- **The paired set has an acquisition shortcut.** A block of record numbers contains almost only healthy eyes, and marks of the image export tell this block apart. The main results therefore use the block that mixes healthy and diseased eyes; results on all paired eyes are in separate tables, because the shortcut and the larger share of healthy eyes influence them.
- **Two kinds of cameras remain in this block.** 133 of its 172 photographs show a wide field, in which lesions look small. The central part is cut out so that they have the size that the encoder learned (`data.wide_field: matched`). The group `field` of the experiment grid repeats the main runs with the whole photographs, and tables 05g to 05i use the wide-field eyes only.
- **Without paired training eyes, no OCT image has a DR grade.** The fused DR answer is then the answer of the fundus photograph.
- **DME labels differ between datasets.** IDRiD defines DME risk by the distance of exudates on the photograph, the OCT datasets by the retinal structure.
- **Two records of the paired set are doubtful.** The photographs of patient 2052 seem to be exchanged between the eyes, and the harmonization has replaced parts of a saturated layer in the B-scan of the right eye of patient 1992. Both patients stay in the test set.

Copies of images are removed by a fingerprint in `preprocessing/build_cache.py`. Twenty-three more images whose copies were saved again or made darker are listed there by name (`HIDDEN_COPIES`). The official splits of DDR and IDRiD also hold different photographs of one eye on both sides. `preprocessing/repeated_eyes.csv` lists the 20 pairs that were found; they stay in the test sets.

To add a dataset, write a function in `preprocessing/build_manifest.py` that returns a table (`table_of`) with one row for each eye, image or volume and its labels as class sets (`1|2` means "class 1 or 2", an empty cell means unknown). Add the function to `ADAPTERS` in the same file, and put the images and a `SOURCE.json` into `datasets/raw/<name of the function>`.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own terms (table above). This also holds for the few image names and grades in `preprocessing/repeated_eyes.csv`, `preprocessing/build_cache.py` and `tests/test_preprocessing.py`, which are not under the MIT License. Those of DDR ([Li et al., 2019](https://doi.org/10.1016/j.ins.2019.06.011)) are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Those of IDRiD ([Porwal et al., 2018](https://doi.org/10.3390/data3030025)) and OCTDL ([Kulyabin et al., 2024](https://doi.org/10.1038/s41597-024-03182-7)) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pairs and the numbers of matched points were added here. Images and trained weights are not part of this repository.

This is research software. It is not a medical device.
