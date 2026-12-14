# Interpretability study: movement or artist?

Author: Bahadır Elmas

Code and results for the follow-up study

> B. Elmas, "Movement or Artist? Entanglement of Art Movement and Artist Information under Linear Projection in
> Frozen Visual Representations," manuscript (revised version), 2026.

The study uses the frozen features, the 20 movements and the 10 artist-disjoint folds of the first paper
(Elmas 2026, *Applied Sciences* 16(22), 11491, https://doi.org/10.3390/app162211491). It asks how strongly artist
identity is encoded in the representations of the ten encoders, whether movement information survives when the
directions that separate artists are removed, and how this answer depends on the readout and on the control
directions. No encoder is fine-tuned; every readout (10-NN vote, linear ridge classifier, multinomial logistic
regression, RBF kernel ridge, small MLP) is trained on the training artists of each fold only.

Revision (December 2026): the scripts interp15–interp25 were added for the analyses requested in peer review
(neutral controls, artist recognition, artist imbalance, subject and period, readout interaction on NGA, principal
angles, artist erasure with LEACE, additional readouts, MLP seeds and weight decay, refitting with five new fold
assignments and the Nadeau–Bengio test, the nine-movement NGA analysis and Table 4 with the actual variance-matched
PCA removal). The plan of the analyses requested by Reviewer 3 was written before they were run; its English
translation, with the decisions taken and the deviations from it, is in [`ANALYSIS_PLAN_R3.md`](ANALYSIS_PLAN_R3.md).
The controlled-perturbation analysis of the first version is no longer part of the paper; its scripts (interp06,
interp07, interp09, interp10) and results are available in release v1.3.0 of this repository. Of these, only
`interp07_perturb_analysis.py` remains here, because `interp11`, `interp12`, `interp14` and `interp_rev_common.py`
import its bootstrap function `macro_boot`; it is not needed otherwise.

## Files

```
interpretability/              the scripts, run from the repository root
  ANALYSIS_PLAN_R3.md            analysis plan of the second review round (English translation), decisions, deviations
  interp01_neighbours.py         nearest-neighbour measures: same-artist share, artist-inclusive and
                                 artist-disjoint 10-NN movement accuracy, leakage gap
  interp02_tests.py              paired comparisons of the encoders; 10-NN versus the trained classifier of the
                                 first paper on the same 10 folds
  interp03_probe.py              artist probe; removal of artist directions, top principal components, random
                                 directions and movement LEACE
  interp04_stats.py              pre-specified primary comparisons (Holm) and exploratory comparisons
  interp05_figure.py             Figure 2 of the first version (accuracy against removed variance, linear and 10-NN)
  interp07_perturb_analysis.py   kept only as a library: provides macro_boot (see above)
  interp08_step1_gaps.py         sensitivity to k; per-movement confidence intervals
  interp11_mlp_readout.py        the three readouts (linear, 10-NN, MLP) under the same removals
  interp12_inspect_nga.py        helper: lists the files of the external NGA test set (reads only)
  interp12_nga_replication.py    replication of the main removal result on the National Gallery of Art paintings
  interp13_figure1.py            Figure 1
  interp14_readout_interaction.py  direct test of the interaction between readouts
  interp_rev_common.py           shared code of the revision scripts (data loading, removals, checkpoints)
  interp15_artist_recognition.py artist recognition before and after removal (seen and unseen artists)
  interp16_controls.py           neutral controls (movement-centred PCA, shuffled-label directions), components of
                                 the removed variance, number of directions, readout training, renormalization
  interp16_figure3.py            Figure 3 (artist 128 minus each control, all models, three readouts)
  interp17_balance.py            artist imbalance: artist-balanced directions and class-weighted readouts
  interp18_nga_interaction.py    readout interaction tested directly on the NGA paintings
  interp19_artist_specificity.py subject and period carried by the artist directions
  interp_r3_common.py            shared code of interp20–25 (readouts, LEACE, batched MLP training, tests)
  interp20_angles.py             principal angles between the removed subspaces and the movement-mean subspace
  interp21_artist_leace.py       LEACE with artist labels (three levels) and its controls; all readouts
  interp22_readouts.py           part R: 2 x 2 readout design (ridge, kernel ridge, logistic regression, MLP);
                                 part S: MLP with 10 seeds and five weight decays; part W: sweep over r with all
                                 readouts
  interp22_figure2.py            Figure 2 (accuracy against removed variance, five readouts)
  make_refit_folds.py            the five new artist-disjoint fold assignments (seeds 101–105)
  interp23_refit.py              whole pipeline refitted on every fold of the new assignments; Nadeau–Bengio test
                                 over 60 folds
  interp24_nga9.py               NGA analysis restricted to the nine NGA movements; WikiArt with the same movements
  interp25_table4.py             Table 4 with the actual variance-matched PCA removal (and the interpolated first
                                 version, Table B2)
results/interpretability/      the result workbooks and the figures (PNG and PDF) written by the scripts
```

The scripts also write per-painting result files (`*.npz`) that later scripts read (for example
`interp03_removal_correct.npz` for `interp04_stats.py`, `interp11_correct.npz` for `interp14_readout_interaction.py`).
These files are not part of the repository; running the scripts in the order below creates them.

## Data and environments

The scripts take the repository folder as the project root (`--root`, or the environment variable
`ARTEMIS_ROOT`). They read:

- the extracted features of the first paper (Zenodo, [10.5281/zenodo.23710694](https://doi.org/10.5281/zenodo.23710694)),
  placed under `cache/embeddings/` (ResNet50) and `cache/embeddings/gpu/` (`wikiart_<model>_full`), as described
  in the main README;
- `data/metadata/image_list.csv.gz` and `splits/splits_artist_disjoint_L20.csv.gz` of this repository;
- `results/cv/` of this repository (only `interp02_tests.py`, for the comparison with the trained classifier);
- `splits/splits_refit_L20.csv.gz` (only `interp23_refit.py`), written by `make_refit_folds.py`; the same procedure
  with seed 42 reproduces the folds of `splits_artist_disjoint_L20.csv.gz` exactly with scikit-learn 1.7.2.

| Scripts | Environment |
|---|---|
| interp01–05, 08, 13, 14 and the figure scripts | the CPU environment of the notebooks and `analysis/` (`requirements-tf.txt`); TensorFlow is not used |
| interp11, interp12 | PyTorch is needed for the MLP (`requirements-gpu.txt`); a CPU is enough |
| interp15–25 | PyTorch (`requirements-gpu.txt`); a GPU is strongly recommended for interp16, 21–24 (`--gpu`) |

The revision scripts write a checkpoint after every fold (`--stop-after MINUTES` stops cleanly and a new run
continues from the checkpoint), so that they can run as a chain of short jobs on a cluster. In total they need
roughly 80–100 GPU hours.

`interp03_probe.py` accepts `--gpu` to run the nearest-neighbour search with
PyTorch; the results are the same. Most scripts accept `--pilot` for a short test run.

## Order of the runs

1. `python interpretability/interp01_neighbours.py`
2. `python interpretability/interp02_tests.py`
3. `python interpretability/interp03_probe.py` (several hours on a CPU)
4. `python interpretability/interp04_stats.py`
5. `python interpretability/interp08_step1_gaps.py`
6. `python interpretability/interp11_mlp_readout.py` (several hours), then `interp14_readout_interaction.py`
7. For the replication: the NGA files of the first paper (steps 1–3 of "External validation" in the main README;
   step 3 writes the ResNet50 features of the NGA paintings), then `interp12_nga_replication.py`
8. Revision: `interp15` to `interp19`, `interp20`, `interp21`, `interp22 --parts R`, `--parts S`, `--parts W`,
   `interp24`, `interp25`; then
   `python interpretability/make_refit_folds.py splits/splits_artist_disjoint_L20.csv.gz splits/splits_refit_L20.csv.gz`
   (the file is already in the repository), `interp23_refit.py --assign 101` … `--assign 105` and finally
   `interp23_refit.py --summary`
9. Figures: `interp13_figure1.py` (Figure 1), `interp22_figure2.py` (Figure 2; `--mean` for the mean of the models),
   `interp16_figure3.py` (Figure 3); `interp05_figure.py` draws Figure 2 of the first version

## Tables and figures of the paper (revised version)

Numbering of the revised paper and of its Supplementary Materials (S tables). Table numbers inside the docstrings of
the scripts refer to the version of the paper current when each script was written; use this table instead.

| Paper | Workbook (sheet) | Script |
|---|---|---|
| Table 1, Figure 1 | `interp01_neighbours.xlsx` (summary) | interp01; figure: interp13_figure1 |
| Table 2, Table S1 | `interp08_step1_gaps.xlsx` (per_movement_ci) | interp08 |
| Table 3 | `interp03_probe.xlsx` (artist_probe) | interp03 |
| Figure 2, Table S6 | `interp22_readouts_W.xlsx` (W_sweep) | interp22 part W; figure: interp22_figure2 |
| Figure 3 | `interp16_controls.xlsx` (contrasts) | interp16; figure: interp16_figure3 |
| Table 4 | `interp25_table4.xlsx` (actual) | interp25 |
| Table 5 | `interp11_mlp_readout.xlsx` (accuracy, contrasts); `interp14_readout_interaction.xlsx` (interaction) | interp11, interp14 |
| Table 6, Tables S7, S9 and S13 | `interp16_controls.xlsx` (accuracy, contrasts) | interp16 |
| Table S5 | `interp16_controls.xlsx` (variance) | interp16 |
| Table 7, Table S8 | `interp15_artist_recognition.xlsx` (accuracy, contrasts) | interp15 |
| Table 8, Tables S18 and S19 | `interp21_artist_leace.xlsx` (accuracy, contrasts; erasure, checks) | interp21 |
| Table 9, Tables S20 and S21 | `interp22_readouts_R.xlsx` (R_accuracy, R_contrasts; R_selection) | interp22 part R |
| Table 10, Tables S16 and S22 | `interp24_nga9.xlsx` (N_contrasts, W_contrasts, groups) | interp24 |
| Table A1 | `interp02_tests.xlsx` (kfold_tests); paired comparisons of Appendix A: (pairwise) | interp02 |
| Table B1 | `interp25_table4.xlsx` (matching); NGA columns: `interp12_nga_replication.xlsx` (variance_matching) | interp25, interp12 |
| Table B2 | `interp25_table4.xlsx` (interpolated) | interp25 |
| Table C1 | `interp14_readout_interaction.xlsx` (interaction) | interp14 |
| Table S2 | `interp01_neighbours.xlsx` (per_movement) | interp01 |
| Table S3 | `interp08_step1_gaps.xlsx` (k_sensitivity, k_ranking) | interp08 |
| Table S4 | `interp25_table4.xlsx` (per_movement) | interp25 |
| Table S10 | `interp17_balance.xlsx` | interp17 |
| Table S11 | `interp19_artist_specificity.xlsx` | interp19 |
| Table S12 | `interp18_nga_interaction.xlsx` (contrasts) | interp18 |
| Table S14 | `interp20_angles.xlsx` (summary) | interp20 |
| Table S15 | `interp22_readouts_S.xlsx` (S_seeds, S_contrasts) | interp22 part S |
| Table S17 | `interp12_nga_replication.xlsx` (accuracy, contrasts) | interp12 |
| Tables S23 and S24 | `interp23_refit.xlsx` (nb_tests) | make_refit_folds, interp23 |

Every workbook has a `settings` sheet with the parameters of the run (bootstrap replicates, seeds, models).
Confidence intervals are 95% intervals from an artist-level cluster bootstrap; the multiple-testing families are
described in the paper and in the docstring of each script.

## Licence

Code: MIT (`LICENSE`). Result workbooks and figures: CC BY 4.0 (`LICENSE-data.md`).
