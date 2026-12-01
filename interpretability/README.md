# Interpretability study: movement or artist?

Code and results for the follow-up study

> B. Elmas, "Movement or Artist? Readout-Dependent Separability of Art Movement and Artist Information under
> Linear Erasure in Frozen Visual Representations," manuscript, 2026.

The study uses the frozen features, the 20 movements and the 10 artist-disjoint folds of the first paper
(Elmas 2026, *Applied Sciences* 16(22), 11491, https://doi.org/10.3390/app162211491). It asks how strongly artist
identity is encoded in the representations of the ten encoders, whether movement information survives when the
directions that separate artists are removed, and which visual cues (colour, fine texture, global composition)
movement recognition relies on. No encoder is fine-tuned; every readout (10-NN vote, linear ridge classifier,
small MLP) is trained on the training artists of each fold only.

## Files

```
interpretability/              the scripts, run from the repository root
  interp01_neighbours.py         nearest-neighbour measures: same-artist share, artist-inclusive and
                                 artist-disjoint 10-NN movement accuracy, leakage gap
  interp02_tests.py              paired comparisons of the encoders; 10-NN versus the trained classifier of the
                                 first paper on the same 10 folds
  interp03_probe.py              artist probe; removal of artist directions, top principal components, random
                                 directions and movement LEACE
  interp04_stats.py              pre-specified primary comparisons (Holm) and exploratory comparisons
  interp05_figure.py             Figure 2
  interp06_perturb_extract.py    features of perturbed paintings (grayscale, blur, patch shuffling); GPU
  interp07_perturb_analysis.py   readouts fitted on clean paintings, applied to perturbed paintings
  interp08_step1_gaps.py         sensitivity to k; per-movement confidence intervals
  interp09_perturb_shift.py      transfer, centered and matched readouts after a perturbation
  interp10_readout_balanced.py   confidence intervals of the readout contrast after a perturbation; extraction check
  interp11_mlp_readout.py        the three readouts (linear, 10-NN, MLP) under the same removals
  interp12_inspect_nga.py        helper: lists the files of the external NGA test set (reads only)
  interp12_nga_replication.py    replication of the main removal result on the National Gallery of Art paintings
  interp13_figure1.py            Figure 1
  interp14_readout_interaction.py  direct test of the interaction between readouts
results/interpretability/      the result workbooks and Figures 1 and 2 (PNG and PDF) written by the scripts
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
- `results/cv/` of this repository (only `interp02_tests.py`, for the comparison with the trained classifier).

| Scripts | Environment |
|---|---|
| interp01–05, 07–10, 13, 14 | the CPU environment of the notebooks and `analysis/` (`requirements-tf.txt`); TensorFlow is not used |
| interp11, interp12 | PyTorch is needed for the MLP (`requirements-gpu.txt`); a CPU is enough |
| interp06 | GPU environment (`requirements-gpu.txt`) and the WikiArt images under `data/wikiart/` |

`interp03_probe.py` and `interp07_perturb_analysis.py` accept `--gpu` to run the nearest-neighbour search with
PyTorch; the results are the same. Most scripts accept `--pilot` for a short test run.

## Order of the runs

1. `python interpretability/interp01_neighbours.py`
2. `python interpretability/interp02_tests.py`
3. `python interpretability/interp03_probe.py` (several hours on a CPU)
4. `python interpretability/interp04_stats.py`
5. `python interpretability/interp08_step1_gaps.py`
6. `python interpretability/interp06_perturb_extract.py --model all` (GPU), then
   `python interpretability/interp07_perturb_analysis.py`, `interp09_perturb_shift.py` and `interp10_readout_balanced.py`
7. `python interpretability/interp11_mlp_readout.py` (several hours), then `interp14_readout_interaction.py`
8. For the replication: the NGA files of the first paper (steps 1–3 of "External validation" in the main README;
   step 3 writes the ResNet50 features of the NGA paintings), then `interp12_nga_replication.py`
9. Figures: `interp13_figure1.py` and `interp05_figure.py`

## Tables and figures of the paper

| Paper | Workbook (sheet) |
|---|---|
| Table 1, Figure 1 | `interp01_neighbours.xlsx` (summary) |
| Table 2, Table B1 | `interp08_step1_gaps.xlsx` (per_movement_ci) |
| Table B2 | `interp01_neighbours.xlsx` (per_movement) |
| Table B3 | `interp08_step1_gaps.xlsx` (k_sensitivity, k_ranking) |
| Table A1 | `interp02_tests.xlsx` (kfold_tests); paired comparisons of Appendix A: (pairwise) |
| Table 3 | `interp03_probe.xlsx` (artist_probe) |
| Table 4, Figure 2 | `interp04_stats.xlsx` (primary); `interp03_probe.xlsx` (removal) |
| Table 5 | `interp11_mlp_readout.xlsx` (accuracy, contrasts); `interp14_readout_interaction.xlsx` (interaction) |
| Table 6 | `interp04_stats.xlsx` (per_movement) |
| Tables 7 and 10 | `interp07_perturb.xlsx` (summary, change_vs_none, per_movement) |
| Tables 8 and 9, Table C1 | `interp09_perturb_shift.xlsx` (accuracy, balanced_accuracy, shared_shift) |
| Section 4.5.3, significance marks of Table 9 | `interp10_readout_balanced.xlsx` (contrast) |
| Table 11 | `interp12_nga_replication.xlsx` (accuracy, contrasts) |
| Table D1 | `interp11_mlp_readout.xlsx` and `interp12_nga_replication.xlsx` (variance_matching); `interp04_stats.xlsx` (primary, column `pca_reference`) |
| Table E1 | `interp14_readout_interaction.xlsx` (interaction) |

Every workbook has a `settings` sheet with the parameters of the run (bootstrap replicates, seeds, models).
Confidence intervals are 95% intervals from an artist-level cluster bootstrap; the multiple-testing families are
described in the paper and in the docstring of each script.

## Licence

Code: MIT (`LICENSE`). Result workbooks and figures: CC BY 4.0 (`LICENSE-data.md`).
