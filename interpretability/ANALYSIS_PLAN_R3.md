# Analysis plan for the second review round (Reviewer 3)

Manuscript: applsci-4778858, "Movement or Artist? Entanglement of Art Movement and Artist Information under Linear
Projection in Frozen Visual Representations"

Author: Bahadır Elmas

Written on 11 December 2026 in Turkish (internal version Rev1), before any of the analyses below was run. This file is
an English translation of that document. The settings, the primary outcomes and the interpretation rules have not
been edited; the only additions are this header, the bracketed editorial notes and the last two sections ("Decisions"
and "Deviations from the plan"), which record what was decided and what was done differently. Table, section and
version numbers inside the plan refer to the manuscript as it stood on 11 December 2026; the mapping to the tables and
figures of the final revised paper is given in `README.md`.

## 1. Purpose of this document

In the introduction of their report, Reviewer 3 states that the interaction tests were "added after the results were
seen". To avoid the same criticism for the new analyses, the plan is written first and the analyses are run
afterwards.

The plan rests on three rules:

1. **Primary outcomes are reported whatever they show.** All primary outcomes listed in Section 5 are given in the
   response letter and shown in the paper, in an appendix if necessary. What enters the paper remains the author's
   decision.
2. **Settings are not changed after looking at results.** If a change becomes unavoidable (for example, a bug in a
   script), the change and its reason are recorded in writing and stated in the response letter.
3. **Everything is learned from the training artists only.** Directions, penalties, kernel widths and early stopping
   are set, as in the paper, with the training and validation artists; the test artists are never used for any
   choice.

## 2. Summary

The nine comments of Reviewer 3 and the planned work for each:

| Comment | What the reviewer asks | What the manuscript already has | Planned work | Computing load |
|---|---|---|---|---|
| 1 | Artist directions may favour the linear readout by construction; principal angles and a within-movement scatter control. | The requested control exists: movement-centred PCA (MC-PCA), Table 7. | Principal angles; a 128-direction version of MC-PCA. | Low |
| 2 | LEACE with artist labels; movement accuracy with the three readouts. | None (LEACE only with movement labels). | Artist LEACE at three levels; a neutral control of the same size; five readouts. | Medium |
| 3 | Logistic regression and RBF kernel ridge. | Similar: Lin-CE. | Two new readouts; a 2 × 2 design. | Medium |
| 4 | The MLP with at least 10 seeds and different weight decays. | A single training run. | 10 seeds × 5 weight decays, 6 removal settings. | Medium |
| 5 | Uncertainty computed by refitting the pipeline. | Bootstrap over fixed predictions. | 5 new fold assignments, whole pipeline refitted; Nadeau–Bengio test. | Heaviest |
| 6 | Actual PCA removal instead of an interpolated value; accuracy against removed variance; check of the ridge penalty. | Interpolated value in Table 4; actual PCA in Tables 5 and 7. | Table 4 with actual PCA; curves with confidence intervals for all readouts; penalty table. | Medium |
| 7 | Possible memorisation in the pretraining data. | NGA analysis. | NGA and WikiArt compared with the same class balance; image–text models reported separately. | Low |
| 8 | NGA: restrict to 9 movements; balanced accuracy; "partial" in the abstract. | Balanced accuracy exists, with 20 classes; "partially" already in the current draft (Rev55). | A 9-movement pipeline. | Low |
| 9 | Perturbation analysis: confidence intervals, a shuffle not aligned with patches, or a separate paper. | Sections 3.6, 4.6, 5.5; Tables 9–12. | Author's decision: remove (proposed) or complete. | None / Medium |

## 3. Settings shared by all analyses

**Models and data.** The 10 models of the paper and the stored feature vectors are used; no new features are extracted
(except under option B of comment 9). The folds are the 10 artist-disjoint folds of the paper (seed 42). For comment 5,
five new fold assignments are added.

**Removal settings.**

- No removal (baseline).
- Artist directions, 128 (Equation 3).
- PCA, variance-matched: in every fold, the actual number of principal components that removes the same variance as
  the artist directions (comment 6).
- MC-PCA: movement-centred PCA; variance-matched (in the paper) and 128 directions (new).
- Shuffled labels, 128: directions found with the same method after the artist labels are shuffled within movements.
- Movement LEACE: positive control (in the paper).
- Artist LEACE and shuffled-artist LEACE: new (comment 2).

**Readouts.** In answer to comment 3, the readouts are arranged in a 2 × 2 design, so that a difference between
readouts can be attributed either to linearity or to the loss function and input scaling:

| | Linear | Nonlinear |
|---|---|---|
| Squared loss, normalised input | Ridge (in the paper) | RBF kernel ridge (new) |
| Cross-entropy, standardised input | Logistic regression (new) | MLP (in the paper) |
| No loss function | | 10-NN (in the paper) |

Lin-CE of the paper (a linear softmax trained like the MLP) is kept for comparison.

**Measures and statistics.**

- Measures: overall accuracy (primary); balanced accuracy and artist-macro accuracy (secondary).
- Primary test: Nadeau–Bengio corrected t-test over 60 folds (comment 5); Holm correction over the 10 models.
- Secondary: the artist-level paired bootstrap of the paper (10,000 replicates). These intervals are labelled
  "with the pipeline held fixed".

## 4. Plan by comment

### Comment 1. Do the artist directions favour the linear readout?

*What the reviewer says.* The artist directions are the largest directions of the within-movement scatter. Removing them
shrinks the within-class spread; this resembles Fisher's linear discriminant analysis and helps any linear classifier
by construction. PCA, in contrast, also removes between-movement differences. The positive "artist − PCA" difference
of the linear readout may therefore be partly a mathematical consequence. The reviewer asks for two things: the
principal angles between the artist directions and the space spanned by the movement means, and a control that removes
the largest directions of the total within-movement scatter.

*Note.* The reviewer points to a valid issue, which was already seen during the revision and is the reason the main
claim was changed. The requested control is exactly the movement-centred PCA (MC-PCA) of the manuscript: the principal
components after subtracting the movement mean, i.e. the largest directions of the total within-movement scatter. With
this control the advantage of the linear readout already disappears (Table 7). Only the principal angles are missing.

To do:

- Principal angles: for every model and fold, the 19 principal angles between the 128 artist directions and the
  19-dimensional space spanned by the movement means. The same measurement for variance-matched PCA, variance-matched
  MC-PCA and the shuffled-label directions.
- Summary measures: the share of the movement space lying inside the removed space (mean of the squared cosines), the
  largest and the smallest cosine. Values are given as the mean and range over the 10 folds.
- Principal angles between the artist directions and the MC-PCA directions: they show how much the two spaces overlap.
  If, as the reviewer says, they differ only in the artist component, the overlap will be high.
- A 128-direction (dimension-matched) version of MC-PCA is added to Table 7 with all readouts. At present only the
  variance-matched version exists.

To report: a new appendix table (principal angles) and an MC-PCA 128 row in Table 7.

### Comment 2. Erasing artist information with LEACE

*What the reviewer says.* LEACE has been applied only with movement labels, never with artist labels. LEACE (or INLP)
with artist labels should be applied and movement accuracy measured with the three readouts. This answers the
question of the title directly. The reviewer also notes that after removing 128 directions, 38–55% of the neighbours
still belong to the same artist.

*Note.* Artist information is erased linearly and completely, and it is checked whether movement is still readable. If
movement information also disappears, this directly supports the claim that movement and artist information are
entangled. If movement information remains, the claim is corrected accordingly.

An important dimensionality problem. LEACE removes K − 1 dimensions for K artists. A fold has 753–765 training artists.
The smallest feature dimension is 768, so LEACE with all artists removes about 764 dimensions in these models and
leaves 4; the result becomes meaningless. The share of removed dimensions would also vary greatly between models.
Three levels are therefore proposed:

| Level | Which artists? | Artists per fold (share of training paintings) | Largest number of removed dimensions |
|---|---|---|---|
| Primary | At least 50 training paintings | 221–242 (about 80%) | 241 |
| Secondary | At least 20 training paintings | 467–482 (about 94%) | 481 |
| The reviewer's request, literally | All training artists | 753–765 (100%) | 764; interpreted only in models whose dimension allows it |

- LEACE is learned from the training paintings of the selected artists and applied to all paintings. The readouts are
  trained on all training paintings.
- Neutral control: the same LEACE after shuffling the artist labels within movements. Each artist's number of paintings
  in each movement is preserved; the same number of dimensions is removed, but what is removed is not artist identity.
  This separates the effect of "removing many dimensions" from that of "removing artist information".
- Why movement information is not removed by construction: 498 of the 936 WikiArt artists (53%) have paintings in more
  than one movement, and 72% of the paintings belong to these artists. If every artist belonged to a single movement,
  artist LEACE would remove linear movement information mathematically. Here the difference between the same artist's
  paintings in different movements remains, so the test is meaningful. This point will be explained in one sentence in
  the paper.
- Check that the erasure works: (i) linear recognition of seen artists should fall to chance; (ii) recognition of unseen
  artists (the method of Section 3.8) and the same-artist neighbour share are measured. This also answers the
  reviewer's 38–55% remark.
- Readouts: the five readouts and Lin-CE.

To report: at every level, movement accuracy (no removal, artist LEACE, shuffled artist LEACE); primary comparison
"artist LEACE − shuffled artist LEACE"; the difference of this quantity between readouts (interaction); the number of
removed dimensions and the share of removed variance.

### Comment 3. Logistic regression and RBF kernel ridge

*What the reviewer says.* The readouts differ not only in linearity but also in the loss function (squared loss,
cross-entropy, no loss) and in input standardisation. To isolate the effect of linearity, logistic regression (linear,
cross-entropy, standardised input as in the MLP) and RBF kernel ridge (nonlinear, convex, squared loss) should be added.

*Note.* The two new readouts complete the 2 × 2 design of Section 3. Ridge and kernel ridge differ only in linearity;
so do logistic regression and the MLP. Ridge and logistic regression differ only in the loss and input scaling.

Logistic regression (multinomial):

- Inputs standardised as for the MLP; cross-entropy loss with an L2 penalty.
- Trained on the full data with L-BFGS until convergence; no early stopping. This is the difference from Lin-CE of the
  paper, which uses stochastic training and early stopping.
- The penalty is selected on the validation artists among 6 values between 10⁻⁶ and 10⁻¹, and reselected after every
  removal.

RBF kernel ridge:

- The same input (normalised vectors) and the same loss (squared loss on one-hot targets) as ridge; the only
  difference is the RBF kernel.
- The full kernel matrix cannot be computed for about 50,000 training paintings, so the Nyström approximation is used:
  4,096 landmarks drawn at random from the training paintings. A sensitivity check with 8,192 landmarks is run in one
  model.
- Kernel width γ = c / m, where m is the median squared distance between training paintings and c ∈ {0.5, 1, 2, 4}.
  γ and the penalty are selected jointly on the validation artists and reselected after every removal.

Comparisons (Δ: accuracy difference between artist removal and a control; controls PCA, MC-PCA and shuffled; also the
movement LEACE effect):

- Effect of linearity within the same loss: Δ_Ridge − Δ_KernelRidge and Δ_LogReg − Δ_MLP.
- Effect of the loss and input scaling within linear readouts: Δ_Ridge − Δ_LogReg.

To report: five-readout versions of Tables 5 and 7 and a 2 × 2 interaction table.

### Comment 4. Sensitivity of the MLP to the seed and the regularisation

*What the reviewer says.* The MLP result rests on a single training run and a single setting (512 units, weight decay
10⁻⁴, 20% dropout). It should be retrained with at least 10 seeds and over a range of weight decays, and the
variability of "artist − PCA", of the LEACE effect and of I₂ reported. With strong regularisation the MLP may behave
like the linear readout, which would weaken the claim.

*Note.* The MLP is trained 10 times in every setting and with 5 regularisation strengths, and the spread of the
results is shown.

Network (the MLP of the paper; only the seed and the weight decay change):

| Layer / item | Setting |
|---|---|
| Input | d-dimensional feature vector (768–2048 depending on the model), standardised with the mean and standard deviation of the training paintings |
| Hidden layer | 512 units, ReLU transfer function |
| Dropout | 0.2 |
| Output layer | 20 units (movements), softmax; loss: cross-entropy |
| Training | Adam, learning rate 10⁻³, batch 512, at most 30 epochs; early stopping on the validation artists, patience 4 |
| Data | The training paintings of the fold (about 50,000); validation: 10% of the training artists; test: the artists of the fold |
| Varied | Seed: 10 values. Weight decay: 10⁻⁵, 10⁻⁴ (paper), 10⁻³, 10⁻², 10⁻¹. Also, in every setting, a "selected" version whose weight decay is chosen on the validation artists |

- Removal settings: no removal, artist 128, variance-matched PCA, variance-matched MC-PCA, shuffled 128, movement
  LEACE.
- Implementation: the 10 seeds are trained simultaneously on the GPU. Every seed has its own initial weights, its own
  data order and its own early stopping; the result is the same as training them separately, only faster.

To report (for every weight decay: mean, standard deviation, minimum and maximum over the 10 seeds): artist − PCA,
artist − MC-PCA and artist − shuffled differences; the LEACE effect; I₂; the number of seeds whose sign differs. One
figure: I₂ and the LEACE effect against the weight decay, with the seed range.

### Comment 5. Uncertainty that includes refitting (the heaviest task)

*What the reviewer says.* All confidence intervals and p values rest on fixed predictions. The variability that arises
when the MLP, the ridge penalty, the PCA basis, the LEACE transformation and the artist directions are re-learned, and
the overlap of training sets in cross-validation, are not taken into account. Most adjusted p values are at the
resolution limit of the bootstrap. Either the whole pipeline should be refitted inside the bootstrap, or the
artist-disjoint cross-validation should be repeated with at least five different fold assignments and the
Nadeau–Bengio correction applied.

*Note.* The whole pipeline is rebuilt on 5 new fold assignments, so that the uncertainty also contains the variability
from re-learning everything. Refitting 10,000 times inside the bootstrap is computationally impossible; the reviewer's
second option is used. The Nadeau–Bengio test is already used in the paper (Appendix A) and its reference is in the
reference list; no new reference is needed.

- New fold assignments: with the method of the previous study (StratifiedGroupKFold, artists as groups, 10 folds; 10%
  of the training artists held out for validation). The seeds are 101, 102, 103, 104 and 105, so they do not coincide
  with seed 42 of the paper or with seeds 42–51 of the SSS repetitions. The assignments are saved as a file and
  uploaded to GitHub before the analyses.
- Re-learned in every fold: artist directions, PCA, MC-PCA, shuffled directions, movement LEACE, artist LEACE (primary
  level), the number of components for variance matching, the ridge penalty, the logistic-regression penalty, the
  kernel-ridge γ and penalty, the MLP (a fold-specific seed, the weight decay of the paper).
- Readouts: the five readouts and Lin-CE.
- Test: the assignment of the paper and the 5 new assignments, 6 × 10 = 60 folds in total. The comparison difference
  is computed in every fold. Corrected repeated cross-validation t-test: t = mean / √[(1/60 + n_test/n_train) · s²],
  59 degrees of freedom. Holm correction over the 10 models.
- Tested: all primary outcomes of Section 5.

To report: for every test, the mean over the 60 folds, the corrected 95% confidence interval, p and the Holm-adjusted
p; also the means of the 6 assignments (variability between assignments). The bootstrap intervals remain as secondary.

### Comment 6. Actual PCA removal and accuracy against removed variance

*What the reviewer says.* The primary PCA value of Table 4 is a linear interpolation between the r = 32 and r = 128
results. This is not the accuracy of an actual transformation; it should be replaced by an actual PCA removal of equal
variance. A plot of accuracy against removed variance, with confidence intervals, for both removals and all readouts
would be more convincing than a single point. It should also be verified that the ridge penalty is reselected after
every removal.

*Note.* The interpolated value of Table 4 is replaced with the actual PCA removal. These values were already computed
for Tables 5 and 7; confidence intervals are added for Table 4. The code was checked and the ridge penalty is
reselected after every removal; this will also be shown in a table.

- Table 4: the PCA column is recomputed with the actual, variance-matched PCA. The description of the interpolation in
  Section 3.5 and Appendix D1 is removed.
- Sweep: r = 16, 32, 64, 128 and 256 for artist directions, PCA, MC-PCA, shuffled labels and random directions; all five
  readouts (in the sweep, the MLP with a single seed per fold). Horizontal axis: share of removed variance; vertical
  axis: movement accuracy; artist-level bootstrap 95% confidence bands. A new figure, replacing or next to Figure 2.
- Penalty table: the ridge penalty selected in every setting and fold; a summary table in the appendix.

### Comment 7. Possible memorisation in the pretraining data

*What the reviewer says.* WikiArt images are very likely included in the pretraining data of the image–text models.
Part of the movement and artist information may be memorised, which could be why the largest differences appear in
these models. A near-duplicate search in LAION should be carried out, or it should be shown that the findings hold for
these models on NGA with an equivalent class balance.

*Note.* No index for a near-duplicate search in LAION is available to the author; this will be stated plainly in the
response. The reviewer's second option is used: NGA and WikiArt are compared with the same 9 movements and the same
class balance, and the image–text models are reported separately.

- With the 9-movement NGA analysis of comment 8, an artist-disjoint evaluation is carried out on WikiArt with the same 9
  movements; the measure is balanced accuracy. The WikiArt results are also given weighted by the movement shares of
  NGA.
- Model groups: image–text models (CLIP ViT-L/14, CLIP ViT-H/14, ConvNeXt-L CLIP, ConvNeXt-L CLIP 320, SigLIP2 224,
  SigLIP2 So400m/16) and the others (ResNet50, DINOv2, DINOv3, ConvNeXt-L IN-22k).
- Question: are the large differences of the image–text models as large on NGA as on WikiArt? A summary by group is
  given.
- An honest limitation: the open-access NGA images have also been on the internet for years and may be in the
  pretraining data as well. NGA therefore reduces but does not remove the memorisation concern. This goes into the
  Limitations section.

### Comment 8. Rebuilding the NGA replication with 9 movements

*What the reviewer says.* 83.3% of the 693 NGA paintings are in only two movements, but the prediction is made over 20
movements. Three of the ten models do not replicate the main result; in two CLIP models the MLP behaves like the linear
readout. The readouts should be restricted to the NGA movements, balanced accuracy should be the main measure, and the
replication should be described as "partial" in the abstract.

*Note.* The NGA analysis is rebuilt as a 9-movement problem. "Partially supported" is already in the abstract of the
current draft (Rev55).

- Primary: the removals and readouts are re-learned as 9-class problems with only the WikiArt paintings of these 9
  movements (the validation artists of kfold_01 are held out for validation, as in the NGA analysis of the paper) and
  applied to NGA. Evaluation: the 693 paintings by artists not in WikiArt, balanced accuracy.
- Secondary: all 1,223 NGA paintings; overall accuracy; the decisions of the 20-class readouts restricted to these 9
  movements.
- Removal settings and interactions are those of the NGA analysis of the paper; the five readouts are used.

### Comment 9. Perturbation analysis

*What the reviewer says.* The perturbation analysis cannot show information loss, because retrained readouts may learn
new information. The 16 × 16 shuffle is aligned with the patches of the five transformer models but not with the
others. There is no confidence interval for the "recovered share". Confidence intervals should be added, a shuffle
aligned with no model's patch size should be made, and moving the analysis to a separate paper should be considered;
the paper is 40 pages long and this section is loosely connected to the main question.

| Option | What is done | Consequence |
|---|---|---|
| A (proposed) | Sections 3.6, 4.6, 5.5 and Tables 9–12 are removed; the related sentences in the abstract, keywords, Conclusions and Limitations are updated; one sentence remains as future work. | The paper becomes about 4,000 words shorter, which also answers the "40 pages" criticism. No computing load. |
| B | The section stays. Artist-level bootstrap confidence intervals for the "recovered share" (no new extraction needed). A 9 × 9 shuffle aligned with no model's patches: at 224-pixel input the tile edge is about 24.9 pixels and does not coincide with patches of 14, 16 or 32 pixels. | New feature extraction from the perturbed images for 10 models (GPU cluster). The paper stays long. |

## 5. Pre-specified primary outcomes and interpretation rules

The following are the primary outcomes; all are given with the Nadeau–Bengio test over 60 folds and the Holm
correction:

1. For every readout, the differences artist 128 − matched PCA, artist 128 − matched MC-PCA and artist 128 − shuffled
   128.
2. For every readout, the movement LEACE effect.
3. I₁ and I₂ (with every control) and the two interactions of the 2 × 2 design (comment 3).
4. Artist LEACE − shuffled artist LEACE at the primary level (comment 2).

Interpretation rules (fixed before the results are seen):

- Main claim (entanglement): the numerical statements of the current draft (Rev55; for example, "not significantly
  smaller in any model and readout", "significantly larger in five models") are rebuilt with the Nadeau–Bengio results.
  If the numbers change, the text is written with the new numbers. The claim is kept at the same strength only if the
  primary tests support it; otherwise it is narrowed.
- MLP: if I₂ and the LEACE effect have the same direction for the 10-seed mean at the weight decay of the paper and for
  the weight decay selected on validation, the result is called "robust to the seed". If the MLP approaches the linear
  readout as the weight decay increases, this is written explicitly and the statements about the MLP are narrowed
  accordingly.
- 2 × 2 design: if the linearity effects are small and the loss-and-scaling effect (Δ_Ridge − Δ_LogReg) is large, the
  source of the difference between readouts is written as the loss and scaling, not linearity. In that case the title,
  abstract and conclusion sentences are revisited.
- Artist LEACE: if, at the primary level, the drop in movement accuracy is significantly larger than under the shuffled
  control, the paper states that "when artist information is erased linearly, movement information goes too"; this
  directly supports entanglement. Otherwise, the paper states that movement information can be linearly separated from
  artist information, and the claim is corrected accordingly.
- NGA: in the 9-movement analysis, with balanced accuracy, the numbers of models that do and do not replicate the main
  result are written; "partially" is kept or strengthened according to the results.

## 6. Timeline (estimated)

| Stage | Work | Duration |
|---|---|---|
| Scripts | interp20 (principal angles, MC-PCA 128), interp21 (artist LEACE), interp22 (new readouts, MLP seeds and weight decay, sweep), interp23 (new fold assignments), interp24 (9-movement NGA); trial with synthetic data; cluster package | 2–3 days |
| Preregistration | English plan, scripts and new fold file on GitHub (before the analyses) | Half a day |
| Cluster | Running | 2–4 days |
| Results | Presentation of results to the author, approval, paper text, figures and tables, English language pass | 3–4 days |
| Letter and submission | Responses to Reviewer 3 and the editor, English versions, line numbers, tracked-changes file | 2 days |

About 2–2.5 weeks in total, adjusted to the new deadline set by the editor.

## 7. Decisions (recorded after the plan was written)

The plan left five points to the author. They were decided on 11–12 December 2026:

1. Perturbation analysis (comment 9): option A. The analysis was removed from the paper; its scripts (interp06,
   interp07, interp09, interp10) and results remain available in release v1.3.0 of this repository.
2. Reference for the Nyström method: Williams and Seeger (2001) was added to the reference list.
3. Artist LEACE levels: at least 50 paintings (primary), at least 20 paintings (secondary), all artists: accepted.
4. MLP weight decays 10⁻⁵, 10⁻⁴, 10⁻³, 10⁻², 10⁻¹: accepted.
5. Preregistration: the author decided not to publish the plan and the scripts before the analyses, but to publish
   them together with the results just before the resubmission (see below).

## 8. Deviations from the plan

- **Timing of publication.** Sections 1, 4 (comment 5) and 6 foresaw publishing this plan, the scripts and the new fold
  file before the analyses. This was not done: the plan was written on 11 December 2026, the analyses were run on
  12–14 December 2026, and the plan, scripts, fold file and results are published together in release v1.4.0. The
  plan therefore cannot be verified as a preregistration by its publication date.
- **Kernel ridge sensitivity check (comment 3).** The planned check with 8,192 Nyström landmarks in one model was not
  run; all kernel-ridge results use 4,096 landmarks.
- **Interpolated values (comment 6).** Table 4 uses the actual variance-matched PCA removal, as planned (interp25).
  Instead of removing the interpolated values entirely, the primary comparisons of the first version, with the
  interpolated value, are kept in an appendix table of the paper (Table B2) for transparency.
- **Role of the two kinds of inference (Section 3).** The Nadeau–Bengio tests over 60 folds were run for all primary
  outcomes (interp23; Tables S23 and S24 of the Supplementary Materials). In the paper, the tables of the main text
  keep the artist-level paired cluster bootstrap, described as conditional on fixed test predictions, and the
  Nadeau–Bengio results are reported in the text (Section 4.4) and in Tables S23 and S24.
- **Added control (comment 2).** At the primary level, a second neutral control for artist LEACE was added
  (`aleace50_rand`: artist labels shuffled across all selected paintings; same rank, no movement structure).
- **Additional script.** The replacement of the interpolated value in Table 4 (comment 6) was implemented as a separate
  script, `interp25_table4.py`, which is not in the list of scripts in Section 6.
