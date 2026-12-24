# Published models: settings and tests, fixed before their results

RetinaHMF-Net is compared with four published models that were rebuilt in `models/published.py`: EyeMoSt+, IMDR, EDRL and FOCUS.
They were added on 2026-12-24, when the results of all other methods were known. The two parts below were written before any test
result of the four models was read. A first trial of FOCUS, which scored only the validation eyes of three folds, was made earlier
on the same day to see whether a rebuild is feasible.

## Settings (written 2026-12-24, before any test result of these models existed)

Common to all four (the FAIR protocol of the study)
- Same frozen stage-1 encoders and cached tokens, same adapter (LayerNorm + linear to 128 dims + position code), same slice attention for OCT volumes,
  same training patients and unpaired images (16 paired + 16 fundus + 16 OCT per step), 800 steps, AdamW, lr 3e-4, EMA, same label loss
  (partition loss on softmax, also on the answers from each single image of a pair), same temperature calibration and thresholds on the validation fold.
- Only the network after the adapters and the model's own auxiliary losses come from the published model, with its published weights.
- Label sets: "allowed classes" of a label; regression targets only where the label fixes the value; missing label -> no term.
- No label enters a forward pass whose answer is scored. Prototype choice = highest similarity, in training and at test time.
- OCT volumes: attention logits get log slice weights (-inf on absent slices); token averages are slice-weighted.
- Test-time randomness is off (distribution means instead of samples, fixed noise for sampled similarities).

EyeMoSt+ (Zou et al., Med Image Anal 2024): per modality and task NIG heads (gamma, delta, alpha, beta) -> Student's t; fusion of the two
  Student's t distributions (its Eq. for u_F, Sigma_F, v_F); probabilities softmax(u). Losses: NIG-NLL + 0.01 eta CE per modality, St-NLL on pairs,
  confidence ranking loss weight 10 summed over the batch; divided by lambda_F = 0.5 so that the study's label loss replaces its CE with weight 1.
  Two of these settings were wrong and were corrected before any result was read, see the second amendment below.
IMDR (Liu et al., AAAI 2025): class proxies (Gaussian, 750 samples, mean of the 150 most similar), product of experts with Gaussian prior,
  shared q/k/v projector, cross-attention of the fused sample plus self-attention per modality, CLUB mutual information (0.001), proxy loss (0.5 per modality),
  KL to N(0,1) 0.01, teacher (both images) and student (one image) trained together, feature and logit distillation (tau 2, weight 1).
EDRL (Wang et al., MICCAI 2025): essence points with MLP-predicted Gaussians (800 samples, top 100), matching loss 0.3 with 2K-1 negatives,
  KL 0.01, common/unique split of projected tokens guided by sampled essence points, cross-correlation loss 0.001, one network for complete and
  incomplete inputs, self-distillation MK-MMD (5 RBF kernels) + JS divergence, weight 1 each.
FOCUS (Zeng et al., AAAI 2027, in press, no code): shared/specific mappers, class token attention, orthogonality, CMD (order 5) alignment, synergy anchor
  (two ResNet-18 from scratch: stage 1 on unpaired images, then 800 joint steps from pixels on the same data; frozen), InfoNCE grounding (tau 0.1),
  class-wise routing over general, anchor and specific branches; lambdas 0.1 (not given in the paper).
  Also not given in the paper and chosen here, before any result: routing temperature 1.0, 4 attention heads, dropout 0.1; the mean token of an
  image as its foundation feature; mappers, fusion and router with two layers of 128 units and GELU; one attention layer without residual,
  normalisation or feed-forward part; tanh as the bound inside the CMD only; architecture, fusion and training of the anchor.
  Budget of the anchor in stage 1: ResNet-18 from random weights, 8000 (fundus) and 6000 (OCT) steps of 64 images, learning rate 5e-4. Its joint
  training uses the paired patients of the run and all unpaired training images. The paper describes no unpaired data, so this favours FOCUS.
  The study scores each single image of a pair, which replaces the random dropping of modalities in the paper. The three auxiliary losses use the
  answer from all images that are present. CMD and InfoNCE see the common batch of 16 pairs and 32 unpaired eyes, not 256 patients.

## Statistical plan (written 2026-12-24, 17:20, before any test result of these models was seen)

Runs: `published_eyemost`, `published_imdr`, `published_edrl`, `published_focus` with all paired training patients, and the same with
the pairs of a tenth of the paired training patients (`_10`, 13 patients). 5 folds x 3 seeds each, 120 runs.

Primary metrics as in the whole study: QWK for DR, AUROC for DME; patient bootstrap, mean over seeds; Holm inside each family and task.

New families (code: `PUBLISHED_PAIRS` in experiments/analyse.py), four comparisons each:
1. "published models": RetinaHMF-Net against each published model, all pairs, both images.
2. "published models, few pairs": the same with a tenth of the paired patients.
3. "published models against concatenation": plain concatenation against each published model, all pairs.
4. "published models, <condition>" for missing_oct, missing_fundus, degraded_both_seen, degraded_both_unseen: RetinaHMF-Net against each.

All families are separate from the earlier ones, so the p-values that the paper already reports do not change. The paper says that
these comparisons were added after all other results were known.

Rules: no setting is tuned on test eyes. Every result is reported, also when a published model is better. A defect found after the runs
is corrected only if it departs from the written specification or is a plain bug, and then all runs of that model are repeated.

### Amendment, 2026-12-24, 17:38

An independent check of this plan and of the code asked for the following additions. Nobody had read a test result of the published
models when they were made.

- Family 1, "published models", is the main comparison. All other families are exploratory.
- One more family, "published models against one image": the photograph alone (DR) and OCT alone (DME), the better image of each task
  in the earlier results, against each published model.
- As a check, family 1 is also corrected together with the 14 earlier comparisons of RetinaHMF-Net with other fusion methods (`p_joint`).
- The tests start only when all four models have all seeds, because the correction counts all four.
- The tables show the standard deviation over the seeds. The runs with a tenth of the pairs enter the table with other decisions of
  the analysis (`CHOICES`), without p-values.

### Second amendment, 2026-12-24, 18:50: EyeMoSt+ corrected, all of its runs repeated

An independent check of the code against the paper found two errors in the settings of EyeMoSt+ written above. Nobody had read a
test result of the published models when they were corrected. The first 30 runs of this model were set aside unread.

- The model had one Student's t distribution for each of the five fine classes, and NPDR is the sum of three of them. Its likelihoods
  pull the locations to 0 and 1, and with such locations the sum of three classes always beats a single one. Even a perfectly trained
  model would have called every eye NPDR.
- With coarse labels most targets were unknown, and nearly all known ones were 0. For DME, the likelihood of the photograph and of the
  fused answer never saw a target of 1, so the degrees of freedom could not measure confidence.
- Correction: one distribution for each reported class, three for DR and two for DME, as in the paper. Every label then gives the
  targets of all classes. The label loss scores the same classes (`train.partitions: decision`), because the cuts between finer grades
  have no meaning for a model without them. The model therefore learns nothing from the finer DR grades of the unpaired images.
- The own terms of the model weighed about four times too much against the cross-entropy of the fused answer, because this answer gets
  only a part of the label loss. They are now scaled in every step by the share of the pairs in the labelled eyes, which restores the
  published ratio.
- The ranking loss keeps its published weight of 10. On the toy data of the check, its gradient was at least ten times as large as
  that of the cross-entropy, with the loss of the paper as well. One more set of 15 runs, `check_eyemost_no_ranking`, leaves it out,
  so that a weak result cannot be put down to this loss unnoticed. It is reported without a test and does not enter any family.

Adaptations that stay: an eye with one image gets the distribution of this image, while the paper sets the missing input to zero and
still fuses. Where the released code differs from the equations of the paper, the equations were followed. All methods are judged by
their class probabilities, so the uncertainty that the paper derives from the fused scale is not scored. Before the calibration these
probabilities are close to each other by construction, because the locations lie near 0 and 1.
