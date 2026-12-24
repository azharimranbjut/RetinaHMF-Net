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
- Only the network after the adapters and the model's own auxiliary losses come from the published model, with the weights of its paper
  or, where the paper states none, of its released code.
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
  Some of these settings were corrected before any result was read, see the third amendment below.
EDRL (Wang et al., MICCAI 2025): essence points with MLP-predicted Gaussians (800 samples, top 100), matching loss 0.3 with 2K-1 negatives,
  KL 0.01, common/unique split of projected tokens guided by sampled essence points, cross-correlation loss 0.001, one network for complete and
  incomplete inputs, self-distillation MK-MMD (5 RBF kernels) + JS divergence, weight 1 each.
  Some of these settings were corrected before any result was read, see the third amendment below.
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

### Third amendment, 2026-12-24, 19:30: IMDR and EDRL corrected, all of their runs repeated

The check of IMDR and EDRL against their papers and released code found the errors below. Nobody had read a test result of the published
models when they were corrected. The first 30 runs of each model were set aside unread.

EDRL
- The self-distillation could not work. With both images the common feature was a sum of two parts, with one image it was a single part,
  and the unique feature of the missing image was zero. The answer from both images was a fixed target, and the unique features were not
  normalized. The two features could therefore never meet. On toy data the discrepancy stayed near its maximum, the features grew without
  limit, and the answers from OCT alone were lost.
- Correction, after the released code: both branches always answer, and the branch of a missing image reads one empty token with its
  learned points. The unique features are normalized over the batch without learned parameters, with statistics of their own for both
  images, the photograph alone and OCT alone. The gradient of the self-distillation reaches both answers and the widths of the kernels.
- The sampled points went straight into the unique branches. The paper has an MLP in between (its Fig. 2), which was added.
- The KL term was summed over the 128 dimensions and averaged over the classes. The paper does not mention this term. The released code
  has it with the weight 0.01, but it sums over the classes and averages over the dimensions, which is 25.6 times less. It is now the same.
- The joint distribution could combine the points of two different classes. Both images now choose one class together, the one with the
  highest sum of the two similarities.

IMDR
- The temperature of the distillation was 2, the value in the released code. The paper tests 2.5 to 5.5 and finds 4 best (its Fig. 6b),
  so it is now 4.
- The loss on the relation between the classes was a mean over the classes. It is now their sum, as in Eq. 2 of the paper.
- The KL term had the same error as in EDRL and was 51.2 times too large. The paper does not mention it, so it now follows the released code.
- The fused sample was only the query of the cross-attention. In Fig. 2b of the paper it is also among the keys and values. It now enters
  there with the same weight as each image.
- With one image, the feature of the missing image was a constant zero in the student, so the distillation could not reach this third of
  the feature. A small network of the student now predicts it from the shared feature and the image that is there.

Both
- Their own losses weighed about four times too much against the cross-entropy, for the same reason as in EyeMoSt+. They now have the
  same scale: the weight that the answers from both images have in the label loss of the batch, on average 0.24 for DR and 0.23 for DME.
  The weights of FOCUS are not published. Its value of 0.1 refers to the label loss as a whole and stays.

Adaptations that stay
- IMDR: the network for the missing image (two layers of 128 units) and the equal starting weight of the fused sample and each image are
  choices made here. The released code differs from the equations of the paper, for example in the distillation, and then the equations
  were followed. The student has the network of the teacher with its own proxies and their loss, which is scaled like that of the
  teacher. The paper shows only encoders, a feature and a classifier, but the encoders are frozen here. Teacher and student start
  together, while the paper trains the teacher first. The teacher learns from the paired eyes only, as in the paper, so the unpaired
  images reach only the student and the adapters. The paper also teaches its student with degraded images. Here every eye with two images
  is answered by the teacher, which sees degraded images through the augmentation that all methods share. The numbers of points (750 and
  150) and the weights of the proxies, the KL term and the mutual information come from the released code. In this code, 0.001 is the
  weight of the likelihood of the estimator and not of the bound.
- EDRL: the paper states no weights. Those of the matching loss, the KL term, the correlation loss and the discrepancy and the numbers of
  points (800 and 100) come from the released code. The Jensen-Shannon divergence is switched off there, and its weight of 1 is a choice
  made here. The negatives are all other points of both modalities, 2K - 1 for an exact label as in Eq. 1, and the point of the same class
  in the other modality is one of them. The released code uses only the other classes of the same modality and an exponential instead of the
  linear form of Eq. 1. Half of the features are common, as in the released code. In the paper, shares of 0.3 to 0.7 change the accuracy for
  DR by 2.6 points, with 0.6 as the best. The joint point is sampled in training, as the text of the paper says, while the released code uses
  the mean. The correlation loss covers 128 dimensions and centres the features. The unique features of an answer from one image are
  normalized over the paired and the unpaired eyes of the batch together.

### Note, 2026-12-24, 20:03: some test scores of FOCUS seen early

At 20:02 a log that was not filtered properly showed the test scores of 13 finished FOCUS runs (5 with all pairs, 8 with 13 paired
patients). Two of its 30 runs and the last part of the review were still open, so this broke the rule not to read results before the end.
The settings of FOCUS were fixed before its first run and have not been changed since. No score of EyeMoSt+, IMDR or EDRL had been seen,
and all corrections described above were made before 20:02.

### Corrections of this description, 2026-12-24, 20:30 (no change of a setting or of the code)

- FOCUS: only its InfoNCE loss sees all 48 eyes of a batch. CMD compares the 16 pairs, like the losses of IMDR and EDRL that compare eyes.
- EDRL: for the joint point, the released code draws nothing and adds the variance to the mean.
- IMDR: the loss that teaches the two estimators of the mutual information is not scaled, and it needs no scale, because it reaches only
  these estimators. The weight of the bound, 0.001, has no published source: the paper leaves it open, and in the released code this
  number belongs to the loss of the estimators.
- EyeMoSt+: delta and alpha are at most 20 and beta is at least 0.2, the defaults of the released training script. Its own losses are also
  divided by 0.5, the published weight of the cross-entropy of its fused answer.
