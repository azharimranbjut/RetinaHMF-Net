# Does the better start explain the advantage with few pairs? Plan, fixed before the results

Written on 2026-12-25, before any of the runs below was started. All other results of the study were known at that time.

## Question

With 13 paired patients, RetinaHMF-Net is better for both diseases than a conventional network that starts from ImageNet weights and
learns end to end from these patients alone. RetinaHMF-Net has two advantages in this comparison: its encoders were trained on the
unpaired images in stage 1, and it sees unpaired images again in stage 3. So far, no conventional network started from these encoders.

## Runs (`STARTS` in experiments/run_experiments.py, group "start")

The conventional network stays as it was: concatenation of both encoders, answer from both images only, the paired patients alone,
800 steps of 16 eyes, the same patients for every method. It now starts from the encoders of stage 1, in three versions.

| Name | Encoders | What differs from the network from ImageNet weights |
|---|---|---|
| `start_retinal` | trained further, learning rate 1e-4 | the start only |
| `start_retinal_small_rate` | trained further, learning rate 1e-5 | the start and a smaller rate, as is usual for encoders that are already trained |
| `start_retinal_frozen` | not changed | the start, and the encoders stay as they are, as in all fusion runs |

Shares of the paired training patients: 10 % (13 patients) and 25 % (32 patients). At these two shares, the network from ImageNet weights was
significantly worse than RetinaHMF-Net in at least one task. With 64 or more patients there was no significant difference that a better
start could explain. 5 folds x 3 seeds each, 90 runs. No setting is changed after the first result, and all results are reported.

## Tests

Primary metrics as in the whole study: QWK for DR, AUROC for DME; primary eyes, patient bootstrap, mean over seeds, Holm inside each
family and task. Two new families, so that no earlier p-value changes:

1. "start from the retinal encoders": RetinaHMF-Net against each of the three versions, both shares (6 comparisons per task).
2. "effect of the start": `start_retinal` against the network from ImageNet weights, both shares (2 comparisons per task).

## What the paper will say

- RetinaHMF-Net keeps its advantage for a task with 13 patients only if it is significantly better than all three versions.
- If it is not significantly better than one of them, the paper says that the encoders trained on unpaired images can explain the
  advantage for this task, and it limits the claim to the network from ImageNet weights.
- The abstract, highlights, conclusion and cover letter follow the same rule.

## Outcome (added on 2026-12-25, after all 90 runs; the text above was not changed)

- No setting was changed, and all runs are reported (table 13f).
- RetinaHMF-Net is not significantly better than any of the three versions, neither for DR nor for DME, with 13 or 32 patients.
- `start_retinal` is significantly better than the network from ImageNet weights, for both diseases and at both shares.
- By the rule above, the paper therefore says that the encoders trained on unpaired images can explain the advantage with few pairs, for
  both diseases, and it limits this advantage to end-to-end training from ImageNet weights.
