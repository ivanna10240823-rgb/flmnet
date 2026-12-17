# Test evaluations during the project

This file lists when the test splits were evaluated, so that the results in the paper can be read against the course of the work (Supplement S2 and S6). Model selection always used the validation split. Every evaluation from which a reported number comes was made through `scripts/reveal_test.py` on a roster of checkpoints committed beforehand; the earlier Criteo evaluations under the categorical preparation (first two rows below) predate that tool. The method changed after the earlier evaluations listed below, and the paper reports the final evaluation of each benchmark.

## Timeline (2026, UTC dates of the evaluation receipts)

| Date | Benchmark | What was evaluated |
|---|---|---|
| before Sep 17 | Criteo | Baselines and earlier towers under an earlier preparation of the data that treated all 39 fields as categorical (same rows and split as `criteo_x1`). |
| Sep 17 | Criteo | Earlier preparation as above: FLMNet-CF with the intra-tower penalty alone and the baselines. |
| Sep 21 | Criteo (`criteo_x1`) | FLMNet-CF with the intra-tower penalty alone and the baselines. CETN, CL4CTR and RFM were evaluated and later removed from the comparison (Supplement S6). |
| Sep 25, Oct 1 | KKBox | FLMNet-CF with the intra-tower penalty alone and the baselines, in two batches plus one re-run seed. |
| Sep 26 | Avazu, released split | FLMNet-CF with the intra-tower penalty alone and the baselines. The positive-rate gap between the released validation and test splits motivated the re-split (Supplement S2). |
| Sep 27 | Frappe | FLMNet-CF with the intra-tower penalty alone and the baselines. |
| Sep 29 | Avazu, re-split | FLMNet-CF with the intra-tower penalty alone, FLMNet-KD and the 17 retrained baselines. |
| Sep 29 | ML-1M | FLMNet-CF with the intra-tower penalty alone, FLMNet-KD students and the baselines. |
| Dec 14 | all five, and Avazu released split | **Final evaluation**: FLMNet-CF with the intra-tower and linearized field-level penalties, and FLMNet-KD built from these towers. These are the numbers in the main tables. |

Some September evaluations also included FLMNet-KD students distilled from those earlier towers.

## What changed after the earlier evaluations

- The linearized field-level variance and the re-tuned rates (`rho`, `rho_f`) were introduced after the September evaluations and selected on the validation split alone.
- Also after the September evaluations and on the validation split alone: `kappa` was scanned again where needed (the selected values did not change), the FLMNet-KD teachers were changed to cyclic windows of seeds on Criteo, Avazu, KKBox and ML-1M, the FLMNet-KD learning rate was re-selected on Avazu and ML-1M, and the epoch cap was changed on Frappe and ML-1M (Supplement S3).
- The baselines were not re-evaluated in December. Their test numbers come from the September evaluations, and the opponent and decision rule of each seed-wise judgement (Supplement Table S8) are the ones fixed before the September evaluation of that benchmark.
- On the Avazu re-split, the training recipe was searched on the new validation split before Sep 29. The tower depth and width (`L=3`, `M=5`) were carried over from the released split and checked on the new validation split after the final evaluation. `L=3`, `M=5` remained the best, so neither the configuration nor the test results changed (Supplement S2).
