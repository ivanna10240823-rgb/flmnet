# Online Supplement to “FLMNet: Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR Prediction”

Yifan Wang and Yifei Du

> Markdown rendering of `flmnet-supplement.pdf`, which is the reference version. Section, table, figure and equation numbers without the prefix S refer to the main paper.

This supplement gives the experimental details behind the main paper: the structure of FLMNet-CF on each benchmark (Section S1), the re-split of Avazu (Section S2), the training settings (Section S3), the baseline configurations (Section S4), the gaps between our reproductions and published values (Section S5), and the protocol for evaluating on test (Section S6). Equations, figures, tables and sections without the prefix S refer to the main paper. The anonymized code package is provided alongside this submission (the public repository URL will be restored upon acceptance).

## S1 Architecture and Penalty

Table S1 lists the structure and masking rates of FLMNet-CF on each benchmark. The tower width is $`h=Cd`$, fixed by the number of fields $`C`$ and the embedding dimension $`d`$; $`L`$ is the number of layers and $`M`$ the number of gate units per tower coordinate (Section 4 of the main paper). Each benchmark uses the sum of the truncated intra-tower variance and the linearized field-level variance (24) with intra-tower rate $`\rho`$, field variance parameter $`\rho_f`$, and penalty coefficient $`\kappa`$ in the table, together with field-local gates with recalibration at the first $`D^{\mathrm{fg}}=2`$ layers and ReLU gate units. Validation-selected $`\rho_f`$ is $`0.30`$ on Criteo ($`C{=}39`$), $`0.10`$ on Avazu ($`C{=}22`$), $`0.05`$ on Frappe ($`C{=}10`$), and $`0.02`$ on KKBox ($`C{=}13, d{=}128`$) and ML-1M ($`C{=}7`$). The embedding tables are initialized from a zero-mean normal distribution with the standard deviation in the table. On Criteo, the gate structure and $`\kappa`$ were chosen on the validation split under the earlier pipeline described in Section S6, and $`(\rho, \rho_f)`$ were chosen on the validation split of each benchmark before test evaluation.

**Table S1.** Structure and masking rates of FLMNet-CF on each benchmark. Parameter counts are for the tower and for the embedding tables, in millions.

| Benchmark | $`d`$ | $`C`$ | $`h`$ | $`L`$ | $`M`$ | $`\kappa`$ | $`\rho`$ | $`\rho_f`$ | Emb. init std | Params (M) Tower | Params (M) Emb. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Criteo | 10 | 39 | 390 | 4 | 5 | 2 | 0.03 | 0.30 | $`10^{-4}`$ | 3.14 | 20.86 |
| Avazu | 10 | 22 | 220 | 3 | 5 | 0.25 | 0.05 | 0.10 | $`10^{-4}`$ | 0.77 | 12.99 |
| KKBox | 128 | 13 | 1664 | 2 | 5 | 3 | 0.10 | 0.02 | 0.6 | 29.84 | 11.74 |
| Frappe | 10 | 10 | 100 | 2 | 13 | 1 | 0.10 | 0.05 | $`10^{-4}`$ | 0.29 | 0.05 |
| ML-1M | 16 | 7 | 112 | 2 | 13 | 1 | 0.10 | 0.02 | $`10^{-4}`$ | 0.38 | 0.16 |

### Component ablations on Criteo.

To isolate the architectural choices of FLMNet (Section 4 of the main paper), we summarize the component ablations carried out on the Criteo validation split under the FuxiCTR stopping rule (before adopting the cosine-and-EMA schedule of Table S3; absolute AUCs are therefore not directly comparable with Table 5 of the main paper).

- *Field recalibration.* Adding field recalibration ($`D^{\mathrm{fg}}=2`$, two coordinate groups, $`+6{,}162`$ tower parameters) to the unrecalibrated field-local tower at $`\kappa=2`$ raises validation AUC from $`0.81467`$ to $`0.81484`$ over six seeds (110000–110005), a paired gain of $`+1.72\times10^{-4}`$ ($`5.86`$ times the paired floor of $`2.94\times10^{-5}`$), positive on all four held-out seeds (110002–110005, mean $`+1.87\times10^{-4}`$). A seven-cell scan over coordinate groups and recalibration depth on two seeds gives positive mean gains in every cell ($`+0.58`$ to $`+1.43\times10^{-4}`$), with differences across cells within two-seed variation.

- *Dense mixer $`U_l`$.* Factorizing the mixer $`U_l`$ into low-rank matrices at ranks $`32`$, $`64`$, $`128`$, and $`192`$ (Criteo, $`\kappa=2`$, two seeds; single seed at rank $`192`$) lowers validation AUC from $`0.81475`$ (dense) to $`0.81322`$, $`0.81390`$, $`0.81450`$, and $`0.81453`$, respectively.

- *Gate body and activation.* On two seeds at $`\kappa=2`$, replacing the single-layer ReLU gate with a two-layer MLP ($`-4.49\times10^{-4}`$), an information-gating block ($`-1.53\times10^{-4}`$), or a quadratic gate ($`-3.5\times10^{-3}`$) lowers validation AUC, as does replacing ReLU with softplus ($`-0.90`$ to $`-1.98\times10^{-4}`$ across $`\beta\in\{8,16,32\}`$), SiLU ($`-3.65\times10^{-4}`$), or LeakyReLU ($`-2.44\times10^{-4}`$).

## S2 Avazu Re-split

The BARS documentation of Avazu describes a random 7:1:2 split, but the released validation and test splits behave like time blocks. Their positive rates are 0.1679 and 0.1525, against 0.1750 in the training split, and the gap between the two is about 69 standard errors. Comparing models on such a test split confounds model quality with the shift between the two days. We therefore keep the training split of 28,300,276 rows unchanged and pool the released validation split (4,042,897 rows) and test split (8,085,794 rows) into 12,128,691 rows. A random permutation with the fixed seed 20260929 assigns the first 4,042,897 rows to the new validation split and the remaining 8,085,794 rows to the new test split. The new splits have positive rates 0.157599 and 0.157625, and the two-proportion test for their difference gives $`z=-0.12`$. The training split is untouched, so the vocabularies, the number of steps per epoch and the schedule budgets carry over from the original split. The new validation and test splits still differ from the training split in positive rate by about 0.0174. This extrapolation in time is a property of the released training split and is kept by design.

The re-split reuses rows that had been read before. One third of the new test split (2,695,266 rows) comes from the released validation split and the other two thirds (5,390,528 rows) from the released test split, on which the selected checkpoints had been evaluated once; the re-split was adopted after that evaluation (Table S2). The released validation split had served model selection for every model in the comparison: the baselines use the BARS configurations tuned on it (Supplement S4), and our tower was configured on it. Every model is therefore retrained with early stopping and checkpoint selection on the new validation split. The training recipe of our tower (peak learning rate, weight decay and batch size; 15 settings, two seeds each) was searched again on the new validation split before the new test split was first read, and the setting selected on the released split came within $`2.5\times10^{-5}`$ AUC of the best. The penalty coefficient and the two variance parameters ($`\kappa`$, $`\rho`$, $`\rho_f`$; 13 settings) were selected on the new validation split after that first reading, together with the field-level term itself (Section S6), and the best setting is the one reported. The tower depth and width were carried over from the released split; after the final reveal we checked them on the new validation split ($`L\in\{2,3,4\}`$, $`M\in\{5,8\}`$; two seeds each), where $`L=3, M=5`$ remained the best and every alternative was lower by $`1.5\times10^{-4}`$ to $`6.9\times10^{-4}`$, so neither the configuration nor the reported test results changed. On the released split, FLMNet-CF and FinalNet are level (Table S2). On the new validation split, the lead of FLMNet-CF over FinalNet ($`1.1\times10^{-3}`$ AUC) is larger on the rows from the released validation split ($`3.6\times10^{-3}`$, six of six seeds) than on the rows from the released test split, where the two are level ($`-0.2\times10^{-3}`$, two of six).

**Table S2.** Test results on the released Avazu split. Entries are means over the seeds in the last column; standard deviations of test AUC are over the same seeds.

| Model | Logloss | AUC | AUC s.d. | Seeds |
|---|---|---|---|---|
| LR | 0.3736 | 0.7514 | $`1.5\times10^{-4}`$ | 3 |
| FM | 0.3683 | 0.7602 | $`5.8\times10^{-4}`$ | 3 |
| DNN | 0.3677 | 0.7629 | $`4.3\times10^{-4}`$ | 3 |
| IPNN | 0.3680 | 0.7618 | $`1.9\times10^{-4}`$ | 3 |
| DeepFM | 0.3679 | 0.7625 | $`1.8\times10^{-3}`$ | 3 |
| xDeepFM | 0.3673 | 0.7639 | $`2.0\times10^{-4}`$ | 3 |
| AutoInt+ | 0.3675 | 0.7640 | $`4.3\times10^{-4}`$ | 3 |
| AFN+ | 0.3675 | 0.7642 | $`6.2\times10^{-4}`$ | 3 |
| DCNv2 | 0.3684 | 0.7624 | $`5.7\times10^{-4}`$ | 3 |
| EDCN | 0.3676 | 0.7634 | $`1.4\times10^{-3}`$ | 6 |
| MaskNet | 0.3692 | 0.7604 | $`1.6\times10^{-4}`$ | 3 |
| FinalMLP | 0.3658 | 0.7660 | $`7.0\times10^{-4}`$ | 6 |
| EulerNet | 0.3676 | 0.7633 | $`5.1\times10^{-4}`$ | 3 |
| FinalNet (2-block) | 0.3658 | 0.7664 | $`3.6\times10^{-4}`$ | 6 |
| QNN-$`\alpha`$ (one head) | 0.3698 | 0.7611 | $`2.0\times10^{-3}`$ | 6 |
| QNN-$`\alpha`$ (two heads) | 0.3687 | 0.7610 | $`1.4\times10^{-3}`$ | 6 |
| ECN | 0.3688 | 0.7602 | $`7.6\times10^{-4}`$ | 6 |
| FLMNet-CF (ours) | 0.3654 | 0.7665 | $`2.7\times10^{-4}`$ | 6 |
| FLMNet-KD (ours) | 0.3654 | 0.7663 | $`2.1\times10^{-4}`$ | 3 |

## S3 Training

### Per-benchmark training settings.

Table S3 lists the settings of FLMNet-CF on each benchmark. Every FLMNet-CF run uses Adam, gradient clipping at 10, single precision, and weight decay on the embedding tables only, and the final weights are the exponential moving average (EMA) of the training weights. Where a schedule is given, the learning rate follows a cosine decay from its peak value to $`10^{-5}`$. On every benchmark the checkpoint of the best validation epoch is kept as the final model. On Criteo and Avazu the cosine schedule has a fixed epoch budget together with early stopping on validation AUC (patience 2). KKBox holds the peak rate for 22 epochs and decays it over the remaining 8, without early stopping. Frappe and ML-1M keep the stopping rule of FuxiCTR, which multiplies the learning rate by 0.1 (floor $`10^{-6}`$) after every epoch without validation improvement and stops after two consecutive such epochs; we keep this original FuxiCTR rule on these two benchmarks, and the learning rate in Table S3 is then the initial value. Batch size, peak learning rate, weight decay and the averaging horizon were chosen on the validation split of each benchmark.

**Table S3.** Training settings of FLMNet-CF. The EMA decay $`\beta`$ is applied per optimizer step. On KKBox, Frappe and ML-1M it corresponds to a horizon of 2.5, 10 and 3 epochs, respectively. The FuxiCTR rule is described in the text.

| Benchmark | Batch size | Peak LR | Emb. weight decay | EMA $`\beta`$ | LR schedule and stopping rule |
|---|---|---|---|---|---|
| Criteo | 4096 | $`10^{-3}`$ | $`10^{-5}`$ | 0.9999 | Cosine over 40 epochs, early stopping (patience 2) |
| Avazu | 4096 | $`5\times10^{-4}`$ | $`2.5\times10^{-3}`$ | 0.9999 | Cosine over 20 epochs, early stopping (patience 2) |
| KKBox | 10000 | $`10^{-3}`$ | $`3\times10^{-4}`$ | 0.9993178 | Constant for 22 epochs, cosine over the last 8 of 30, no early stopping |
| Frappe | 1024 | $`8\times10^{-3}`$ | $`10^{-3}`$ | 0.99949088 | FuxiCTR rule (max 100 epochs) |
| ML-1M | 1024 | $`2\times10^{-3}`$ | $`5\times10^{-4}`$ | 0.99942330 | FuxiCTR rule (max 100 epochs) |

### Timing experiment.

The runs of Figure 7 of the main paper use the Criteo settings of Table S3 except for the schedule: the learning rate is held at $`5\times10^{-4}`$, half the peak rate, for 47 epochs and lowered to $`4.9\times10^{-4}`$ in the last of 48 epochs, without early stopping. Every run reaches its validation peak no later than epoch 39, so this final step does not affect the results. Without the penalty, validation AUC peaks at epochs 9, 9 and 10 in the three seeds (median 9, matching the dashed line in Figure 7a); with the combined penalty ($`\rho=0.03, \rho_f=0.30`$) on throughout, at epochs 30, 29 and 30.

### Cross-seed distillation.

Every FLMNet-KD student starts from the final EMA weights of one FLMNet-CF tower and regresses a fixed teacher, the arithmetic mean of the logits of $`K=3`$ FLMNet-CF towers that include its starting tower, computed once before the student is trained (Eq. (16) of the main paper). The student sees no label and no penalty, uses a fresh Adam optimizer at a learning rate of $`10^{-4}`$ with the batch size and embedding weight decay of FLMNet-CF on the same benchmark, and stops under the FuxiCTR rule on validation AUC, with at most 60 epochs after it starts; it is evaluated with its raw weights. On Criteo, each of six students, one per seed 110000–110005, has its own teacher, which pools its starting tower with two of the other five towers drawn at random once and then fixed. On the other benchmarks, three students start from three towers and their teachers pool those same three: seeds 110000–110002 on Avazu and KKBox, 110008–110010 on Frappe, and 110002–110004 on ML-1M. The learning rate of $`10^{-4}`$ was fixed before any student was trained and was not tuned. The two label continuations of Section 5.5 of the main paper start from the tower with seed 110000 with the same optimizer, initial learning rate and decay rule, but run for 40 epochs without early stopping so that their paths can be followed beyond the point where validation AUC stops improving.

### Seed counts and shared members.

Table S4 collects the numbers of random seeds stated in the captions of Tables 3 and 4 of the main paper. The main competitors are EDCN, FinalMLP, FinalNet, QNN-$`\alpha`$ and ECN. On ML-1M, eight FLMNet-CF seeds are reported. The students of FLMNet-KD on each benchmark distil from teachers built on overlapping sets of FLMNet-CF towers, so they are not independent repetitions, and the counts for FLMNet-KD in Table S4 should be read in that sense. On ML-1M, for example, the three students share a single teacher ensemble.

**Table S4.** Number of random seeds behind each entry of Tables 3 and 4 of the main paper. FLMNet-KD students on a benchmark are built on overlapping sets of FLMNet-CF towers and are not independent.

| Benchmark | Main competitors | FLMNet-CF | FLMNet-KD | Remaining baselines |
|---|---|---|---|---|
| Criteo | 6 | 6 | 6 | 3 |
| Avazu | 6 | 6 | 3 | 3 |
| KKBox | 6 | 6 | 3 | 3 |
| Frappe | 6 | 6 | 3 | 3 |
| ML-1M | 6 | 8 | 3 | 3 |

## S4 Baselines

### Baseline configurations.

Each baseline is trained with the best configuration recorded publicly for it: the BARS configuration where BARS lists the model on that benchmark, and otherwise the authors’ released log or the configuration of the same model on another benchmark. Stopping follows each original configuration, model by model, and apart from the choices marked in Table S5 as made on validation, all on Criteo and KKBox, the baselines are not retuned on our validation splits. Across models we align only quantities set per benchmark. The embedding dimension is 10 on Criteo, Avazu and Frappe, 128 on KKBox (16 for EulerNet) and 16 on ML-1M; where the original configuration of a model used another value, only the affected keys were changed. Table S5 summarizes where each configuration comes from and what we changed; the checks on Criteo and a change to sequence pooling follow it. On the re-split Avazu, the original configurations of all seventeen baselines are retrained on the new training and validation splits, 69 runs in total.

**Table S5.** Sources of the baseline configurations and our changes to them. “Validation” marks a choice made on our validation split.

| Benchmark | Model | Configuration and changes |
|---|---|---|
| All | EDCN | Regulation module always on, because the FuxiCTR version we use has no switch; its BARS configurations turn it off on Avazu and ML-1M |
| Criteo | EulerNet | Dimension 16 $`\to`$ 10; batch size 10000 $`\to`$ 4096 and interaction shape $`[52]`$ instead of $`[39,39]`$ (validation; Section S6) |
| Criteo | QNN-$`\alpha`$, one and two heads | Batch size 10000 of the authors' log $`\to`$ 4096, the standard batch size of BARS (validation: AUC 0.81480 against 0.81450 with one head, seed 110000) |
| Criteo | FinalMLP | `fs1_context` and `fs2_context` cleared (validation; Section S6), a change made for the earlier Criteo pipeline (see below) |
| Criteo, Avazu, Frappe | QNN-$`\alpha`$, two heads | The authors' one-head configuration with the number of heads changed |
| Avazu, Frappe | ECN | Its Criteo configuration; batch size 8192 $`\to`$ 4096 |
| Avazu | QNN-$`\alpha`$ | The authors' Criteo configuration |
| KKBox | EDCN, FinalNet, MaskNet, DCNv2, FinalMLP | No BARS configuration: the Criteo configuration with the batch size, embedding dimension, embedding regularization and monitor of the KKBox protocol |
| KKBox | EulerNet | The KKBox template of the CETN repository, kept at its embedding dimension of 16; at 128 its logits saturated after the first optimizer step |
| KKBox | DCNv2, EulerNet, FinalMLP | Single-seed grids (seed 110000; 15, 15 and 6 cells), best cell kept and seeds added (validation) |
| KKBox | ECN | Without `layer_norm`, four cross layers (validation) |
| ML-1M | ECN | The authors' KKBox log at dimension 16 and batch size 4096, not the configuration selected on KKBox |
| ML-1M | EulerNet | The CETN KKBox template at batch size 4096, not the configuration selected on KKBox |
| ML-1M | QNN-$`\alpha`$ | The authors' ML-1M log with the number of heads changed |
| ML-1M | Other baselines | BARS `movielenslatest_x1` configurations, already at batch size 4096, so their only per-benchmark change is the embedding dimension, from 10 to 16 |

### Checks on Criteo.

The QNN authors’ Criteo configuration uses embedding dimension 16, and the interaction layers of QNN-$`\alpha`$ grow roughly with the square of the dimension: at $`d=16`$ its parameters outside the embedding tables rise from 3.05M to 7.80M. In a single-seed check on the Criteo validation split (seed 110000), QNN-$`\alpha`$ with one head reaches an AUC of 0.81555 at $`d=16`$, against 0.81480 at $`d=10`$, while FLMNet-CF reaches 0.81627 at $`d=10`$ with the same seed. The dimension shared by all models on this benchmark thus lowers QNN-$`\alpha`$, but in this check restoring it does not close the gap to our tower. FinalNet in its 2-block configuration has 0.80M parameters outside the embedding tables, about a quarter of ours. We widened both of its blocks from $`[400,400]`$ to $`[1024,1024]`$ units and kept every other key, which raises this count to 3.31M (24.2M in total). Over three seeds (110000 to 110002) its mean validation AUC on Criteo is 0.81488, against 0.81478 over six seeds at the original width and 0.81629 over six seeds for FLMNet-CF, which is higher on each of the three shared seeds by $`1.37`$ to $`1.44\times10^{-3}`$. These runs did not use the test split. FinalMLP’s two context fields were cleared for the earlier Criteo pipeline, in which these fields were categorical. We kept this change in the tables, whose FinalMLP checkpoints had already been revealed, and afterwards ran the BARS configuration under the `x1` preparation over the same six seeds without reading the test split. It reaches a mean validation AUC of 0.81440 against 0.81414, higher by $`2.6\times10^{-4}`$ on average and on every seed, and FinalMLP keeps its validation rank.

### Sequence pooling.

On KKBox and ML-1M, which have sequence fields in FuxiCTR, we changed its average pooling to detect padding from the token ids, because the original test on embedding values treated a real token as padding and gave MaskNet a non-finite loss on KKBox. Of the 66 KKBox baseline runs that use this pooling, 14 were trained before the change; re-evaluating them with it leaves their validation AUC unchanged.

### The QNN authors’ configuration on ML-1M.

Tables 3 and 4 of the main paper report QNN-$`\alpha`$ with one and with two heads on every benchmark. For ML-1M the QNN authors also release a training log of the configuration they selected, which uses four heads. We retrained that configuration over six seeds with every hyper-parameter copied from the log; it is the strongest baseline we trained on this benchmark, and we report it here only because the main tables have no room for a row that exists on a single benchmark. It reaches a test Logloss of 0.3028 and a test AUC of 0.9058. Over the six seeds it shares with FLMNet-CF, FLMNet-CF is higher in AUC by $`2.7\times10^{-3}`$ on average and on every seed, by no less than $`1.3\times10^{-3}`$; over the three seeds of FLMNet-KD, FLMNet-KD is higher by $`3.5\times10^{-3}`$ on average and by no less than $`2.8\times10^{-3}`$.

### Same-schedule baseline control.

Because FLMNet-CF uses a cosine schedule and exponential moving average (EMA) of weights on Criteo, Avazu, and KKBox, and EMA on ML-1M and Frappe (Section S3), we also retrained two leading baselines on each benchmark under the exact FLMNet-CF schedule and EMA horizon over six seeds without touching the test split (Table S6). On Criteo, Avazu, and ML-1M, FLMNet-CF remains ahead of both retrained baselines by $`4.5\times10^{-4}`$ to $`3.3\times10^{-2}`$ in validation AUC; on Frappe, the batch-normalized FuxiCTR baselines mismatch the long-horizon EMA without bias correction and stop early in epochs 1–5, so their standard BARS runs remain their best configurations and stay below FLMNet-CF in test AUC. KKBox is the single exception for single-tower FLMNet-CF: under the 30-epoch cosine-and-EMA schedule, one-head and two-head QNN-$`\alpha`$ reach 0.85893 and 0.85849 validation AUC, exceeding FLMNet-CF (0.85832) by $`6.1\times10^{-4}`$ and $`1.7\times10^{-4}`$, respectively, while still trailing FLMNet-KD (0.86070) by $`1.77\times10^{-3}`$ and $`2.21\times10^{-3}`$.

**Table S6.** Validation AUC and Logloss of two leading baselines per benchmark retrained under the exact FLMNet-CF learning-rate schedule and EMA horizon (six seeds per baseline, with FLMNet-CF and FLMNet-KD seed counts as in Table S4; test split untouched). On Frappe, the batch-normalized baselines trigger early stopping in epochs 1–5 under the 10-epoch EMA horizon, so their standard BARS runs remain stronger.

| Benchmark | Model (same sched. + EMA) | Valid AUC$`\uparrow`$ | Valid Logloss$`\downarrow`$ | FLMNet-CF Valid (AUC / LL) | FLMNet-KD Valid (AUC / LL) |
|---|---|---|---|---|---|
| Criteo | QNN-$`\alpha`$ (two heads) | 0.81584 | 0.43635 | 0.81629 / 0.43581 | 0.81696 / 0.43514 |
| Criteo | FinalNet (2-block) | 0.81551 | 0.43658 |  |  |
| \midrule Avazu | FinalNet (2-block) | 0.75620 | 0.37896 | 0.76203 / 0.37455 | 0.76200 / 0.37444 |
| Avazu | FinalMLP | 0.72886 | 0.42796 |  |  |
| \midrule KKBox | QNN-$`\alpha`$ (one head) | 0.85893 | 0.46625 | 0.85832 / 0.46854 | 0.86070 / 0.46423 |
| KKBox | QNN-$`\alpha`$ (two heads) | 0.85849 | 0.46701 |  |  |
| \midrule ML-1M | FinalNet (2-block) | 0.90671 | 0.30907 | 0.90911 / 0.29839 | 0.91001 / 0.29689 |
| ML-1M | QNN-$`\alpha`$ (two heads) | 0.90570 | 0.30523 |  |  |
| \midrule Frappe | QNN-$`\alpha`$ (one head) / FinalNet | early stop ep. 1–5 (BN+EMA) |  | 0.98721 / 0.13627 | 0.98754 / 0.13055 |

## S5 Reproduction Gaps

### Published values on Frappe.

On Frappe our seed-averaged reproductions of FinalNet, FinalMLP and EDCN fall below the test AUC that BARS publishes for them, by $`1.1\times10^{-3}`$, $`1.2\times10^{-3}`$ and $`9.8\times10^{-4}`$. The published values are not directly comparable to seed averages. For each of these models BARS runs a grid of hyper-parameter configurations and publishes the configuration with the highest test AUC, which is not the one with the highest validation AUC: the published FinalNet configuration ranks second of 16 on validation AUC, and the configuration ranked first on validation reaches a test AUC of 0.98554 rather than the published 0.98574; the published FinalMLP and EDCN configurations likewise rank second of 32 and of 28, and MaskNet, whose reproduction lies $`3.1\times10^{-4}`$ below, third of 32. Our configurations match the published ones in every hyper-parameter except the random seed, and no configuration key is silently dropped by FuxiCTR 2.3.9. EulerNet, whose published Frappe value is a single run from the authors’ log, falls $`1.7\times10^{-3}`$ below it; rerunning the authors’ configuration with their seed in our pipeline reproduces their validation AUC to within $`1.8\times10^{-4}`$, and our three seeds spread with a validation-AUC standard deviation of $`9.4\times10^{-4}`$, so the published run sits at the favourable end of that spread.

### Reproduction gaps on the other benchmarks.

The differences between our seed-averaged reproductions and published values are not confined to Frappe. On Criteo, 11 of the 13 baselines that BARS lists fall within $`3\times10^{-4}`$ of the published validation AUC (of the published range, where BARS reports several runs); the two exceptions are FinalNet and FinalMLP, for each of which BARS reports a single run (our FinalMLP also omits the BARS context features; with them, its validation gap narrows from $`4.2\times10^{-4}`$ to $`1.5\times10^{-4}`$), and their gaps on the test split are given in the caption of Table 3 of the main paper. On KKBox, we compare 13 baselines with the test AUC reported for them in BARS, in the QNN authors’ log or in a published table. Six agree within $`3\times10^{-4}`$. Six fall below the reported value, by $`4.8\times10^{-4}`$ to $`9.5\times10^{-4}`$ (FM, IPNN, xDeepFM, AutoInt+, AFN+ and QNN-$`\alpha`$ with one head), and MaskNet lies above it by $`1.3\times10^{-3}`$. For each of these seven models the gap has the same sign on the validation split. As on Frappe, the reported values are single runs, while ours are averages over several seeds. The BARS values also come from sequence fields that our preparation keeps as single tokens (Section 5.1 of the main paper), so the gaps of FM, IPNN, xDeepFM, AutoInt+ and AFN+ may include this difference. DCNv2, EulerNet, FinalMLP and ECN, whose configurations we selected on validation, are not among the 13: DCNv2 agrees within $`3\times10^{-4}`$, EulerNet lies below by $`1.1\times10^{-3}`$, and FinalMLP and ECN lie above by $`1.2\times10^{-3}`$ and $`1.8\times10^{-3}`$. Avazu after the re-split and ML-1M have no reported values to compare with; on the released Avazu split, we compare 14 baselines below.

### Released Avazu split.

We compare the test AUC of 14 baselines (Table S7) with the value reported for them in BARS or, for EulerNet, in the authors’ log. QNN-$`\alpha`$ (one and two heads) and ECN have no reported value. Eight baselines agree with the reported value within a tolerance of $`2\,\mathrm{sd}\sqrt{1/n_{\mathrm{rep}}+1/n_{\mathrm{ours}}}`$, where sd is the standard deviation of the test AUC over the repeated BARS runs (for models with a single reported run, the median of the four models that have five), and $`n_{\mathrm{rep}}`$ and $`n_{\mathrm{ours}}`$ are the numbers of reported runs and of our seeds. This tolerance ranges from $`5.4\times10^{-4}`$ to $`2.5\times10^{-3}`$ across models. Six baselines fall below the reported value, by $`1.0\times10^{-3}`$ to $`3.9\times10^{-3}`$ (FM, IPNN, DeepFM, EDCN, MaskNet and EulerNet), and none lies above it. Thirteen of the 14 gaps are negative. Only DeepFM, whose reported value is a five-run mean, is also below the reported value on the validation split; IPNN, EDCN, MaskNet and EulerNet lie within $`1.6\times10^{-3}`$ of it there, and FM lies above it by $`6.7\times10^{-3}`$.

**Table S7.** Test AUC of our reproductions on the released Avazu split against the reported value. Ours is the mean over seeds; gap is ours minus reported. Gap and tolerance are in units of $`10^{-4}`$; the tolerance is defined in the text. The last column gives the verdict on the gap.

| Model | Reported | Ours | Gap | Tol. | Source | Verdict |
|---|---|---|---|---|---|---|
| LR | 0.751625 | 0.751395 | $`-2.3`$ | 9.8 | BARS, 1 run | within tolerance |
| FM | 0.761253 | 0.760221 | $`-10.3`$ | 9.8 | BARS, 1 run | below |
| DNN | 0.763827 | 0.762881 | $`-9.5`$ | 9.8 | BARS, 1 run | within tolerance |
| IPNN | 0.763014 | 0.761771 | $`-12.4`$ | 9.8 | BARS, 1 run | below |
| DeepFM | 0.764586 | 0.762455 | $`-21.3`$ | 6.5 | BARS, mean of 5 runs | below |
| xDeepFM | 0.764205 | 0.763908 | $`-3.0`$ | 6.0 | BARS, mean of 5 runs | within tolerance |
| AutoInt+ | 0.764524 | 0.764033 | $`-4.9`$ | 9.8 | BARS, 1 run | within tolerance |
| AFN+ | 0.764145 | 0.764219 | $`+0.7`$ | 5.4 | BARS, mean of 5 runs | within tolerance |
| DCNv2 | 0.763639 | 0.762433 | $`-12.1`$ | 24.5 | BARS, mean of 5 runs | within tolerance |
| EDCN | 0.765241 | 0.763448 | $`-17.9`$ | 9.2 | BARS, 1 run | below |
| MaskNet | 0.764289 | 0.760369 | $`-39.2`$ | 9.8 | BARS, 1 run | below |
| FinalMLP | 0.766566 | 0.766044 | $`-5.2`$ | 9.2 | BARS, 1 run | within tolerance |
| FinalNet | 0.767159 | 0.766408 | $`-7.5`$ | 9.2 | BARS, 1 run | within tolerance |
| EulerNet | 0.764515 | 0.763275 | $`-12.4`$ | 9.8 | Authors' log, 1 run | below |

Ten of the 14 reported values are single runs (nine from BARS and the EulerNet author log), while ours are means over three or six seeds. A single run can lie on either side of the mean of its own configuration, and the tolerance above allows for this only through the borrowed standard deviation. As on Frappe, BARS publishes the configuration with the highest test AUC: the published MaskNet configuration ranks 22nd of 40 on validation AUC, and the configuration ranked first on validation reaches a test AUC of 0.7618 rather than the published 0.7643; the published FM configuration ranks second of 8, and the first reaches 0.7585 rather than 0.7613. For EDCN, the FuxiCTR version that we use has no switch for the regulation module, so it is always on in our runs, which is not the structure that BARS reports; whether this accounts for the gap of $`1.8\times10^{-3}`$ was not tested. For FM, our configuration matches the best BARS configuration in regularization strength and batch size; the BARS run used FuxiCTR 1.1.0 and ours uses 2.3.9, and the two builds of FM differ by 242 parameters, but whether this accounts for the gap was not tested. For IPNN, MaskNet and EulerNet, whose reported values are single runs and whose validation AUC agrees with the reported one, we found no difference in the main training hyper-parameters and have not identified a further cause. For DeepFM, the reported value is a mean of five runs, so a single-run explanation does not apply, and we have not identified the cause either. For 16 of our 21 runs of these six models, test AUC exceeds validation AUC by less than in any reported run, where the excess ranges from $`1.6\times10^{-2}`$ to $`2.2\times10^{-2}`$ (FM, IPNN, MaskNet and EulerNet on three of three seeds, EDCN on three of six, DeepFM on one of three). We have not identified the reason for this shift.

## S6 Evaluation Protocol

### Test reveal protocol.

Model selection uses the validation split only. We call the single evaluation of a test split, made once model selection is finished, a reveal. A test split is read only through a roster that is committed before that reading, which lists every checkpoint it covers by tag, seed and file checksum (MD5); the decision rule (the comparison, its threshold, and how an outcome in the opposite direction will be read) is fixed before the first reveal on each benchmark. The reveal tool first recomputes the validation AUC of each listed checkpoint and requires agreement with the value recorded at training time (tolerance $`2\times10^{-6}`$), so a substituted or altered checkpoint is rejected before any test prediction or metric is computed (and before any test data is loaded under `--verify-only`). It then writes a receipt for each member before computing the test metrics, refuses to overwrite an existing receipt, and refuses to rerun after an interruption.

All members of the committed rosters are reported, with two exceptions. CETN, CL4CTR and RFM were revealed on Criteo (three runs each) and then removed from the comparison, because their settings come from their authors’ tuning on another split of Criteo and were not retuned here; all three lie below QNN-$`\alpha`$ with two heads on both validation and test, so their removal changes neither the opponent nor any judgement. One diagnostic ECN run on Frappe was listed outside the ranking.

Our towers were trained without reading the test data, and on the re-split Avazu the training code for the baselines likewise never loaded the test split. Test splits were nonetheless evaluated during the course of the work, and what we learned led to later changes in the method. On all five benchmarks, an earlier version of FLMNet-CF with the intra-tower penalty alone was revealed together with the baselines; on Criteo, test rows had also been read under an earlier preparation of the data that treated all 39 fields as categorical, and on Avazu as described in Section S2. The field-level term and the re-tuned rates ($`\rho`$, $`\rho_f`$) of the final FLMNet-CF, and on Criteo the FLMNet-KD procedure and the FinalMLP and EulerNet adjustments of Section S4, were introduced after these readings and selected on the validation split alone. The FLMNet-CF and FLMNet-KD entries of the main tables and Table S8 each come from a single final reveal of a roster committed in advance, and the decision rules of Table S8 are those fixed before the first reveal on each benchmark. The anonymized code package lists the dates of all test evaluations.

### Seed-wise test judgements.

Table S8 lists, for each benchmark, the judgement fixed before the first test reveal and applied unchanged at the final one. The opponent is the strongest baseline on validation. For seed $`s`$, $`\Delta_s`$ is the test AUC of our model minus that of the opponent under the same seed index, and the rule compares the mean $`\bar\Delta`$ over $`n`$ seeds with the threshold $`\theta=\max\bigl(F,\,2\,\mathrm{sd}(\Delta_s)/\sqrt n\bigr)`$: $`\bar\Delta\ge\theta`$ is read as a lead, $`\bar\Delta\le-\theta`$ as no lead, and anything in between as inconclusive. The floor $`F`$ was fixed before the first reveal. On Criteo it is $`2.94\times10^{-5}`$, the standard error of a paired validation difference between two close variants of our tower in an earlier validation sweep; it lies far below the second term and does not bind; on Avazu it is the same paired statistic computed on the validation split; on Frappe and ML-1M it is $`3\times10^{-4}`$. On KKBox it uses the Criteo floor $`2.94\times10^{-5}`$ with the second term of $`\theta`$ computed over the paired seeds on the test split (six for FLMNet-CF, three for FLMNet-KD). Paired seeds share only their index, not their randomness. On Frappe the rule is unpaired: $`\bar\Delta`$ is the difference of the two seed means, and the second term of $`\theta`$ is $`2\sqrt{s_A^2/n_A+s_B^2/n_B}`$, where $`s_A`$ and $`n_A`$ are the standard deviation of test AUC over seeds and the number of seeds of FLMNet-CF, and $`s_B`$ and $`n_B`$ those of the opponent. FLMNet-KD is judged against the same opponent on Criteo, Avazu, KKBox and ML-1M; on Frappe its rule reports only the mean and range of its students.

**Table S8.** Seed-wise test judgements for FLMNet with the combined penalty. $`\bar\Delta`$, $`F`$ and $`\theta`$ are in units of $`10^{-3}`$ AUC; the rule and the floor $`F`$ are defined in the text. Sign: number of seeds with $`\Delta_s>0`$. On Frappe the rule is unpaired and FLMNet-KD is not judged.

| Benchmark | Model | Opponent | $`n`$ | $`F`$ | $`\bar\Delta`$ | $`\theta`$ | $`\bar\Delta/\theta`$ | Sign |
|---|---|---|---|---|---|---|---|---|
| Criteo | CF | QNN-$`\alpha`$ (two heads) | 6 | 0.029 | 1.023 | 0.128 | 8.0 | 6/6 |
|  | KD | QNN-$`\alpha`$ (two heads) | 6 | 0.029 | 1.696 | 0.106 | 16.0 | 6/6 |
| Avazu | CF | FinalNet | 6 | 0.547 | 1.287 | 0.547 | 2.4 | 6/6 |
|  | KD | FinalNet | 3 | 0.758 | 1.286 | 0.758 | 1.7 | 3/3 |
| KKBox | CF | QNN-$`\alpha`$ (two heads) | 6 | 0.029 | 0.774 | 0.306 | 2.5 | 6/6 |
|  | KD | QNN-$`\alpha`$ (two heads) | 3 | 0.029 | 3.323 | 0.248 | 13.4 | 3/3 |
| Frappe | CF | FinalNet | 6, 6 | 0.300 | 1.576 | 0.416 | 3.8 | – |
| ML-1M | CF | QNN-$`\alpha`$ (four heads) | 6 | 0.300 | 2.742 | 0.779 | 3.5 | 6/6 |
|  | KD | QNN-$`\alpha`$ (four heads) | 3 | 0.300 | 3.537 | 0.760 | 4.7 | 3/3 |
