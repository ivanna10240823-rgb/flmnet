# Online supplement

This directory holds the online supplement to the paper
**FLMNet: Self-Ensemble Distillation from Masks to Seeds for Single-Tower CTR Prediction** (Yifan Wang, Yifei Du).
The main paper cites it as Supplement S1–S6.

| File | Content |
|---|---|
| `flmnet-supplement.pdf` | The supplement in the layout of the paper. This is the reference version. |
| `flmnet-supplement.md` | The same text and tables in Markdown, readable on GitHub. |
| `readme.txt` | Plain-text description of the supplement, as submitted with the paper. |

Contents:

- **S1 Architecture and Penalty.** Structure, masking rate and field-level variance parameter of FLMNet-CF on each benchmark (Table S1), plus component ablations on Criteo.
- **S2 Avazu Re-split.** Why and how the released Avazu validation and test splits were pooled and re-split, and results on the released split (Table S2).
- **S3 Training.** Per-benchmark training settings (Table S3), the timing experiment, cross-seed distillation, and seed counts (Table S4).
- **S4 Baselines.** Sources of the baseline configurations and our changes to them (Table S5), checks on Criteo, sequence pooling, the QNN authors' configuration on ML-1M, and same-schedule baseline controls (Table S6).
- **S5 Reproduction Gaps.** Our reproductions against published values on Frappe, Criteo, KKBox and the released Avazu split (Table S7).
- **S6 Evaluation Protocol.** The test reveal protocol and the seed-wise test judgements (Table S8).

Section, table, figure and equation numbers without the prefix S refer to the main paper.
The recipes that implement these settings are in `configs/`; see the top-level `README.md`.
