# P22 | B9 neural expert audit and optimization

**Decision. Retain historical B9 as the primary reference.** B9+ modestly improved mean Macro-AUROC, CD and STD. LVH declined in both directions for every seed. Average precision also declined. Use B9+ as a sensitivity analysis. DeepSeek still improved B8+ on average, driven by LVH. B8+ did not clearly outperform historical B8 overall.

![Medical validation curves and external paired comparisons](audit.png)

## Frozen design

P22.0 traced P9 Fusion through P18 restoration and P20 predictions. B7 (N0) has common and task-private 128-unit branches, GELU, dropout .2 and separate output weights after concatenation. Routing order is common, CD, LVH, STD. Germany uses S7/S7/S5/S7 and Ningbo S7/S7/S3/S7. Medical MLP (M) uses 40 standardized ECG measurements plus missing flags, width 64, GELU, 3 outputs and no dropout. Both use AdamW, lr .001, weight decay .01, batch 2048, positive-weighted BCE summed across tasks, source validation Macro-AUROC checkpointing, patience 8 and originally 50 epochs.

P22.1-8 screened 62 source-expert configurations at seed 42. Medical cap extended to 200. Single changes relative to extended M or original N0 include cosine or plateau decay, double width, plain versus residual second hidden layer, BN/LN, dropout 0/.1/.2/.4, ReLU/PReLU/GELU, AdamW vs NAdam with decoupled decay. One combination uses each factor winner if better than the reference. The best source validation Macro-AUROC among all trials including original and combination wins. Ties keep the earlier trial. No external metrics used in selection. Screening was one seed and repeated use of validation data may overfit it.

| Source | Expert | Base | Extended only | Selected | Configuration |
|---|---|---:|---:|---:|---|
| Germany | M | .88241 | .88693 | .89894 | 64 residual, LN, dropout .4 |
| Ningbo | M | .91887 | .92903 | .93483 | 64 residual |
| Germany | N0 | .91342 | - | .91504 | ReLU, dropout .4, cosine |
| Ningbo | N0 | .96369 | - | .96420 | ReLU, LN, dropout .2, cosine |

P22.9 used 42, 123, 2025, 3407 and 7777. Historical B8 and B9 use P20 predictions, independently checked against P20 AUROC, AP and Brier. P20 always initialized M with 812. P22 matched baselines and selected models use 812 at seed 42 for M and otherwise vary initialization with seed. N0 original replay matched all five historical logits exactly, medical 42 maximum logit difference under 0.000008. The matched controls use the P22 seed schedule and original architecture. All B8 variants retain the historical source validation weights from P142, remove TDA and renormalize. Experts rounded to four decimals. B9 variants average the corresponding B8 and fixed cached R2 equally. No API, backbone or persistence computation.

## External results

Five-seed mean. Macro averages three tasks equally. Mean gives each direction equal weight.

| Model | CD | LVH | STD | Macro | AP | Brier |
|---|---:|---:|---:|---:|---:|---:|
| B8 | .88010 | .93811 | .86022 | .89281 | .46351 | .11868 |
| B9 | .87881 | .94897 | .86256 | .89678 | .46529 | .11279 |
| B8+ | .88218 | .93002 | .86629 | .89283 | .45109 | .11818 |
| B9+ | .88155 | .94736 | .86573 | .89821 | .46084 | .11139 |

| Macro-AUROC difference | Germany to Ningbo | Ningbo to Germany | Mean [95% interval] |
|---|---:|---:|---|
| B8+ minus B8 | .00278 | -.00275 | .00002 [-.00092, .00099] |
| B9+ minus B9 | .00166 | .00120 | .00143 [.00086, .00207] |
| B9+ minus B9matched | .00162 | .00078 | .00120 [.00065, .00180] |
| B9+ minus B8+ | .00754 | .00322 | .00538 [.00382, .00692] |

The increased LLM contrast for Ningbo training partly reflects deterioration of B8+. Adding R2 to B8+ improved LVH by .01734 on average, with CD -.00063 and STD -.00057. For STD the directions diverged (+.01772 and -.01886). Threshold metrics at .5 are descriptive.

2000 paired bootstrap draws, resampling 18,188 German patients (20,805 ECGs) and 32,281 Ningbo records independently by database, paired across models, tasks and seeds. Half credit for ties. Percentile intervals on mean differences across fixed fits, not uncertainty from training or model selection. Ningbo patient independence unknown. No multiplicity correction. Historical exploratory domains and ECG code outcomes. No new independent confirmation.

## Reproduction

From the original workspace run train22.py, verify.py, evaluate.py and plot.py in sequence using their paths under outputs/ECG_foundation_ill/p22. Requires local P8, P9, P18, P20, v2 and layer caches, P142 audit, NumPy, SciPy, CUDA PyTorch and Matplotlib. Use an empty work/p22 for a clean replay. Only aggregate tables and code are tracked.

[Lock](selection.json) · [Validation](validation.csv) · [Epochs](curves.csv) · [Individual fits](runs.csv) · [Means](summary.csv) · [Paired estimates](paired.csv)
