# P23 | Constant 0.5 auxiliary head

**Decision: retain historical B9.** Very small ranking changes, slightly worse Brier and no improvement over B9+ on mean AUROC. No further auxiliary grid or new teacher calls.

## P23.1 | Source gate

P21 is a prediction comparison. Use its underlying P9/P20 original training protocol as reconstructed in P22, without P22 architecture changes. One extra linear scalar per expert on the post-activation shared representation (Founder common 128 after dropout, medical 64). It receives the same activation used for disease prediction. Auxiliary BCE with logits uses target 0.5 without positive weighting. The original three class-weighted BCE terms are summed. Before training, compute the ratio of main to auxiliary loss on the entire source training partition in eval mode and freeze it per fit. Add the matched losses with equal coefficients. This matches initial values, not gradient norms. The auxiliary head is unused for evaluation.

Same P20 initialization and shuffle protocol including fixed 812 initialization for medical MLP. 50 epochs maximum, patience 8, source validation disease Macro-AUROC checkpointing. At seed 42 the predeclared continuation rule required strictly positive mean B8R minus B8 and B9R minus B9 source validation Macro-AUROC, with no minimum effect threshold. Use the common P20 validation subset with R2 (2,106 Germany and 3,245 Ningbo), excluding prompt pilot groups. Both passed (+.000198 and +.000180). B8+ and B9+ remained higher. Validation groups overlap with checkpoint selection.

## P23.2 and P23.3 | Frozen external comparison

Same source reliability weights, no TDA. B9R = (B8R + cached R2)/2. Compared to unchanged P20 and P22 predictions after ID, group and label checks. Seeds 42, 123, 2025, 3407 and 7777. Average across tasks and directions equally. AP denotes average precision.

| Model | Macro-AUROC | AP | Brier |
|---|---:|---:|---:|
| B8 | .892812 | .463512 | .118677 |
| B8+ | .892829 | .451087 | .118176 |
| B8R | .892986 | .463799 | .118835 |
| B9 | .896779 | .465291 | .112786 |
| B9+ | .898211 | .460843 | .111386 |
| B9R | .896885 | .465447 | .112901 |

| Macro-AUROC difference | Germany to Ningbo | Ningbo to Germany | Mean [paired 95% interval] |
|---|---:|---:|---|
| B8R minus B8 | -.000035 | .000382 | .000174 [.000038, .000304] |
| B9R minus B9 | .000053 | .000160 | .000106 [.000026, .000186] |
| B8R minus B8+ | -.002816 | .003130 | .000157 [-.000801, .001086] |
| B9R minus B9+ | -.001610 | -.001042 | -.001326 [-.001945, -.000750] |

Mean B9R minus B9 was +.000057 CD, -.000027 LVH and +.000289 STD. Standalone medical AUROC rose .000456 and Founder fell .000264. The combined comparison cannot isolate each branch contribution. P22 paired bootstrap, 2,000 draws by German patient or Ningbo record, same draws for all fits. Intervals condition on the five trained models. Ningbo patient independence unknown. Historical exploratory domains, no multiplicity correction.

Run pilot.py then, only if gate passes, external.py and report.py from the workspace using their full script paths. Requires local P20/P22 checkpoints, prediction caches and P22 dependencies. [Pilot](validation.csv) | [Loss scales](fits.csv) | [Repeat fits](repeat_fits.csv) | [Runs](runs.csv) | [Summary](summary.csv) | [Contrasts](paired.csv).
