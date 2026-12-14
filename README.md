# TimeNet: self-supervised pretext learning for financial return series

RotNet idea, new domain: invent labels from the data's own structure. Instead of predicting an
image's rotation, an encoder predicts which **temporal corruptions** were applied to an
unlabelled window of returns:

| bit | corruption | detectable only if the series has... |
|-----|-----------|--------------------------------------|
| 0 | time reversal | time-asymmetric structure (e.g. leverage effect) |
| 1 | sign flip | up/down asymmetry |
| 2 | half swap | temporal continuity (vol clustering across the seam) |

8 classes = 2x2x2 combinations. The encoder (small 1D ResNet, 128-d output) is then reused for
**volatility-regime classification with very few labels**.

## Data (synthetic, by necessity)
Market data was not reachable from the build environment, so windows come from three GARCH-family
regimes (iid / symmetric clustering / leverage-asymmetric), t-distributed innovations, unit
variance, each window z-scored (so scale leaks nothing) and parameters jittered per window.
`data.load_prices_csv()` builds unlabelled windows from real prices for the pretext stage.
**Results below are on synthetic data and should not be read as market evidence.**

## Results (test accuracy, 3 regimes, chance = 0.333, mean over 3 seeds)
| labels/class | handcrafted stats + LR | random-init frozen + LR | TimeNet frozen + LR | scratch supervised | TimeNet fine-tuned |
|---|---|---|---|---|---|
| 5   | 0.403 | 0.358 | 0.411 | 0.382 | 0.357 |
| 20  | 0.473 | 0.351 | 0.436 | 0.388 | 0.385 |
| 100 | 0.496 | 0.374 | 0.484 | 0.434 | 0.469 |

Pretext accuracy reached only ~0.20 (chance 0.125): the task is hard, and 1/3 of the data (iid regime)
has no learnable reversal/sign signal.

Single-task ablation (20 labels/class, 2 seeds, frozen+LR): reverse 0.433, sign 0.454,
swap 0.395, all three 0.436.

## Takeaways
- Pretraining clearly helps over random features and over training from scratch (+5 to +9 points at 20-100 labels).
- It does NOT beat 7 hand-crafted statistics (volatility autocorrelation, leverage correlation, skew, kurtosis) at
  20 labels, and only matches them at 100. A fair baseline matters.
- Reversal and sign carry most of the signal; swap-only is weakest. Differences among the top three
  are within noise at 2 seeds.
- Fine-tuning with tiny label sets was unstable and did not beat the frozen linear probe.

## Run
    pip install torch scikit-learn numpy
    python run.py --unlab 12000 --epochs 12 --seeds 3 --budgets 5 20 100
    python run.py --active 1        # ablation: sign-flip pretext only
