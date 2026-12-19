# Estimating a soil property from one MIR scan

[Study and figures](https://eartharxiv.org/repository/view/15130/) · [Networks](networks.py) · [Training](training.py) · [Comparison](benchmark.py)

The unit of analysis is a soil. Fit each property independently. Drop rows missing that target before making folds, and keep their predictions missing in the returned vector. Average replicate scans by soil first. Never put a second scan of a query soil in its training context.

## Signals and networks

Interpolate absorbance on an increasing 650–3,950 cm⁻¹ grid at steps of 10 or 2 cm⁻¹. The resulting 331 and 1,651 samples describe grid density. The spectrometer’s optical resolution is unchanged. Compute a first derivative with an 11-point quadratic Savitzky–Golay filter and mirror boundaries. Center and divide by each derivative spectrum’s population standard deviation. The CNN training partition supplies a second, column-wise scaling and the target mean and standard deviation. Predictions return to laboratory units.

| Model | Feature extractor | Prediction or reconstruction |
| --- | --- | --- |
| SmallCNN | Three same-padded convolutions with 16, 32 and 64 channels and kernels 15, 11 and 7. Each uses batch normalization and ReLU. Pool by two after blocks one and two. | Global average pooling, dropout 0.4, 64 → 32, ReLU, dropout 0.4, scalar output. |
| LargeCNN | Four same-padded width-20 convolutions with 32, 64, 128 and 256 channels. ReLU and max pooling by 2, 5, 5 and 2. | Dropout 0.4, flatten to 768 or 4,096, dense 100, ReLU, dropout 0.2, scalar output. |
| Autoencoder | Same LargeCNN encoder. | A linear 32-value bottleneck, 256-unit ReLU layer and linear reconstruction of the entire standardized input. |

## Which parameters change?

| Stage | Objective and trainable parameters | Adam learning rate | Batch | Maximum epochs |
| --- | --- | ---: | ---: | ---: |
| Local CNN | Mean squared error (MSE) on one standardized target, all layers | 0.001 | 16 | 200 |
| Supervised source | MSE on a corresponding library property, encoder and head | 0.001 | 256 | 60 |
| Label-free source | Reconstruction MSE, encoder, bottleneck and decoder | 0.001 | 256 | 60 |
| Local adaptation | Target MSE, head only when frozen or all layers when fine-tuned | 0.0001 | 16 | 100 |

The source scripts use weight decay 10⁻⁵. The example reserves 10% of source rows and 15% of regional training rows for early stopping. It halves the rate after a plateau, with patience 4 and 5 respectively, down to 10⁻⁶. Stop after 10 or 30 validation checks without improvement and restore the best network. These are the reference script defaults. Do not use a held-out fold for stopping.

Supervised transfer copies the whole source model, including its head. For example, organic carbon is related to regional organic matter, but the measurements differ. Self-supervised transfer takes only the encoder and starts a new regression head. Freezing stops parameter updates in the encoder. The original Open Soil Spectral Library (OSSL) comparison used fine sampling. The small smoke test uses coarse sampling.

## Running a comparison

Start with independent source and regional arrays sharing a grid. The source and target soil identifiers must be disjoint. Supply one source label per supervised source spectrum, omitting missing labels from supervised fitting.

```python
import numpy as np
from benchmark import compare, metrics
from spectra import sg1_snv
from training import fit_network

library = sg1_snv(source_scans, grid)
ok = np.isfinite(source_y)
sources = {
    "supervised": fit_network(library[ok], source_y[ok], pretrain=True),
    "ssl": fit_network(library, pretrain=True),
}
methods = ["SmallCNN", "LargeCNN", "PLSR", "Cubist",
           "supervised-frozen", "supervised-tuned", "ssl-frozen", "ssl-tuned"]
pred = compare(scans, grid, y, methods, sources=sources)
for method, values in pred.items():
    print(method, metrics(y, values))
```

- **PLSR** fits linear predictors on latent directions chosen using spectra and target covariance. Tune 2–50 components, subject to the available training dimensions.
- **Cubist** fits rule-based linear regressions. Cross 1, 5, 10 or 20 committees with no local correction or 5 or 9 neighbors. Both baselines select by inner-fold RMSE.
- **TabPFN** uses a pretrained transformer. Each query sees labelled training rows through attention across rows and features. Its pretraining weights remain fixed. Add `"TabPFN"` to the methods with an authorized installation and checkpoint. The thesis records Python 3.11.15, `tabpfn==8.0.7` and the default TabPFN-3 regression checkpoint. The wrapper uses the installed package defaults. Record the actual release and checkpoint for a new comparison.

## Assessment

Use the same five shuffled soil folds (seed 42) for each method on a given target. Pool held-out predictions before computing R², RMSE and RPIQ (observed interquartile range divided by RMSE). Repeat on the second grid with unchanged row order. The ten regional targets cover water and SMP pH, organic matter, cation exchange capacity, base saturation, exchangeable acidity measures and texture. Supervised transfer applies only to seven corresponding or related properties. Label-free transfer can use all ten.

For the separate seven-property OSSL benchmark, call `compare` with library rows, matching labels and `["LargeCNN", "TabPFN"]`. The published PCA–Cubist comparison used its own protocol. It is an external reference. The example creates fresh folds and tunes baselines afresh. The study reused previously selected settings for exchangeable H⁺. Original folds, data and fitted weights are confidential. The simulated demonstration cannot recover the study scores.
