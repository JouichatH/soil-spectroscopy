# Soil acidity from infrared spectra

How much can one mid-infrared scan tell us about a soil when there are only a few hundred labelled samples?

I compared TabPFN with convolutional networks, transfer learning and conventional spectroscopy models across ten acidity-related properties. On the regional data, TabPFN led on nine properties and had a mean R² of 0.83.

[Read the EarthArXiv preprint](https://eartharxiv.org/repository/view/15130/) · [PyTorch models](networks.py) · [Spectral preprocessing](spectra.py) · [Evaluation](evaluation.py)

![SmallCNN and LargeCNN for single-property prediction](assets/networks.png)

*Figure 2. Both networks read a 1,651-point spectrum and return one value. SmallCNN averages across spectral positions. LargeCNN keeps 4,096 values before its regression head.*

## Inspect the networks

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

The demo runs a synthetic absorption band through the same first derivative and standard normal variate (SNV) transformations used for the spectra. PyTorch hooks print the output dimensions of each layer for both sampling grids. The networks have random initial weights. No data download or training is needed.

| Spectral positions | SmallCNN features | LargeCNN features | Autoencoder code |
| ---: | ---: | ---: | ---: |
| 331 | 64 | 768 | 32 |
| 1,651 | 64 | 4,096 | 32 |

## Predict one property at a time

![TabPFN context and held-out soil](assets/tabpfn.png)

*Figure 5. In each of five folds, the other four folds provide labelled examples. The query soil contributes its spectrum only. TabPFN uses fixed pretrained weights.*

[The evaluation function](evaluation.py) expects one scan per soil on an increasing, equally spaced wavenumber grid. A soil with a missing result for the current property keeps a missing prediction. To use your own data and an authorized installation of TabPFN, pass its model factory as follows.

```python
from evaluation import predict_folds, tabpfn

predictions = predict_folds(scans, wavenumbers, soil_ph, make_model=tabpfn)
```

The optional `tabpfn` package requires separate access to its pretrained weights. The example uses fresh folds and the installed model defaults. The reported results come from the preprint. The laboratory records, fitted models and original splits are excluded.

<details>
<summary>How the two transfer experiments differ</summary>

![Supervised transfer of the full LargeCNN model](assets/transfer.png)

*Figure 3. Supervised transfer starts with both the encoder and the prediction head trained for a related property in the Open Soil Spectral Library (OSSL).*

![Reconstruction pretraining followed by encoder transfer](assets/autoencoder.png)

*Figure 4. Self-supervised pretraining reconstructs OSSL spectra without property labels. Only the encoder transfers to the new regression model.*

</details>

Figures 2–5 by Hamza Jouichat and Lotfi Khiari, [EarthArXiv preprint](https://doi.org/10.31223/X55F73), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
