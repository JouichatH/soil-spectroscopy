"""Out-of-fold predictions for one property, with one spectrum per soil."""

import numpy as np
from sklearn.model_selection import KFold

from spectra import sg1_snv


def predict_folds(scans, grid, target, make_model, seed=42):
    """Return predictions in input order. Missing labels remain unavailable."""
    x = sg1_snv(scans, grid).astype("float32")
    y = np.asarray(target, dtype=float)
    if y.shape != (len(x),):
        raise ValueError("Expected one target per soil.")
    rows = np.flatnonzero(np.isfinite(y))
    prediction = np.full_like(y, np.nan)
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    for train, test in folds.split(rows):
        context, query = rows[train], rows[test]
        model = make_model()
        model.fit(x[context], y[context])
        prediction[query] = model.predict(x[query])
    return prediction


def tabpfn():
    """Optional. The caller must have access to the pretrained model."""
    from tabpfn import TabPFNRegressor

    return TabPFNRegressor()
