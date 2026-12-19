"""Compare models on identical outer folds for a single soil property."""

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold

from evaluation import tabpfn
from spectra import sg1_snv
from training import fit_network, predict


def classical(name, x, y, seed=42):
    """Tune the classical baselines inside the current training partition."""
    if name == "PLSR":
        model = PLSRegression()
        grid = {"n_components": range(2, min(50, x.shape[1], len(x) * 4 // 5 - 1) + 1)}
    elif name == "Cubist":
        from cubist import Cubist

        model = Cubist(random_state=seed)
        grid = {"n_committees": [1, 5, 10, 20], "neighbors": [None, 5, 9]}
    else:
        raise ValueError(name)
    cv = KFold(5, shuffle=True, random_state=seed)
    return GridSearchCV(
        model, grid, cv=cv, scoring="neg_root_mean_squared_error", error_score="raise"
    ).fit(x, y)


def compare(
    scans,
    grid,
    target,
    methods=("SmallCNN", "LargeCNN"),
    *,
    sources=None,
    epochs=None,
    device="cpu",
    seed=42
):
    """Supply disjoint fitted LargeCNN sources keyed by 'supervised' or 'ssl'."""
    x = sg1_snv(scans, grid)
    y = np.asarray(target, float)
    if y.shape != (len(x),):
        raise ValueError("One target per soil is required.")
    rows = np.flatnonzero(np.isfinite(y))
    if len(rows) < 7:
        raise ValueError("Use at least seven labelled soils for five-fold training.")
    out = {name: np.full(y.shape, np.nan) for name in methods}
    for fit, val in KFold(5, shuffle=True, random_state=seed).split(rows):
        train, test = rows[fit], rows[val]
        for name in methods:
            if name in ("PLSR", "Cubist", "TabPFN"):
                model = (
                    tabpfn().fit(x[train], y[train])
                    if name == "TabPFN"
                    else classical(name, x[train], y[train], seed)
                )
                pred = np.asarray(model.predict(x[test])).ravel()
            else:
                branch, _, mode = name.partition("-")
                options = {}
                if branch in ("supervised", "ssl"):
                    if mode not in ("frozen", "tuned") or branch not in (sources or {}):
                        raise ValueError(
                            "Expected a source and a frozen or tuned transfer mode."
                        )
                    source = sources[branch]
                    if source["reconstruction"] != (branch == "ssl"):
                        raise ValueError("Source does not match transfer method.")
                    options.update(source=source, freeze=mode == "frozen")
                else:
                    options.update(architecture=name)
                model = fit_network(
                    x[train], y[train], device=device, epochs=epochs, seed=seed, **options
                )
                pred = predict(model, x[test])
            out[name][test] = pred
    return out


def metrics(target, predicted):
    y = np.asarray(target, float)
    mask = np.isfinite(y)
    y, pred = y[mask], np.asarray(predicted)[mask]
    rmse = root_mean_squared_error(y, pred)
    iqr = np.percentile(y, 75) - np.percentile(y, 25)
    return dict(n=len(y), r2=r2_score(y, pred), rmse=rmse, rpiq=iqr / rmse if rmse else np.nan)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    grid = np.arange(650, 3951, 10)
    raw = rng.normal(size=(60, len(grid)))
    target = raw[:, 30] + 0.2 * rng.normal(size=len(raw))
    source = sg1_snv(raw[:30], grid)
    sources = {
        "supervised": fit_network(source, target[:30], pretrain=True, epochs=1),
        "ssl": fit_network(source, pretrain=True, epochs=1),
    }
    methods = [
        "SmallCNN",
        "LargeCNN",
        "supervised-frozen",
        "supervised-tuned",
        "ssl-frozen",
        "ssl-tuned",
    ]
    print("Synthetic smoke test, one epoch per fit")
    for name, p in compare(
        raw[30:], grid, target[30:], methods, sources=sources, epochs=1
    ).items():
        print(name, metrics(target[30:], p))
