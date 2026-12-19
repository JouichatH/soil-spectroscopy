"""Train one property at a time. Inputs are SG1 + SNV spectra, one per soil."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from networks import autoencoder, large_cnn, small_cnn


def fit_network(
    x,
    y=None,
    *,
    architecture="LargeCNN",
    source=None,
    freeze=False,
    pretrain=False,
    epochs=None,
    device="cpu",
    seed=42
):
    """Return a fitted network and training-only scaling, without saving any weights.

    A missing y selects reconstruction pretraining. Supply a fitted source
    from a separate library for supervised or self-supervised transfer.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) < 5 or not np.isfinite(x).all():
        raise ValueError("Supply at least five complete soil spectra.")
    reconstruct = y is None
    if reconstruct and not pretrain:
        raise ValueError("Use pretrain=True for label-free reconstruction.")
    if not reconstruct:
        y = np.asarray(y, dtype=np.float32)
        if y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("Supply one finite target per training soil.")
    if architecture not in ("SmallCNN", "LargeCNN"):
        raise ValueError("Unknown network.")
    if (freeze and source is None) or (pretrain and source is not None):
        raise ValueError("Freeze only during transfer from a separate source.")
    if (pretrain or source is not None) and architecture != "LargeCNN":
        raise ValueError("The transfer experiments use LargeCNN.")

    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(x))
    nval = max(1, round(len(x) * (0.10 if pretrain else 0.15)))
    val, train = order[:nval], order[nval:]
    mean, scale = x[train].mean(0), x[train].std(0)
    scale[scale < 1e-8] = 1
    inputs = torch.from_numpy((x - mean) / scale)
    center, spread = (0, 1) if reconstruct else (y[train].mean(), y[train].std() or 1)
    targets = inputs if reconstruct else torch.from_numpy(((y - center) / spread)[:, None])
    rows = TensorDataset(inputs[train, None], targets[train])
    loader = DataLoader(rows, batch_size=256 if pretrain else 16, shuffle=True)

    width = x.shape[1]
    if reconstruct:
        net = autoencoder(width)
    elif architecture == "SmallCNN":
        net = small_cnn()
    else:
        net = large_cnn(width)
    if source is not None:
        if source["width"] != width or source["architecture"] != "LargeCNN":
            raise ValueError("Transfer requires a matching LargeCNN input grid.")
        old = source["net"]
        if source["reconstruction"]:
            net[0].load_state_dict(old[0].state_dict())
        else:
            net.load_state_dict(old.state_dict())
        if freeze:
            net[0].requires_grad_(False)

    net.to(device)
    transfer = source is not None
    opt = torch.optim.Adam(
        net.parameters(), lr=1e-4 if transfer else 1e-3, weight_decay=1e-5 if pretrain else 0
    )
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=4 if pretrain else 5, min_lr=1e-6
    )
    limit = 60 if pretrain else 100 if transfer else 200
    loss = nn.MSELoss()
    best, state, stale = np.inf, None, 0
    for epoch in range(1, (limit if epochs is None else epochs) + 1):
        net.train()
        for batch, truth in loader:
            opt.zero_grad()
            loss(net(batch.to(device)), truth.to(device)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            error = (
                sum(
                    float(loss(net(inputs[ix, None].to(device)), targets[ix].to(device)))
                    * len(ix)
                    for ix in np.array_split(val, int(np.ceil(nval / 512)))
                )
                / nval
            )
        schedule.step(error)
        if error < best:
            best, state, stale = error, deepcopy(net.state_dict()), 0
            best_epoch = epoch
        else:
            stale += 1
            if stale >= (10 if pretrain else 30):
                break
    if state is None:
        raise ValueError("No finite validation loss.")
    net.load_state_dict(state)
    return dict(
        net=net.eval(),
        mean=mean,
        scale=scale,
        center=center,
        spread=spread,
        width=width,
        architecture=architecture,
        reconstruction=reconstruct,
        epoch=best_epoch,
    )


@torch.inference_mode()
def predict(fit, x):
    """Return a regression prediction in laboratory units."""
    if fit["reconstruction"]:
        raise ValueError("Transfer the encoder to a regression model first.")
    net = fit["net"]
    device = next(net.parameters()).device
    values = (np.asarray(x, np.float32) - fit["mean"]) / fit["scale"]
    chunks = torch.from_numpy(values[:, None]).split(512)
    y = torch.cat([net(batch.to(device)).cpu() for batch in chunks])
    return y.numpy().ravel() * fit["spread"] + fit["center"]
