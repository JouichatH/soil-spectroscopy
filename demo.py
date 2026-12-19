"""Inspect tensor dimensions without downloading weights or training a model."""

import numpy as np
import torch
from torch import nn

from networks import autoencoder, large_cnn, small_cnn
from spectra import sg1_snv


@torch.inference_mode()
def trace(model, x):
    stages = []

    def record(layer, inputs, output):
        stages.append((type(layer).__name__, tuple(output.shape[1:])))

    watched = (nn.Conv1d, nn.MaxPool1d, nn.AdaptiveAvgPool1d, nn.Flatten, nn.Linear)
    hooks = [m.register_forward_hook(record) for m in model.modules() if isinstance(m, watched)]
    training = model.training
    try:
        model.eval()(x)
    finally:
        for hook in hooks:
            hook.remove()
        model.train(training)
    return stages


if __name__ == "__main__":
    for length in (331, 1651):
        grid = np.linspace(650, 3950, length)
        scan = np.exp(-0.5 * ((grid - 1040) / 100) ** 2)
        x = torch.tensor(sg1_snv([scan], grid), dtype=torch.float32).unsqueeze(1)
        models = {
            "SmallCNN": small_cnn(),
            "LargeCNN": large_cnn(length),
            "Autoencoder": autoencoder(length),
        }
        for name, model in models.items():
            print(f"\n{name} | {length} spectral positions")
            for layer, shape in trace(model, x):
                print(f"  {layer:20} {shape}")
