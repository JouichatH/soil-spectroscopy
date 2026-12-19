"""Single-property regressors for one-channel MIR spectra (batch, 1, length)."""

from torch import nn


def small_cnn():
    layers = []
    for inputs, outputs, kernel in [(1, 16, 15), (16, 32, 11), (32, 64, 7)]:
        layers.extend(
            [
                nn.Conv1d(inputs, outputs, kernel, padding="same", bias=False),
                nn.BatchNorm1d(outputs),
                nn.ReLU(),
            ]
        )
        if outputs < 64:
            layers.append(nn.MaxPool1d(2))
    return nn.Sequential(
        *layers,
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(32, 1),
    )


def encoder(length):
    """LargeCNN shares this encoder with the reconstruction model."""
    layers = []
    inputs = 1
    for filters, pool in [(32, 2), (64, 5), (128, 5), (256, 2)]:
        layers.extend(
            [
                nn.Conv1d(inputs, filters, 20, padding="same"),
                nn.ReLU(),
                nn.MaxPool1d(pool),
            ]
        )
        inputs = filters
        length //= pool
    if length < 1:
        raise ValueError("The four pooling stages require at least 100 channels.")
    return nn.Sequential(*layers, nn.Dropout(0.4), nn.Flatten()), length * inputs


def large_cnn(length):
    features, width = encoder(length)
    head = nn.Sequential(nn.Linear(width, 100), nn.ReLU(), nn.Dropout(0.2), nn.Linear(100, 1))
    return nn.Sequential(features, head)


def autoencoder(length):
    features, width = encoder(length)
    return nn.Sequential(
        features, nn.Linear(width, 32), nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, length)
    )
