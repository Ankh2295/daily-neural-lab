import math

from torch import nn


def build_model(spec):
    features = math.prod(spec["input_shape"])
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(features, 64),
        nn.Tanh(),
        nn.Linear(64, 8),
        nn.Tanh(),
        nn.Linear(8, 64),
        nn.Tanh(),
        nn.Linear(64, features),
        nn.Unflatten(1, spec["input_shape"]),
    )
