import math

from torch import nn


def build_model(spec):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(math.prod(spec["input_shape"]), 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, spec["outputs"]),
    )
