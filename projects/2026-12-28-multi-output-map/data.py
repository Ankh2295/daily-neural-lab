import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 3, generator=generator) * 2 - 1
    x, y, z = inputs.unbind(dim=1)
    targets = torch.stack((x * y, (math.pi * z).sin(), x.square() - y.square()), dim=1)
    return inputs, targets
