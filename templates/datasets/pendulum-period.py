import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator)
    length = 0.1 + inputs[:, 0]
    amplitude = inputs[:, 1] * math.pi / 2
    correction = 1 + amplitude.square() / 16 + 11 * amplitude.pow(4) / 3072
    normalized_period = 2 * math.pi * (length / 9.81).sqrt() * correction / 3
    return inputs, normalized_period.unsqueeze(1)
