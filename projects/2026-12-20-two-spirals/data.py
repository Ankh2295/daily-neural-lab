import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 2, (samples,), generator=generator)
    radius = 0.12 + 0.88 * torch.rand(samples, generator=generator)
    angle = radius * 2.5 * math.pi + targets * math.pi
    inputs = torch.stack((radius * angle.cos(), radius * angle.sin()), dim=1)
    inputs += 0.025 * torch.randn(samples, 2, generator=generator)
    return inputs, targets
