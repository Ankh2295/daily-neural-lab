import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    time = torch.linspace(0, 2 * math.pi, 32)
    basis = torch.stack(
        [torch.sin(time), torch.cos(time), torch.sin(2 * time), torch.cos(2 * time)]
    )
    clean = 0.4 * torch.randn(samples, 4, generator=generator) @ basis
    observed = torch.rand(samples, 32, generator=generator) > 0.3
    return clean * observed, clean
