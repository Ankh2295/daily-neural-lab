import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    time = torch.linspace(0, 2 * math.pi, 32)
    basis = torch.stack(
        [
            function(time * frequency)
            for frequency in (1, 2, 3)
            for function in (torch.sin, torch.cos)
        ]
    )
    clean = 0.35 * torch.randn(samples, 6, generator=generator) @ basis
    noisy = clean + 0.25 * torch.randn(samples, 32, generator=generator)
    return noisy, clean
