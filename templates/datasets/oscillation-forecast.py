import math

import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    time = torch.linspace(0, 2 * math.pi, 28).unsqueeze(0)
    frequency = 0.5 + torch.rand(samples, 1, generator=generator)
    phase = torch.rand(samples, 1, generator=generator) * 2 * math.pi
    amplitude = 0.5 + 0.5 * torch.rand(samples, 1, generator=generator)
    damping = 0.05 + 0.15 * torch.rand(samples, 1, generator=generator)
    waves = amplitude * (-damping * time).exp() * (frequency * time + phase).sin()
    return waves[:, :24, None], waves[:, 24:]
