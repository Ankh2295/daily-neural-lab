import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator)
    speed = 0.5 + 1.5 * inputs[:, 0]
    angle = 0.15 + 1.05 * inputs[:, 1]
    normalized_range = speed.square() * (2 * angle).sin() / 4
    return inputs, normalized_range.unsqueeze(1)
