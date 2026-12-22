import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator) * 2 - 1
    angle = torch.atan2(inputs[:, 1], inputs[:, 0])
    radius = inputs.square().sum(dim=1).sqrt()
    boundary = 0.6 + 0.22 * (5 * angle).cos()
    return inputs, (radius <= boundary).long()
