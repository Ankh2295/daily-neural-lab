import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator) * 2 - 1
    radius = inputs.square().sum(dim=1).sqrt()
    targets = (radius > 0.45).long() + (radius > 0.8).long()
    return inputs, targets
