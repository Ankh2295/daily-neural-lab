import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 24, 1, generator=generator) * 2 - 1
    return inputs, inputs[:, -4:].mean(dim=1)
