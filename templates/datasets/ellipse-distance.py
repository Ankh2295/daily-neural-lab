import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator) * 2 - 1
    field = ((inputs[:, 0] / 0.8).square() + (inputs[:, 1] / 0.5).square()).sqrt() - 1
    return inputs, field.unsqueeze(1)
