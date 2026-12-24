import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 1, generator=generator) * 2 - 1
    return inputs, torch.sinc(4 * inputs)
