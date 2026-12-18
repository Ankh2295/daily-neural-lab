import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.zeros(samples, 24, 2)
    inputs[:, :, 0] = torch.rand(samples, 24, generator=generator) * 2 - 1
    positions = torch.randint(0, 24, (samples,), generator=generator)
    inputs[torch.arange(samples), positions, 1] = 1
    targets = (inputs[torch.arange(samples), positions, 0] > 0).long()
    return inputs, targets
