import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 2, generator=generator) * 2 - 1
    x, y = inputs.unbind(dim=1)
    targets = (3 * x).sin() * (3 * y).cos() + 0.3 * x * y
    return inputs, targets.unsqueeze(1)
