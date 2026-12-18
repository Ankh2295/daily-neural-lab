import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 2, (samples,), generator=generator)
    positions = torch.randint(2, 17, (samples,), generator=generator)
    values = 0.08 * torch.randn(samples, 24, generator=generator)
    pattern = torch.tensor([1.0, -1.0, 1.0, -1.0])
    signs = targets.float() * 2 - 1
    for step in range(4):
        values[torch.arange(samples), positions + step] += signs * pattern[step]
    return values.unsqueeze(2), targets
