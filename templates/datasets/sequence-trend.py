import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 3, (samples,), generator=generator)
    slope = (targets.float() - 1) * (0.4 + 0.4 * torch.rand(samples, generator=generator))
    offset = torch.rand(samples, generator=generator) - 0.5
    time = torch.linspace(-1, 1, 24).unsqueeze(0)
    values = offset[:, None] + slope[:, None] * time
    values += 0.1 * torch.randn(samples, 24, generator=generator)
    return values.unsqueeze(2), targets
