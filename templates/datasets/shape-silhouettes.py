import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 3, (samples,), generator=generator)
    centers = (torch.rand(samples, 2, generator=generator) - 0.5) * 0.6
    radius = (0.32 + 0.22 * torch.rand(samples, generator=generator)).view(-1, 1, 1)
    y = torch.linspace(-1, 1, 16).view(1, 16, 1) - centers[:, 1, None, None]
    x = torch.linspace(-1, 1, 16).view(1, 1, 16) - centers[:, 0, None, None]
    square = torch.maximum(x.abs(), y.abs()) < radius * 0.85
    circle = x.square() + y.square() < radius.square()
    diamond = x.abs() + y.abs() < radius * 1.2
    mask = torch.where(
        targets[:, None, None] == 0,
        square,
        torch.where(targets[:, None, None] == 1, circle, diamond),
    )
    inputs = (mask.float() + 0.08 * torch.randn(samples, 16, 16, generator=generator)).clamp(0, 1)
    return inputs.unsqueeze(1), targets
