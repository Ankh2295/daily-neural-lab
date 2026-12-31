import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 3, (samples,), generator=generator)
    phase = (torch.rand(samples, generator=generator) * 6.28).view(-1, 1, 1)
    x = torch.linspace(-1, 1, 16).view(1, 1, 16)
    y = torch.linspace(-1, 1, 16).view(1, 16, 1)
    angle = torch.where(
        targets[:, None, None] == 0,
        10 * y,
        torch.where(targets[:, None, None] == 1, 10 * x, 7 * (x + y)),
    )
    images = 0.5 + 0.4 * (angle + phase).sin()
    images += 0.08 * torch.randn(samples, 16, 16, generator=generator)
    return images.clamp(0, 1).unsqueeze(1), targets
