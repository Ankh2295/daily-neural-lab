import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, 4, (samples,), generator=generator)
    centers = (torch.rand(samples, 2, generator=generator) - 0.5) * 0.2
    radius = (0.5 + 0.25 * torch.rand(samples, generator=generator)).view(-1, 1, 1)
    x = torch.linspace(-1, 1, 16).view(1, 1, 16) - centers[:, 0, None, None]
    y = torch.linspace(-1, 1, 16).view(1, 16, 1) - centers[:, 1, None, None]
    distance = (x.square() + y.square()).sqrt()
    quadrant = (x >= 0).long() * 2 + (y >= 0).long()
    mask = ((distance - radius).abs() < 0.12) & (quadrant != targets[:, None, None])
    images = mask.float() + 0.08 * torch.randn(samples, 16, 16, generator=generator)
    return images.clamp(0, 1).unsqueeze(1), targets
