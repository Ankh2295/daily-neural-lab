import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    centers = (torch.rand(samples, 2, generator=generator) - 0.5) * 0.8
    radius = (0.25 + 0.35 * torch.rand(samples, generator=generator)).view(-1, 1, 1)
    x = torch.linspace(-1, 1, 16).view(1, 1, 16) - centers[:, 0, None, None]
    y = torch.linspace(-1, 1, 16).view(1, 16, 1) - centers[:, 1, None, None]
    clean = (x.square() + y.square() < radius.square()).float().unsqueeze(1)
    noisy = (clean + 0.4 * torch.randn(samples, 1, 16, 16, generator=generator)).clamp(0, 1)
    return noisy, clean
