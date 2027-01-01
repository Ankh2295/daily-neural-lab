import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    targets = (torch.rand(samples, 2, generator=generator) - 0.5) * 1.2
    x = torch.linspace(-1, 1, 16).view(1, 1, 16) - targets[:, 0, None, None]
    y = torch.linspace(-1, 1, 16).view(1, 16, 1) - targets[:, 1, None, None]
    images = (x.square() + y.square() < 0.25**2).float()
    images += 0.06 * torch.randn(samples, 16, 16, generator=generator)
    return images.clamp(0, 1).unsqueeze(1), targets
