import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    radius = 0.2 + 0.4 * torch.rand(samples, 1, generator=generator)
    centers = (torch.rand(samples, 2, generator=generator) - 0.5) * 0.6
    x = torch.linspace(-1, 1, 16).view(1, 1, 16) - centers[:, 0, None, None]
    y = torch.linspace(-1, 1, 16).view(1, 16, 1) - centers[:, 1, None, None]
    images = (x.square() + y.square() < radius[:, :, None].square()).float()
    images += 0.06 * torch.randn(samples, 16, 16, generator=generator)
    return images.clamp(0, 1).unsqueeze(1), radius
