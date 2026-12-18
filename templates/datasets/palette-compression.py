import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    basis = 0.6 * torch.randn(4, 32, generator=torch.Generator().manual_seed(7))
    latent = torch.rand(samples, 4, generator=generator) * 2 - 1
    palette = (latent @ basis).tanh()
    return palette, palette.clone()
