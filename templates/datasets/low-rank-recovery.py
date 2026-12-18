import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    basis = 0.5 * torch.randn(3, 32, generator=torch.Generator().manual_seed(11))
    clean = 0.4 * torch.randn(samples, 3, generator=generator) @ basis
    noisy = clean + 0.25 * torch.randn(samples, 32, generator=generator)
    return noisy, clean
