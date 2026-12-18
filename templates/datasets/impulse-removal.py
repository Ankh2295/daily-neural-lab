import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    time = torch.linspace(-1, 1, 32).unsqueeze(0)
    center = (torch.rand(samples, 1, generator=generator) - 0.5) * 1.2
    width = 0.1 + 0.2 * torch.rand(samples, 1, generator=generator)
    amplitude = 0.5 + 0.5 * torch.rand(samples, 1, generator=generator)
    clean = amplitude * (-0.5 * ((time - center) / width).square()).exp()
    spikes = torch.rand(samples, 32, generator=generator) < 0.1
    noisy = clean + spikes * 1.3 * torch.randn(samples, 32, generator=generator)
    return noisy, clean
