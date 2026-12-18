import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (samples, 2), generator=generator)
    images = 0.04 * torch.randn(samples, 1, 16, 16, generator=generator)
    images[:, 0, 2:6, 2:6] += bits[:, 0, None, None].float() * 0.7 + 0.1
    images[:, 0, 10:14, 10:14] += bits[:, 1, None, None].float() * 0.7 + 0.1
    return images.clamp(0, 1), bits[:, 0] ^ bits[:, 1]
