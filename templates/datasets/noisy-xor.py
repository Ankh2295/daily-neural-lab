import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (samples, 2), generator=generator)
    inputs = bits.float() * 2 - 1 + 0.12 * torch.randn(samples, 2, generator=generator)
    targets = bits[:, 0] ^ bits[:, 1]
    return inputs, targets
