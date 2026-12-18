import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    bits = torch.randint(0, 2, (samples, 6), generator=generator)
    targets = ((bits[:, 0] ^ bits[:, 1]) & (bits[:, 2] | bits[:, 3])) ^ (bits[:, 4] & bits[:, 5])
    inputs = bits.float() * 2 - 1 + 0.1 * torch.randn(samples, 6, generator=generator)
    return inputs, targets
