import torch


def make_dataset(samples, seed):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(samples, 3, generator=generator)
    linear_rgb = torch.where(inputs <= 0.04045, inputs / 12.92, ((inputs + 0.055) / 1.055).pow(2.4))
    luminance = linear_rgb @ torch.tensor([0.2126, 0.7152, 0.0722])
    return inputs, (luminance >= 0.3).long()
