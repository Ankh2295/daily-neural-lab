from torch import nn


class SequenceModel(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.encoder = nn.GRU(spec["input_shape"][-1], 32, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, spec["outputs"]))

    def forward(self, inputs):
        output, _ = self.encoder(inputs)
        return self.head(output[:, -1])


def build_model(spec):
    return SequenceModel(spec)
