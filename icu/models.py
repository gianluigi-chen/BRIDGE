"""Structured-stream classifier with optional latent reconstruction and a private residual."""
import torch
from torch import nn


def block(source, target):
    return nn.Sequential(nn.Linear(source, target), nn.LayerNorm(target),
                         nn.GELU(), nn.Dropout(.1))


def combine(embeddings, available):
    observed = embeddings * available[:, :, None]
    return torch.cat((observed.flatten(start_dim=1), available), dim=1)


class Completion(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.predict = nn.Sequential(block(count * 65, 128), block(128, 64),
                                     nn.Linear(64, count * 64))

    def forward(self, embeddings, available):
        estimate = self.predict(combine(embeddings, available)).reshape_as(embeddings)
        return torch.where(available[:, :, None].bool(), embeddings, estimate), estimate


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Linear(128, 32), nn.GELU(), nn.Linear(32, 128))
        self.normalize = nn.LayerNorm(128)

    def forward(self, features):
        return self.normalize(features + self.residual(features))


class Classifier(nn.Module):
    def __init__(self, widths, augmented):
        super().__init__()
        self.streams = nn.ModuleList(
            nn.Sequential(block(width, 128), block(128, 64)) for width in widths)
        self.fuse = block(len(widths) * 65, 128)
        self.completion = Completion(len(widths)) if augmented else None
        self.adapter = Adapter() if augmented else None
        self.classify = nn.Sequential(block(128, 64), nn.Linear(64, 1))

    def shared_state(self):
        return {key: value.clone() for key, value in self.state_dict().items()
                if not key.startswith("adapter.")}

    def load_shared(self, values):
        current = self.state_dict()
        private = {k: v for k, v in current.items() if k.startswith("adapter.")}
        if set(values) != set(current) - set(private):
            raise ValueError("Unexpected shared state keys")
        self.load_state_dict({**values, **private})

    def forward(self, streams, mask, return_recon=False):
        encoded = torch.stack([net(x) for net, x in zip(self.streams, streams)], 1)
        estimate = None
        if self.completion is None:
            fused_input = combine(encoded, mask)
        else:
            full, estimate = self.completion(encoded, mask)
            fused_input = combine(full, torch.ones_like(mask))
        features = self.fuse(fused_input)
        if self.adapter is not None:
            features = self.adapter(features)
        prediction = self.classify(features).flatten()
        return (prediction, encoded, estimate) if return_recon else prediction


def build_model(stream_dims, method):
    if method not in ("bridge", "local", "fedprox"):
        raise ValueError("Unknown training arm")
    return Classifier(stream_dims, method == "bridge")
