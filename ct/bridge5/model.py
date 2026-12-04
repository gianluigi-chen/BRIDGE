"""A small CPU-trainable image/text head with explicit shared/private parameters."""
import numpy as np
from scipy.special import expit


def copy_weights(weights):
    return {name: value.copy() for name, value in weights.items()}


FUSIONS = ("concat", "concat_product")


def initialize(image_dim, text_dim, hidden, bottleneck, seed, fusion="concat"):
    """fusion="concat": [image, text] as in the original package.
    fusion="concat_product": [image, text, image*text]; the elementwise product of the two
    projected vectors lets the head compare the modalities directly (needed when the label
    depends on whether a report matches an image)."""
    if fusion not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}")
    rng = np.random.default_rng(seed)

    def matrix(n_in, n_out):
        return (rng.normal(size=(n_in, n_out)) / np.sqrt(n_in)).astype(np.float32)

    width = 3 if fusion == "concat_product" else 2
    shared = {"image_w": matrix(image_dim, hidden), "image_b": np.zeros(hidden, np.float32),
              "text_w": matrix(text_dim, hidden), "text_b": np.zeros(hidden, np.float32),
              "fusion_w": matrix(width * hidden, hidden), "fusion_b": np.zeros(hidden, np.float32),
              "out_w": matrix(hidden, 1), "out_b": np.zeros(1, np.float32)}
    private = {"down_w": matrix(hidden, bottleneck), "down_b": np.zeros(bottleneck, np.float32),
               "up_w": np.zeros((bottleneck, hidden), np.float32),
               "up_b": np.zeros(hidden, np.float32)}
    return shared, private


def _uses_product(shared):
    return shared["fusion_w"].shape[0] == 3 * shared["image_w"].shape[1]


def _forward(image, text, shared, private):
    im = np.tanh(image @ shared["image_w"] + shared["image_b"])
    tx = np.tanh(text @ shared["text_w"] + shared["text_b"])
    parts = (im, tx, im * tx) if _uses_product(shared) else (im, tx)
    joined = np.concatenate(parts, axis=1)
    fused = np.tanh(joined @ shared["fusion_w"] + shared["fusion_b"])
    down = np.tanh(fused @ private["down_w"] + private["down_b"])
    features = fused + down @ private["up_w"] + private["up_b"]
    logits = (features @ shared["out_w"] + shared["out_b"]).reshape(-1)
    return logits, (im, tx, joined, fused, down, features)


def predict(image, text, shared, private):
    return expit(_forward(image, text, shared, private)[0].astype(np.float64))


def gradients(image, text, labels, shared, private):
    logits, (im, tx, joined, fused, down, features) = _forward(image, text, shared, private)
    dlogit = ((expit(logits) - labels) / len(labels)).reshape(-1, 1)
    gs = {"out_w": features.T @ dlogit, "out_b": dlogit.sum(axis=0)}
    df = dlogit @ shared["out_w"].T
    gp = {"up_w": down.T @ df, "up_b": df.sum(axis=0)}
    dd = (df @ private["up_w"].T) * (1 - down * down)
    gp.update(down_w=fused.T @ dd, down_b=dd.sum(axis=0))
    dz = (df + dd @ private["down_w"].T) * (1 - fused * fused)
    gs.update(fusion_w=joined.T @ dz, fusion_b=dz.sum(axis=0))
    d_joined = dz @ shared["fusion_w"].T
    if _uses_product(shared):
        di, dt, dp = np.hsplit(d_joined, 3)
        di = di + dp * tx
        dt = dt + dp * im
    else:
        di, dt = np.hsplit(d_joined, 2)
    di *= 1 - im * im
    dt *= 1 - tx * tx
    gs.update(image_w=image.T @ di, image_b=di.sum(axis=0),
              text_w=text.T @ dt, text_b=dt.sum(axis=0))
    return gs, gp


class AdamW:
    """Decoupled weight decay for matrices and clipping over both partitions."""
    def __init__(self, lr, wd, clip=5.0):
        self.lr, self.wd, self.clip = lr, wd, clip
        self.first, self.second, self.step = {}, {}, 0

    def update(self, parameters, grads):
        norm = np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
        if not np.isfinite(norm):
            raise ValueError("Non-finite optimization gradient")
        scale = min(1.0, self.clip / max(norm, 1e-12))
        self.step += 1
        for key, weight in parameters.items():
            g = grads[key] * scale
            if key not in self.first:
                self.first[key] = np.zeros_like(weight)
                self.second[key] = np.zeros_like(weight)
            m, v = self.first[key], self.second[key]
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            if weight.ndim > 1:
                weight *= 1 - self.lr * self.wd
            weight -= self.lr * (m / (1 - 0.9 ** self.step)) / (
                np.sqrt(v / (1 - 0.999 ** self.step)) + 1e-8)


def train_epoch(data, shared, private, optimizer, batch_size, seed, reference=None, mu=0.0):
    image, text, labels = data
    order = np.random.default_rng(seed).permutation(len(labels))
    for first in range(0, len(labels), batch_size):
        ix = order[first:first + batch_size]
        gs, gp = gradients(image[ix], text[ix], labels[ix], shared, private)
        if mu:
            for key, grad in {**gs, **gp}.items():
                if key in reference:
                    weight = shared[key] if key in shared else private[key]
                    grad += mu * (weight - reference[key])
        optimizer.update({**shared, **private}, {**gs, **gp})
