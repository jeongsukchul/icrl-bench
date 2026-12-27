"""RMA adapters for causal observation-action histories."""

from operator import index

from flax import linen as nn

from icrl_bench.rma.context import simnorm
from icrl_bench.rma.models import HISTORY, LATENT, PAIR, StudentPolicy, validate_history_length


def adapter_architecture(params):
    return "temporal_cnn" if "TemporalReadout" in params["params"] else "mlp"


def adapter_frame_widths(params):
    if adapter_architecture(params) != "temporal_cnn":
        return None
    layers = params["params"]
    count = sum(name.startswith("FrameDense_") for name in layers)
    return tuple(layers[f"FrameDense_{layer}"]["kernel"].shape[-1] for layer in range(count))


def _history_layer(params):
    if adapter_architecture(params) == "temporal_cnn":
        return "TemporalReadout", params["params"]["TemporalConv_2"]["kernel"].shape[-1]
    return "Dense_0", PAIR


def adapter_history_length(params):
    name, features_per_step = _history_layer(params)
    steps, remainder = divmod(params["params"][name]["kernel"].shape[0], features_per_step)
    if remainder:
        raise ValueError("Adapter history weights must contain complete time steps")
    return validate_history_length(steps)


def trim_adapter_history(params, history_length):
    """Warm start with the weights on the newest observation/action pairs."""
    steps = validate_history_length(history_length)
    original = adapter_history_length(params)
    if original < steps:
        raise ValueError(f"A {original}-step adapter cannot initialize a {steps}-step adapter")
    if original == steps:
        return params
    name, features_per_step = _history_layer(params)
    layer = dict(params["params"][name])
    layer["kernel"] = layer["kernel"][-steps * features_per_step :]
    return dict(params, params={**params["params"], name: layer})


class MLPAdaptationModule(nn.Module):
    """Map a fixed causal window to a context estimate."""

    history_length: int = HISTORY
    simnorm_dim: int | None = None

    @nn.compact
    def __call__(self, history):
        steps = validate_history_length(self.history_length)
        if history.shape[-2:] != (steps, PAIR):
            raise ValueError(f"Exactly {steps} preceding observation/action pairs required")
        x = history.reshape(history.shape[:-2] + (steps * PAIR,))
        x = nn.elu(nn.Dense(256)(x))
        x = nn.elu(nn.Dense(128)(x))
        logits = nn.Dense(LATENT)(x)
        return simnorm(logits, self.simnorm_dim) if self.simnorm_dim is not None else logits


class TemporalCNNAdaptationModule(nn.Module):
    """Embed each pair with shared weights, then convolve across past time steps."""

    history_length: int = HISTORY
    simnorm_dim: int | None = None
    frame_widths: tuple[int, ...] = (32, 32)

    @nn.compact
    def __call__(self, history):
        steps = validate_history_length(self.history_length)
        if history.shape[-2:] != (steps, PAIR):
            raise ValueError(f"Exactly {steps} preceding observation/action pairs required")
        x = history
        for layer, width in enumerate(self.frame_widths):
            x = nn.elu(nn.Dense(width, name=f"FrameDense_{layer}")(x))
        for index in range(3):
            x = nn.elu(nn.Conv(32, (3,), padding="SAME", name=f"TemporalConv_{index}")(x))
        x = x.reshape(history.shape[:-2] + (steps * 32,))
        logits = nn.Dense(LATENT, name="TemporalReadout")(x)
        return simnorm(logits, self.simnorm_dim) if self.simnorm_dim is not None else logits


def make_adapter(architecture, *, history_length=HISTORY, simnorm_dim=None, frame_widths=None):
    if architecture == "mlp":
        if frame_widths is not None:
            raise ValueError("Frame MLP widths apply to the temporal CNN adapter")
        return MLPAdaptationModule(history_length=history_length, simnorm_dim=simnorm_dim)
    if architecture != "temporal_cnn":
        raise ValueError("student.adapter_architecture must be 'mlp' or 'temporal_cnn'")
    widths = (32, 32) if frame_widths is None else tuple(index(width) for width in frame_widths)
    if not widths or min(widths) < 1:
        raise ValueError("Frame MLP widths must be positive integers")
    return TemporalCNNAdaptationModule(history_length=history_length, simnorm_dim=simnorm_dim, frame_widths=widths)


class MLPStudentPolicy(StudentPolicy):
    """Use the frozen teacher motor with the context predicted by an MLP."""

    def __init__(self, teacher, adapter=None, *, history_length=HISTORY):
        if adapter is None:
            adapter = MLPAdaptationModule(history_length=history_length, simnorm_dim=teacher.simnorm_dim)
        super().__init__(teacher, adapter, history_length=history_length)
