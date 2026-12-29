"""Layers."""
import jax
import jax.numpy as jnp
from jax.nn import (
    elu,
    gelu,
    leaky_relu,
    log_softmax,
    mish,
    relu,
    selu,
    sigmoid,
    silu,
    softmax,
    softplus,
    swish,
    tanh,
)

__all__ = [
    "batch_norm",
    "cnn",
    "conv1d",
    "conv2d",
    "dropout",
    "elu",
    "embedding",
    "flatten",
    "gelu",
    "layer_norm",
    "leaky_relu",
    "linear",
    "log_softmax",
    "max_pool",
    "mish",
    "relu",
    "selu",
    "sigmoid",
    "silu",
    "softmax",
    "softplus",
    "swish",
    "tanh",
]

from .core import get_buffer, is_training, module, next_key, param, scope

# Activations above are re-exported from jax.nn, so user code can write
# einfach.nn.relu / nn.gelu / nn.silu instead of reaching into jax.nn.

_lecun = jax.nn.initializers.lecun_normal()

_zeros = jax.nn.initializers.zeros

_ones = jax.nn.initializers.ones



@module
def embedding(ids, vocab, dim):
    """Look up a learned vector for each integer id."""
    return param("table", (vocab, dim), jax.nn.initializers.normal(0.02))[ids]

@module
def layer_norm(x, eps=1e-5):
    """Normalize over the last axis, with learned scale and bias."""
    mean, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    y = (x - mean) / jnp.sqrt(var + eps)
    return y * param("scale", x.shape[-1:], _ones) + param("bias", x.shape[-1:], _zeros)

@module
def batch_norm(x, momentum=0.9, eps=1e-5):
    """Normalize over all but the last axis; tracks running stats."""
    shape = x.shape[-1:]
    mean_avg, set_mean = get_buffer("mean", shape, jnp.zeros)
    var_avg, set_var = get_buffer("var", shape, jnp.ones)
    if is_training():
        axes = tuple(range(x.ndim - 1))
        mean, var = x.mean(axes), x.var(axes)
        set_mean(momentum * mean_avg + (1 - momentum) * mean)
        set_var(momentum * var_avg + (1 - momentum) * var)
    else:
        mean, var = mean_avg, var_avg
    y = (x - mean) / jnp.sqrt(var + eps)
    return y * param("scale", shape, _ones) + param("bias", shape, _zeros)

def dropout(x, rate):
    """Zero a fraction `rate` of values during training only."""
    if not is_training() or rate == 0:
        return x
    keep = jax.random.bernoulli(next_key(), 1 - rate, x.shape)
    return jnp.where(keep, x / (1 - rate), 0)

def linear(in_dim, out_dim, bias=True, name=None):
    """Dense layer from `in_dim` to `out_dim`: linear(2, 64)(x)."""
    def layer(x):
        if x.shape[-1] != in_dim:
            raise ValueError(f"linear expects {in_dim} inputs, got {x.shape[-1]}")
        with scope("linear", name):
            y = x @ param("w", (in_dim, out_dim), _lecun)
            return y + param("b", (out_dim,), _zeros) if bias else y
    return layer

def conv2d(in_dim, out_dim, kernel=3, stride=1, padding="SAME", name=None):
    """2D convolution on NHWC input, from `in_dim` to `out_dim` channels."""
    def layer(x):
        if x.shape[-1] != in_dim:
            raise ValueError(f"conv2d expects {in_dim} channels, got {x.shape[-1]}")
        with scope("conv2d", name):
            w = param("w", (kernel, kernel, in_dim, out_dim), _lecun)
            y = jax.lax.conv_general_dilated(
                x, w, (stride, stride), padding,
                dimension_numbers=("NHWC", "HWIO", "NHWC"))
            return y + param("b", (out_dim,), _zeros)
    return layer

def conv1d(in_dim, out_dim, kernel=3, stride=1, padding="SAME", name=None, groups=1):
    """1D convolution on (batch, time, channels) input, via lax.conv_general_dilated.

    `groups` splits channels for grouped/depthwise convs (groups=in_dim is depthwise).
    `padding` may be "SAME"/"VALID" or explicit [(left, right)] pairs (e.g. causal:
    [(kernel - 1, 0)]).
    """
    def layer(x):
        if x.shape[-1] != in_dim:
            raise ValueError(f"conv1d expects {in_dim} channels, got {x.shape[-1]}")
        with scope("conv1d", name):
            w = param("w", (kernel, in_dim // groups, out_dim), _lecun)
            y = jax.lax.conv_general_dilated(
                x, w, (stride,), padding,
                dimension_numbers=("NWC", "WIO", "NWC"),
                feature_group_count=groups)
            return y + param("b", (out_dim,), _zeros)
    return layer

def max_pool(size=2):
    """Max over non-overlapping size x size windows of NHWC input."""
    def layer(x):
        window = (1, size, size, 1)
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, window, window, "VALID")
    return layer

def flatten(x):
    """Keep the batch axis, merge the rest."""
    return x.reshape(x.shape[0], -1)

def cnn(x):
    """Small CNN classifier for (batch, 28, 28, 1) input -> (batch, 10) logits.

    Two parallel conv branches (3x3 and 1x1) merged channel-wise, then pooled
    and classified. Wrap it with @einfach.model to train it.
    """
    stem = max_pool(2)(relu(conv2d(1, 16)(x)))
    a = relu(conv2d(16, 16, kernel=3)(stem))
    b = relu(conv2d(16, 16, kernel=1)(stem))
    merged = jnp.concatenate([a, b], axis=-1)     # 32 channels
    h = flatten(max_pool(2)(merged))
    return linear(32 * 7 * 7, 10)(h)
