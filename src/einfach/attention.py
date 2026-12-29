"""Attention and position encoding."""
import jax
import jax.numpy as jnp
from .core import module
from .nn import linear

def rope(x, base=10000.0):
    """Rotary position encoding for (batch, time, heads, head_dim)."""
    t, d = x.shape[1], x.shape[-1]
    if d % 2:
        raise ValueError("rope needs an even head size")
    angle = jnp.arange(t)[:, None] * base ** (-jnp.arange(0, d, 2) / d)
    cos, sin = jnp.cos(angle)[:, None], jnp.sin(angle)[:, None]
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

@module
def self_attention(x, heads=4, causal=False, rope=None):
    """Self-attention over (batch, time, dim)."""
    b, t, d = x.shape
    if d % heads:
        raise ValueError("dim must be divisible by heads")
    q, k, v = (linear(d, d, bias=False)(x).reshape(b, t, heads, d // heads)
               for _ in range(3))
    if rope is not None:
        q, k = rope(q), rope(k)
    mask = jnp.tril(jnp.ones((t, t), bool))[None, None] if causal else None
    y = jax.nn.dot_product_attention(q, k, v, mask=mask)
    return linear(d, d)(y.reshape(b, t, d))
