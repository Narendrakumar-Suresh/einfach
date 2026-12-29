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


def _attend(query, key, value, is_causal):
    """Scaled dot-product attention over (batch, time, heads, head_dim).

    Fewer KV heads (GQA) are repeated so each KV head serves its group of
    query heads. is_causal=True masks future positions; False is bidirectional.
    """
    if key.shape[2] != query.shape[2]:
        if query.shape[2] % key.shape[2]:
            raise ValueError("query heads must be divisible by KV heads")
        repeats = query.shape[2] // key.shape[2]
        key = jnp.repeat(key, repeats, axis=2)
        value = jnp.repeat(value, repeats, axis=2)
    return jax.nn.dot_product_attention(query, key, value, is_causal=is_causal)


def _project(query, kv, heads, n_kv_heads, is_causal, rope_fn, head_dim=None):
    b, tq, dq = query.shape
    _, tk, dkv = kv.shape
    if heads < 1 or n_kv_heads < 1:
        raise ValueError("heads and n_kv_heads must be positive")
    if heads % n_kv_heads:
        raise ValueError("heads must be divisible by n_kv_heads (GQA groups)")
    if dq % heads:
        raise ValueError("query dim must be divisible by heads")
    dh = head_dim or dq // heads
    q = linear(dq, heads * dh, bias=False)(query).reshape(b, tq, heads, dh)
    k = linear(dkv, n_kv_heads * dh, bias=False)(kv).reshape(b, tk, n_kv_heads, dh)
    v = linear(dkv, n_kv_heads * dh, bias=False)(kv).reshape(b, tk, n_kv_heads, dh)
    if rope_fn is not None:
        q, k = rope_fn(q), rope_fn(k)
    y = _attend(q, k, v, is_causal)
    return linear(heads * dh, dq)(y.reshape(b, tq, heads * dh))


@module
def multi_head_attention(query, kv, heads=4, n_kv_heads=None, is_causal=True,
                         rope=None, head_dim=None):
    """Multi-head attention over query (batch, tq, dq) attending to
    kv (batch, tk, dkv), returning (batch, tq, dq).

    heads is the number of query heads; n_kv_heads the number of key/value
    heads (None means heads, i.e. standard MHA; smaller gives GQA).
    is_causal=True applies a causal mask, False is bidirectional.
    """
    return _project(query, kv, heads, n_kv_heads or heads, is_causal, rope, head_dim)


@module
def self_attention(x, heads=4, n_kv_heads=None, is_causal=True, rope=None,
                   head_dim=None):
    """Self-attention over (batch, time, dim); see multi_head_attention."""
    return _project(x, x, heads, n_kv_heads or heads, is_causal, rope, head_dim)
