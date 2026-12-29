"""Batching."""
import jax
import jax.numpy as jnp


def batches(data, size, seed=None):
    """Yield (x, y) batches from a (x, y) tuple. Pass `seed` to shuffle."""
    n = len(data[0])
    if any(len(a) != n for a in data):
        raise ValueError("all arrays in data must have the same length")
    order = (jnp.arange(n) if seed is None
             else jax.random.permutation(jax.random.key(seed), n))
    for i in range(0, n, size):
        idx = order[i:i + size]
        yield tuple(a[idx] for a in data)
