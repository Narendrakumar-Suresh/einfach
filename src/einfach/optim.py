"""Optimizers. Any optax optimizer works too."""
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp

class Optimizer(NamedTuple):
    """Same interface as optax, so any optax optimizer also works."""
    init: Callable
    update: Callable

def sgd(lr=1e-2, momentum=0.0):
    """SGD with optional momentum."""
    def init(p):
        return jax.tree.map(jnp.zeros_like, p)
    def update(g, v, p=None):
        v = jax.tree.map(lambda v, g: momentum * v + g, v, g)
        return jax.tree.map(lambda v: -lr * v, v), v
    return Optimizer(init, update)

def adamw(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
    """Adam with decoupled weight decay (matrices only)."""
    def init(p):
        zeros = lambda: jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros(), jnp.zeros((), jnp.int32)
    def update(g, s, p):
        m, v, t = s
        t = t + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        def step(m, v, p):
            u = (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
            decay = weight_decay * p if p.ndim > 1 else 0
            return -lr * (u + decay)
        return jax.tree.map(step, m, v, p), (m, v, t)
    return Optimizer(init, update)

def _orthogonalize(g, steps=5):
    """Newton-Schulz step used by Muon."""
    x = g.reshape(-1, g.shape[-1])
    fan_in, fan_out = x.shape
    tall = fan_in > fan_out
    x = x.T if tall else x
    x = x / (jnp.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    x = x.T if tall else x
    return x.reshape(g.shape) * max(1.0, fan_out / fan_in) ** 0.5

def muon(lr=3e-3, adam_lr=3e-4, momentum=0.95, weight_decay=0.01):
    """Muon for weight matrices; AdamW for vectors and embedding tables."""
    adam = adamw(adam_lr, weight_decay=weight_decay)
    def use_muon(name, p):
        return p.ndim >= 2 and not name.endswith("/table")
    def init(params):
        buf = {k: jnp.zeros_like(p) for k, p in params.items() if use_muon(k, p)}
        rest = {k: p for k, p in params.items() if k not in buf}
        return buf, adam.init(rest)
    def update(grads, state, params):
        buf, adam_state = state
        rest = [k for k in params if k not in buf]
        updates, adam_state = adam.update(
            {k: grads[k] for k in rest}, adam_state, {k: params[k] for k in rest})
        new = {}
        for k, v in buf.items():
            new[k] = momentum * v + (1 - momentum) * grads[k]
            nesterov = momentum * new[k] + (1 - momentum) * grads[k]
            updates[k] = -lr * (_orthogonalize(nesterov) + weight_decay * params[k])
        return updates, (new, adam_state)
    return Optimizer(init, update)
