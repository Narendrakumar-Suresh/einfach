"""Optimizers. Any optax optimizer works too."""
from collections.abc import Callable
from typing import NamedTuple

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
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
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

def adam(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    """Adam (AdamW without weight decay)."""
    return adamw(lr, b1=b1, b2=b2, eps=eps, weight_decay=0.0)

def momentum(lr=1e-2, momentum=0.9, nesterov=False):
    """Momentum SGD, optionally with Nesterov lookahead."""
    if not nesterov:
        return sgd(lr, momentum=momentum)
    def init(p):
        return jax.tree.map(jnp.zeros_like, p)
    def update(g, v, p=None):
        v = jax.tree.map(lambda v, g: momentum * v + g, v, g)
        def step(v, g):
            return -lr * (g + momentum * v)
        return jax.tree.map(step, v, g), v
    return Optimizer(init, update)

def adagrad(lr=1e-2, eps=1e-8, init_acc=0.1):
    """Adagrad: per-coordinate learning rates from accumulated squared grads."""
    def init(p):
        return jax.tree.map(lambda p: jnp.full_like(p, init_acc), p)
    def update(g, acc, p=None):
        acc = jax.tree.map(lambda a, g: a + g * g, acc, g)
        return jax.tree.map(lambda a, g: -lr * g / (jnp.sqrt(a) + eps), acc, g), acc
    return Optimizer(init, update)

def adadelta(lr=1.0, rho=0.95, eps=1e-6):
    """Adadelta: adaptive rates from running grad/update window estimates."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros()
    def update(g, state, p=None):
        acc_g, acc_u = state
        acc_g = jax.tree.map(lambda a, g: rho * a + (1 - rho) * g * g, acc_g, g)
        def delta(a_g, a_u, g):
            return jnp.sqrt(a_u + eps) / jnp.sqrt(a_g + eps) * g
        d = jax.tree.map(delta, acc_g, acc_u, g)
        acc_u = jax.tree.map(lambda a, d: rho * a + (1 - rho) * d * d, acc_u, d)
        return jax.tree.map(lambda d: -lr * d, d), (acc_g, acc_u)
    return Optimizer(init, update)

def rmsprop(lr=1e-3, decay=0.9, eps=1e-8, centered=False):
    """RMSProp, optionally centered (subtracts the running mean)."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return (zeros(), zeros()) if centered else zeros()
    def update(g, state, p=None):
        if centered:
            mu, nu = state
            mu = jax.tree.map(lambda m, g: decay * m + (1 - decay) * g, mu, g)
            nu = jax.tree.map(lambda n, g: decay * n + (1 - decay) * g * g, nu, g)
            def step(g, m, n):
                var = jnp.maximum(n - m * m, 0.0)
                return -lr * g / (jnp.sqrt(var) + eps)
            return jax.tree.map(step, g, mu, nu), (mu, nu)
        nu = jax.tree.map(lambda n, g: decay * n + (1 - decay) * g * g, state, g)
        return jax.tree.map(lambda n, g: -lr * g / (jnp.sqrt(n) + eps), nu, g), nu
    return Optimizer(init, update)

def lion(lr=1e-3, b1=0.9, b2=0.99, weight_decay=0.0):
    """Lion: sign-based update from an interpolated momentum estimate."""
    def init(p):
        return jax.tree.map(jnp.zeros_like, p)
    def update(g, m, p):
        c = jax.tree.map(lambda m, g: jnp.sign(b1 * m + (1 - b1) * g), m, g)
        m = jax.tree.map(lambda m, g: b2 * m + (1 - b2) * g, m, g)
        def step(c, p):
            return -lr * (c + weight_decay * p)
        return jax.tree.map(step, c, p), m
    return Optimizer(init, update)

def nadam(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
    """Nesterov-accelerated Adam."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros(), jnp.zeros((), jnp.int32)
    def update(g, s, p):
        m, v, t = s
        t = t + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        def step(m, v, g, p):
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            nest = b1 * m_hat + (1 - b1) * (g / (1 - b1**t))
            decay = weight_decay * p if p.ndim > 1 else 0
            return -lr * (nest / (jnp.sqrt(v_hat) + eps) + decay)
        return jax.tree.map(step, m, v, g, p), (m, v, t)
    return Optimizer(init, update)

def radam(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
    """Rectified Adam: variance rectification early in training."""
    rho_inf = 2.0 / (1.0 - b2) - 1.0
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros(), jnp.zeros((), jnp.int32)
    def update(g, s, p):
        m, v, t = s
        t = t + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        def step(m, v, p):
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            rho = rho_inf - 2.0 * t * b2**t / (1.0 - b2**t)
            r = jnp.sqrt(((rho - 4) * (rho - 2) * rho_inf)
                         / ((rho_inf - 4) * (rho_inf - 2) * rho))
            coeff = jnp.where(rho > 5, r / (jnp.sqrt(v_hat) + eps), 1.0)
            decay = weight_decay * p if p.ndim > 1 else 0
            return -lr * (m_hat * coeff + decay)
        return jax.tree.map(step, m, v, p), (m, v, t)
    return Optimizer(init, update)

def yogi(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
    """Yogi: Adam with a sign-based second-moment update (more stable early)."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros(), jnp.zeros((), jnp.int32)
    def update(g, s, p):
        m, v, t = s
        t = t + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: v - (1 - b2) * jnp.sign(v - g * g) * (g * g), v, g)
        def step(m, v, p):
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            decay = weight_decay * p if p.ndim > 1 else 0
            return -lr * (m_hat / (jnp.sqrt(v_hat) + eps) + decay)
        return jax.tree.map(step, m, v, p), (m, v, t)
    return Optimizer(init, update)

def novograd(lr=1e-3, b1=0.9, b2=0.25, eps=1e-8, weight_decay=0.0):
    """NovoGrad: layer-wise squared-grad norm (scalar v per tensor)."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        def zero_scalars():
            return jax.tree.map(lambda x: jnp.zeros((), x.dtype), p)
        return zeros(), zero_scalars()
    def update(g, s, p):
        m, v = s
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * jnp.sum(g * g), v, g)
        m = jax.tree.map(
            lambda m, g, v, p: b1 * m + g / (jnp.sqrt(v) + eps) + weight_decay * p,
            m, g, v, p)
        return jax.tree.map(lambda m: -lr * m, m), (m, v)
    return Optimizer(init, update)

def lamb(lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01):
    """LAMB: Adam direction scaled by per-tensor trust ratio ||p|| / ||u||."""
    def init(p):
        def zeros():
            return jax.tree.map(jnp.zeros_like, p)
        return zeros(), zeros(), jnp.zeros((), jnp.int32)
    def update(g, s, p):
        m, v, t = s
        t = t + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        def step(m, v, p):
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            u = m_hat / (jnp.sqrt(v_hat) + eps) + weight_decay * p
            trust = jnp.linalg.norm(p) / (jnp.linalg.norm(u) + eps)
            return -lr * trust * u
        return jax.tree.map(step, m, v, p), (m, v, t)
    return Optimizer(init, update)

def lars(lr=1e-2, momentum=0.9, weight_decay=0.0, eps=1e-8):
    """LARS: SGD/momentum scaled by per-tensor trust ratio ||p|| / ||g||."""
    def init(p):
        return jax.tree.map(jnp.zeros_like, p)
    def update(g, vel, p):
        grads = jax.tree.map(lambda g, p: g + weight_decay * p, g, p)
        def trust(p, g):
            return jnp.linalg.norm(p) / (jnp.linalg.norm(g) + eps)
        trusts = jax.tree.map(trust, p, grads)
        vel = jax.tree.map(lambda v, g: momentum * v + g, vel, grads)
        updates = jax.tree.map(lambda v, t: -lr * t * v, vel, trusts)
        return updates, vel
    return Optimizer(init, update)

def sm3(lr=1e-3, eps=1e-8):
    """SM3 (simplified): memory-efficient accumulators.

    2-D params keep row/column max accumulators (acc = min of the two);
    other ranks keep a full elementwise max accumulator. Params are a dict.
    """
    def init(params):
        state = {}
        for k, p in params.items():
            if p.ndim == 2:
                state[k] = (jnp.zeros((p.shape[0], 1), p.dtype),
                            jnp.zeros((1, p.shape[1]), p.dtype))
            else:
                state[k] = (jnp.zeros_like(p),)
        return state
    def update(grads, state, params):
        updates, new_state = {}, {}
        for k, g in grads.items():
            p = params[k]
            if p.ndim == 2:
                row, col = state[k]
                g2 = g * g
                row = jnp.maximum(row, jnp.max(g2, axis=1, keepdims=True))
                col = jnp.maximum(col, jnp.max(g2, axis=0, keepdims=True))
                acc = jnp.minimum(row, col)
                new_state[k] = (row, col)
            else:
                acc = jnp.maximum(state[k][0], g * g)
                new_state[k] = (acc,)
            updates[k] = -lr * g / (jnp.sqrt(acc) + eps)
        return updates, new_state
    return Optimizer(init, update)

def lookahead(sync_period=5, slow_step_size=0.5, inner=None):
    """Lookahead wrapper: every sync_period inner steps, slow weights move
    slow_step_size of the way toward the fast weights and fast resets to slow
    (inner optimizer state resets on sync). Params are a dict.
    """
    inner = inner or adamw()
    def init(p):
        return inner.init(p), p, jnp.zeros((), jnp.int32)
    def update(g, state, p):
        inner_state, slow, steps = state
        steps = steps + 1
        updates, inner_state = inner.update(g, inner_state, p)
        fast = jax.tree.map(jnp.add, p, updates)
        def do_sync(_):
            slow_new = jax.tree.map(lambda s, f: s + slow_step_size * (f - s), slow, fast)
            return slow_new, inner.init(slow_new)
        def do_nothing(_):
            return slow, inner_state
        slow_new, inner_state = jax.lax.cond(
            steps % sync_period == 0, do_sync, do_nothing, operand=None)
        synced = steps % sync_period == 0
        final = jax.tree.map(lambda s, f: jnp.where(synced, s, f), slow_new, fast)
        final_updates = jax.tree.map(lambda f, p_: f - p_, final, p)
        return final_updates, (inner_state, slow_new, steps)
    return Optimizer(init, update)
