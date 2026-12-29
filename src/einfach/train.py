"""Models, gradients and updates."""
import copy
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .core import _Ctx, _run
from .losses import cross_entropy
from .optim import adamw


class State(NamedTuple):
    params: Any
    buffers: Any
    opt: Any
    key: Any
    step: Any

class Net:
    def __init__(self, model, loss=cross_entropy, opt=None, metrics=None):
        self.model, self.loss = model, loss
        self.optim = opt or adamw()
        self.metrics = metrics or {}
        self.state = None  # set by net(x) or fit
        self.step = jax.jit(self._step)
        self._jit_update = jax.jit(self._update)
        self.predict = jax.jit(self._predict)
        self.evaluate = jax.jit(self._evaluate)

    def __call__(self, x):
        """Predict, creating the weights on first use."""
        if self.state is None:
            self.state = self.init(x)
        return self.predict(self.state, x)

    def init(self, x, seed=0):
        """Create all state from one example batch."""
        init_key, run_key = jax.random.split(jax.random.key(seed))
        c = _Ctx({}, {}, init_key, training=False, init=True)
        _run(c, self.model, x)
        return State(c.params, c.buffers, self.optim.init(c.params),
                     run_key, jnp.zeros((), jnp.int32))

    def _apply(self, params, buffers, key, x, training):
        c = _Ctx(params, buffers, key, training, init=False)
        return _run(c, self.model, x), c.buffers

    def _grad(self, state, x, y):
        key = jax.random.fold_in(state.key, state.step)
        def loss_fn(p):
            out, buffers = self._apply(p, state.buffers, key, x, True)
            return self.loss(out, y), (out, buffers)
        (loss, (out, buffers)), grads = jax.value_and_grad(
            loss_fn, has_aux=True)(state.params)
        return loss, out, grads, buffers

    def _update(self, state, grads):
        updates, opt = self.optim.update(grads, state.opt, state.params)
        params = jax.tree.map(jnp.add, state.params, updates)
        return state._replace(params=params, opt=opt)

    def _step(self, state, x, y):
        loss, out, grads, buffers = self._grad(state, x, y)
        state = self._update(state, grads)
        logs = {"loss": loss, **{k: f(out, y) for k, f in self.metrics.items()}}
        return state._replace(buffers=buffers, step=state.step + 1), logs

    def _predict(self, state, x):
        return self._apply(state.params, state.buffers, state.key, x, False)[0]

    def _evaluate(self, state, x, y):
        out = self._predict(state, x)
        return {"loss": self.loss(out, y),
                **{k: f(out, y) for k, f in self.metrics.items()}}

    def fit(self, x, y, epochs=1, batch_size=32, state=None, val=None,
            seed=0, verbose=True):
        """The whole loop. Pass `state` to resume training."""
        if state is None:
            state = self.state
        if state is None:
            state = self.init(x[:batch_size], seed)
        n = len(x)
        size = min(batch_size, n)
        for epoch in range(epochs):
            key = jax.random.fold_in(jax.random.key(seed + 1), state.step)
            order = np.asarray(jax.random.permutation(key, n))
            history = []
            for i in range(0, n - size + 1, size):  # drops the ragged tail
                idx = order[i:i + size]
                state, logs = self.step(state, x[idx], y[idx])
                history.append(logs)
            if verbose:
                mean = {k: float(np.mean([h[k] for h in history])) for k in history[0]}
                if val is not None:
                    mean |= {f"val_{k}": float(v)
                             for k, v in self.evaluate(state, *val).items()}
                print(f"epoch {epoch + 1}: " +
                      "  ".join(f"{k}={v:.4f}" for k, v in mean.items()))
        self.state = state
        return state

def model(fn, **options):
    """Decorator: call the function directly; it also gets .fit()."""
    return Net(fn, **options)

def init(fn, rng, x, opt=None):
    """Create a State for a plain function `fn` from `rng` and one example batch.

    The returned State(params, buffers, opt, key, step) is a plain pytree
    you thread through grad/update yourself — no model object involved.
    `opt` defaults to AdamW and is only used to initialize the optimizer
    state stored in the State.
    """
    opt = opt or adamw()
    init_key, run_key = jax.random.split(rng)
    c = _Ctx({}, {}, init_key, training=False, init=True)
    _run(c, fn, x)
    return State(c.params, c.buffers, opt.init(c.params),
                 run_key, jnp.zeros((), jnp.int32))

def apply(fn, state, x):
    """Run a plain function `fn` in eval mode with `state`."""
    c = _Ctx(state.params, state.buffers, state.key, training=False, init=False)
    return _run(c, fn, x)

@functools.cache
def _compile_grad(fn, loss_fn):
    @jax.jit
    def run(params, buffers, key, x, y):
        def total(p):
            c = _Ctx(p, buffers, key, training=True, init=False)
            out = _run(c, fn, x)
            return loss_fn(out, y), c.buffers
        (loss, new), grads = jax.value_and_grad(total, has_aux=True)(params)
        return loss, grads, new
    return run

def grad(loss_fn):
    """Object form: loss, grads = einfach.grad(loss_fn)(model, (x, y))
    State form: loss, grads, state = einfach.grad(loss_fn)(fn, state, x, y)
    (buffers/step are carried into the returned state; params untouched)."""
    def grad_fn(model, *batch):
        if len(batch) == 3 and isinstance(batch[0], State):
            fn, state, x, y = model, batch[0], batch[1], batch[2]
            key = jax.random.fold_in(state.key, state.step)
            loss, grads, buffers = _compile_grad(fn, loss_fn)(
                state.params, state.buffers, key, x, y)
            return loss, grads, state._replace(buffers=buffers, step=state.step + 1)
        x, y = batch[0] if len(batch) == 1 else batch
        if model.state is None:
            model.state = model.init(x)
        s = model.state
        key = jax.random.fold_in(s.key, s.step)
        loss, grads, buffers = _compile_grad(model.model, loss_fn)(
            s.params, s.buffers, key, x, y)
        model.state = s._replace(buffers=buffers, step=s.step + 1)
        return loss, grads
    return grad_fn

def update(model, grads, optimizer):
    """Object form: return a new model with updated weights; `model` keeps
    its own. State form: return a new State with updated params/opt.
    Create the optimizer once: a different one starts with fresh state."""
    if isinstance(model, State):
        updates, new_opt = optimizer.update(grads, model.opt, model.params)
        params = jax.tree.map(jnp.add, model.params, updates)
        return model._replace(params=params, opt=new_opt)
    if model.state is None:
        raise RuntimeError("call einfach.grad(loss_fn)(model, x, y) before update")
    state = model.state
    if optimizer is model.optim:
        new = copy.copy(model)  # shares the compiled functions
    else:
        new = Net(model.model, model.loss, optimizer, model.metrics)
        state = state._replace(opt=optimizer.init(state.params))
    new.state = new._jit_update(state, grads)
    return new
