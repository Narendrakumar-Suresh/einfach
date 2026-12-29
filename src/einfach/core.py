"""Where state lives. Layers use these to create and read weights."""
import contextlib
import functools
import threading
import zlib

import jax

_local = threading.local()

class _Ctx:
    def __init__(self, params, buffers, key, training, init):
        self.params, self.buffers = dict(params), dict(buffers)
        self.key, self.training, self.init = key, training, init
        self.path, self.counts, self.rngs, self.used = [], {}, 0, set()

    def unique(self, kind):
        parent = "/".join(self.path)
        n = self.counts.get((parent, kind), 0)
        self.counts[(parent, kind)] = n + 1
        return f"{kind}_{n}"

def _ctx():
    if getattr(_local, "ctx", None) is None:
        raise RuntimeError("einfach layers only work inside a model run by einfach")
    return _local.ctx

def _run(ctx, fn, x):
    previous, _local.ctx = getattr(_local, "ctx", None), ctx
    try:
        return fn(x)
    finally:
        _local.ctx = previous

@contextlib.contextmanager
def scope(kind, name=None):
    """Namespace for weights. Pass the same `name` twice to share them."""
    c = _ctx()
    c.path.append(name or c.unique(kind))
    full = "/".join(c.path)
    # a re-entered shared scope must number its children from zero again
    for k in [k for k in c.counts if k[0] == full or k[0].startswith(full + "/")]:
        del c.counts[k]
    try:
        yield
    finally:
        c.path.pop()

def module(fn):
    """Decorator: each call of `fn` gets its own weights (or share via name=)."""
    @functools.wraps(fn)
    def wrapped(*args, name=None, **kwargs):
        with scope(fn.__name__, name):
            return fn(*args, **kwargs)
    return wrapped

def param(name, shape, init):
    """A trainable weight, created on first use."""
    c = _ctx()
    full = "/".join(c.path + [name])
    if full not in c.params:
        if not c.init:
            raise KeyError(f"unknown weight '{full}': model changed since init?")
        key = jax.random.fold_in(c.key, zlib.crc32(full.encode()))
        c.params[full] = init(key, shape)
    if c.params[full].shape != tuple(shape):
        raise ValueError(f"'{full}' is {c.params[full].shape}, needed {tuple(shape)}")
    return c.params[full]

def get_buffer(name, shape, init):
    """Non-trainable state. Returns (value, setter)."""
    c = _ctx()
    full = "/".join(c.path + [name])
    if full not in c.buffers:
        if not c.init:
            raise KeyError(f"unknown buffer '{full}'")
        c.buffers[full] = init(shape)
    def set_(value):
        if not c.init:
            c.buffers[full] = value
    return c.buffers[full], set_

def next_key():
    c = _ctx()
    c.rngs += 1
    return jax.random.fold_in(c.key, c.rngs)

def is_training():
    return _ctx().training
