# einfach

A small functional deep learning framework on JAX. You write models as
plain functions; einfach tracks the weights and other state.

## Install

    pip install -e .

## Quick start

```python
import jax
import jax.numpy as jnp
import einfach

@einfach.model
def mlp(x):
    x = jax.nn.gelu(einfach.nn.linear(2, 64)(x))
    return einfach.nn.linear(64, 2)(x)

x = jax.random.normal(jax.random.key(0), (512, 2))
y = (x[:, 0] * x[:, 1] > 0).astype(jnp.int32)
optimizer = einfach.optim.adamw(lr=1e-2)

for epoch in range(3):
    for batch in einfach.data.batches((x, y), 64, seed=epoch):
        loss, grads = einfach.grad(einfach.losses.cross_entropy)(mlp, batch)
        mlp = einfach.update(mlp, grads, optimizer)
    print(epoch, float(loss))
```

## How it works

- `@einfach.model` turns a function into a model. Calling it predicts; weights
  are created on the first call.
- `einfach.grad(loss_fn)(model, batch)` returns `(loss, grads)`. It also records
  batch-norm statistics and the step count on `model`.
- `einfach.update(model, grads, optimizer)` returns a new model. Create the
  optimizer once, outside the loop.
- `model.fit(x, y, epochs=...)` runs the whole loop with shuffling
  (cross-entropy and AdamW by default).

## Reusable blocks

`@einfach.module` gives every call its own weights. Pass the same `name=` to
share them.

```python
@einfach.module
def block(x, width):
    return jax.nn.relu(einfach.nn.linear(x.shape[-1], width)(x))

@einfach.model
def shared(x):
    x = einfach.nn.linear(4, 16)(x)
    return block(x, 16, name="same") + block(x, 16, name="same")

shared(jnp.ones((2, 4)))
```

## Your own layer

`einfach.param(name, shape, init)` creates a trainable weight.

```python
@einfach.module
def rms_norm(x, eps=1e-6):
    scale = einfach.param("scale", x.shape[-1:], jax.nn.initializers.ones)
    return x * scale / jnp.sqrt(jnp.mean(x**2, -1, keepdims=True) + eps)
```

For state that is not trained, `einfach.get_buffer(name, shape, init)` returns
`(value, set_value)`. `einfach.next_key()` gives a random key, and
`einfach.is_training()` tells you the mode.

## Attention

```python
from functools import partial

attn = partial(einfach.attention.self_attention, heads=4, causal=True,
               rope=einfach.attention.rope)

@einfach.model
def tiny_decoder(ids):
    x = einfach.nn.embedding(ids, 100, 32)
    x = x + attn(rms_norm(x))
    return einfach.nn.linear(32, 100)(rms_norm(x))

tiny_decoder(jnp.ones((2, 8), jnp.int32))
```

Your own `rope` takes `(batch, time, heads, head_dim)` and returns the same
shape. Without `rope`, attention has no position information.

## Save and resume

```python
einfach.save("ckpt.npz", mlp)
mlp = einfach.load("ckpt.npz", mlp, x[:1], optimizer)
```

## Reference

| Module | Contents |
|---|---|
| `einfach` | `model`, `module`, `grad`, `update`, `save`, `load`, `param`, `scope`, `get_buffer`, `next_key`, `is_training` |
| `einfach.nn` | `linear(in, out)`, `conv2d(in, out)`, `max_pool`, `flatten`, `embedding`, `layer_norm`, `batch_norm`, `dropout` |
| `einfach.attention` | `self_attention`, `rope` |
| `einfach.data` | `batches` |
| `einfach.losses` | `cross_entropy`, `mse`, `accuracy` |
| `einfach.optim` | `adamw`, `muon`, `sgd`, `Optimizer` (optax optimizers also work) |

## Limits

- Don't call einfach layers inside `jax.vmap` or `jax.lax.scan`.
- Models take one input.
- No cross-attention or multi-GPU support yet.
- `fit` skips the last partial batch.
