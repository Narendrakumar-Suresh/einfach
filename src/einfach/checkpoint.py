"""Save and load."""
import copy

import jax
import jax.numpy as jnp
import numpy as np

from .train import Net


def save(path, model):
    """Write the model's weights, buffers, optimizer state and step."""
    if model.state is None:
        raise RuntimeError("nothing to save: the model has no weights yet")
    s = model.state
    leaves = jax.tree.leaves(s._replace(key=jax.random.key_data(s.key)))
    with open(path, "wb") as f:
        np.savez(f, *map(np.asarray, leaves))

def load(path, model, x, optimizer=None):
    """Return a copy of `model` restored from `path`.

    `x` is an example batch. To resume training, pass the same kind of
    `optimizer` you trained with."""
    if optimizer is None or optimizer is model.optim:
        new = copy.copy(model)
    else:
        new = Net(model.model, model.loss, optimizer, model.metrics)
    like = new.init(x)
    like = like._replace(key=jax.random.key_data(like.key))
    old, tree = jax.tree.flatten(like)
    with np.load(path) as data:
        saved = [jnp.asarray(data[f"arr_{i}"]) for i in range(len(data.files))]
    if [a.shape for a in old] != [b.shape for b in saved]:
        raise ValueError("checkpoint does not match this model/optimizer")
    state = jax.tree.unflatten(tree, saved)
    new.state = state._replace(key=jax.random.wrap_key_data(state.key))
    return new
