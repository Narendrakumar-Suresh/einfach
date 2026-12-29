"""Losses and metrics: fn(outputs, targets) -> scalar."""
import jax
import jax.numpy as jnp


def cross_entropy(logits, labels):
    """Mean cross-entropy from logits and integer labels."""
    logp = jax.nn.log_softmax(logits)
    return -jnp.take_along_axis(logp, labels[..., None], -1).mean()

def mse(pred, target):
    """Mean squared error. Shapes must match."""
    if pred.shape != target.shape:
        raise ValueError(f"mse shapes differ: {pred.shape} vs {target.shape}")
    return jnp.mean((pred - target) ** 2)

def accuracy(logits, labels):
    """Fraction of argmax predictions equal to the labels."""
    return (logits.argmax(-1) == labels).mean()
