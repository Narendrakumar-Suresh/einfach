import jax, jax.numpy as jnp, einfach

@einfach.model
def cnn(x):
    stem = einfach.nn.max_pool(2)(jax.nn.relu(einfach.nn.conv2d(1, 16)(x)))

    a = jax.nn.relu(einfach.nn.conv2d(16, 16, kernel=3)(stem))
    b = jax.nn.relu(einfach.nn.conv2d(16, 16, kernel=1)(stem))
    merged = jnp.concatenate([a, b], axis=-1)     # 32 channels

    h = einfach.nn.flatten(einfach.nn.max_pool(2)(merged))
    return einfach.nn.linear(32 * 7 * 7, 10)(h)

x = jnp.ones((4, 28, 28, 1))
print(cnn(x).shape)
