import jax
import jax.numpy as jnp

import einfach


@einfach.module
def block(x, width):
    x = einfach.nn.batch_norm(einfach.nn.linear(x.shape[-1], width)(x))
    return einfach.nn.dropout(einfach.nn.gelu(x), 0.1)

def model(x):
    x = block(x, 64)
    x = block(x, 64)
    return einfach.nn.linear(64, 2)(x)

# toy data: is the point inside the circle?
x = jax.random.normal(jax.random.key(0), (2500, 2))
y = (jnp.sum(x**2, axis=1) < 1.4).astype(jnp.int32)

net = einfach.Net(model, opt=einfach.optim.adamw(3e-3, weight_decay=0.01),
              metrics={"acc": einfach.losses.accuracy})
state = net.fit(x[:2000], y[:2000], epochs=8, batch_size=64,
                val=(x[2000:], y[2000:]))

einfach.save("model.npz", net)
restored = einfach.load("model.npz", net, x[:1])
assert jnp.allclose(net(x[:5]), restored(x[:5]))
print("checkpoint ok")
