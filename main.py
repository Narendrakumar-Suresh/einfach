import jax
import jax.numpy as jnp
import einfach

EPOCHS = 10
BATCH_SIZE = 64


def mlp_fn(x):
    x = jax.nn.gelu(einfach.nn.linear(2, 64)(x))
    return einfach.nn.linear(64, 2)(x)


def main():
    # Toy data: class is 1 when x0 and x1 have the same sign (XOR-like).
    x = jax.random.normal(jax.random.key(0), (512, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(jnp.int32)

    optimizer = einfach.optim.adamw(lr=1e-2)
    criterion = einfach.losses.cross_entropy
    model = einfach.model(mlp_fn, loss=criterion, opt=optimizer)
    model.state = model.init(x[:BATCH_SIZE])

    # One jitted step: forward + backward + optimizer step, fused into a
    # single compiled kernel. Buffers/step are carried in the state.
    @jax.jit
    def train_step(state, xb, yb):
        loss, _out, grads, buffers = model._grad(state, xb, yb)
        state = model._update(state, grads)
        return state._replace(buffers=buffers, step=state.step + 1), loss

    # --- Training loop (PyTorch-style) ---
    for epoch in range(EPOCHS):
        # model.train()  # train_step runs the forward pass in training mode
        epoch_loss = 0.0
        batches = 0
        for xb, yb in einfach.data.batches((x, y), BATCH_SIZE, seed=epoch):
            # optimizer.zero_grad()  # not needed: grads are fresh values each step
            model.state, loss = train_step(model.state, xb, yb)
            epoch_loss += loss  # JAX array; converted to float once below
            batches += 1

        # --- Evaluation loop ---
        # model.eval() + torch.no_grad()  # plain calls predict, no gradients
        acc = float(einfach.losses.accuracy(model(x), y))
        print(f"epoch {epoch + 1}: loss={float(epoch_loss / batches):.4f}  acc={acc:.4f}")

    print("sample predictions:", model(x[:5]).argmax(-1).tolist(), "labels:", y[:5].tolist())


if __name__ == "__main__":
    main()
