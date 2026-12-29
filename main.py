import jax
import jax.numpy as jnp

import einfach as ein
from einfach import losses, nn

EPOCHS = 20
BATCH_SIZE = 64


@ein.model
def mlp(x):
    x = nn.gelu(nn.linear(2, 64)(x))
    return nn.linear(64, 2)(x)


def main():
    # Toy data: class is 1 when x0 and x1 have the same sign (XOR-like).
    x = jax.random.normal(jax.random.key(0), (512, 2))
    y = (x[:, 0] * x[:, 1] > 0).astype(jnp.int32)

    model = mlp
    criterion = losses.cross_entropy
    optimizer = model.optim  # default AdamW; reuse the same object so update() keeps its state

    # --- Training loop (PyTorch-style) ---
    for epoch in range(EPOCHS):
        # model.train()  # grad() below runs the forward pass in training mode
        epoch_loss = 0.0
        batches = 0
        for xb, yb in ein.data.batches((x, y), BATCH_SIZE, seed=epoch):
            # optimizer.zero_grad()  # not needed: grads are fresh values each step
            loss, grads = ein.grad(criterion)(model, xb, yb)  # forward + backward
            model = ein.update(model, grads, optimizer)     # optimizer step
            epoch_loss += loss  # JAX array; converted to float once below
            batches += 1

        # --- Evaluation loop ---
        # model.eval() + torch.no_grad()  # plain calls predict, no gradients
        acc = float(losses.accuracy(model(x), y))
        print(f"epoch {epoch + 1}: loss={float(epoch_loss / batches):.4f}  acc={acc:.4f}")

    print("sample predictions:", model(x[:5]).argmax(-1).tolist(), "labels:", y[:5].tolist())


if __name__ == "__main__":
    main()
