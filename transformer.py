import jax
import jax.numpy as jnp

import einfach as ein
from einfach import losses, nn

compile = jax.jit  # torch.compile-style alias, used as @compile below

VOCAB = 16
DIM = 64
HEADS = 4
KV_HEADS = 2  # grouped-query attention: 2 KV heads shared by 4 query heads
LAYERS = 2
SEQ_LEN = 16
EPOCHS = 15
BATCH_SIZE = 32


@ein.module
def block(x):
    # GPT decoder block (pre-norm): causal masked attention, then GELU MLP.
    attn = ein.attention.self_attention(
        nn.layer_norm(x), heads=HEADS, n_kv_heads=KV_HEADS, is_causal=True,
        rope=ein.attention.rope)
    x = x + nn.dropout(attn, 0.1)
    h = nn.layer_norm(x)
    h = nn.linear(4 * DIM, DIM)(nn.gelu(nn.linear(DIM, 4 * DIM)(h)))
    return x + nn.dropout(h, 0.1)


def gpt(ids):
    x = nn.embedding(ids, VOCAB, DIM)
    for _ in range(LAYERS):
        x = block(x)
    return nn.linear(DIM, VOCAB)(nn.layer_norm(x))


def main():
    # Toy data: arithmetic sequences mod VOCAB; learn to predict the next token.
    starts = jax.random.randint(jax.random.key(0), (512,), 0, VOCAB)
    steps = jax.random.randint(jax.random.key(1), (512, 1), 1, 4)
    positions = jnp.arange(SEQ_LEN + 1)[None, :]
    seq = (starts[:, None] + steps * positions) % VOCAB
    x, y = seq[:, :-1], seq[:, 1:]

    criterion = losses.cross_entropy
    optimizer = ein.optim.adamw(lr=1e-3)
    state = ein.init(gpt, jax.random.key(0), x[:BATCH_SIZE], optimizer)

    # One compiled step: grad/update on an explicit state pytree, fused
    # into a single kernel. No model object is touched.
    @compile
    def train_step(state, xb, yb):
        loss, grads, state = ein.grad(criterion)(gpt, state, xb, yb)  # forward + backward
        state = ein.update(state, grads, optimizer)                  # optimizer step
        return state, loss

    # --- Training loop ---
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        batches = 0
        for xb, yb in ein.data.batches((x, y), BATCH_SIZE, seed=epoch):
            state, loss = train_step(state, xb, yb)
            epoch_loss += loss  # JAX array; converted to float once below
            batches += 1

        # --- Evaluation loop ---
        acc = float(losses.accuracy(ein.apply(gpt, state, x), y))
        print(f"epoch {epoch + 1}: loss={float(epoch_loss / batches):.4f}  acc={acc:.4f}")

    leaves = jax.tree.leaves(state.params)
    count = sum(p.size for p in leaves)
    size_mb = sum(p.nbytes for p in leaves) / 1024**2
    print(f"size: {count:,} parameters ({size_mb:.2f} MiB)")

    print("input:     ", x[0].tolist())
    print("predicted: ", ein.apply(gpt, state, x[:1]).argmax(-1)[0].tolist())
    print("actual:    ", y[0].tolist())


if __name__ == "__main__":
    main()
