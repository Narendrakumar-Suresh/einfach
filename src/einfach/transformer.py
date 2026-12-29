from functools import partial
import jax
import jax.numpy as jnp
import einfach

VOCAB, DIM, HEADS, LAYERS, EXPERTS = 1000, 128, 4, 4, 4

attn = partial(einfach.attention.self_attention, heads=HEADS, causal=True, rope=einfach.attention.rope)

@einfach.module
def swiglu(x, hidden):
    gate = jax.nn.silu(einfach.nn.linear(x.shape[-1], hidden, bias=False)(x))
    value = einfach.nn.linear(x.shape[-1], hidden, bias=False)(x)
    return einfach.nn.linear(hidden, x.shape[-1], bias=False)(gate * value)

@einfach.module
def moe(x, top_k=2):
    """Mixture of experts: each token is routed to its top_k experts."""
    scores, chosen = jax.lax.top_k(einfach.nn.linear(DIM, EXPERTS, bias=False)(x), top_k)
    weights = jax.nn.softmax(scores)
    outputs = jnp.stack([swiglu(x, 2 * DIM) for _ in range(EXPERTS)], axis=-2)
    picked = jnp.take_along_axis(outputs, chosen[..., None], axis=-2)
    return (picked * weights[..., None]).sum(axis=-2)

@einfach.module
def block(x, use_moe):
    x = x + einfach.nn.dropout(attn(einfach.nn.layer_norm(x)), 0.1)
    feed_forward = moe if use_moe else partial(swiglu, hidden=4 * DIM)
    return x + einfach.nn.dropout(feed_forward(einfach.nn.layer_norm(x)), 0.1)

@einfach.model
def transformer(ids):
    x = einfach.nn.embedding(ids, VOCAB, DIM)
    for i in range(LAYERS):
        x = block(x, use_moe=i % 2 == 1)  # every second layer
    return einfach.nn.linear(DIM, VOCAB, bias=False)(einfach.nn.layer_norm(x))

ids = jax.random.randint(jax.random.key(0), (2, 32), 0, VOCAB)
logits = transformer(ids)
count = sum(p.size for p in jax.tree.leaves(transformer.state.params))
print(logits.shape, f"{count:,} weights")
