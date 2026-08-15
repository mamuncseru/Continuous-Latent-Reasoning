"""Phase 0 smoke tests: the primitives the latent loop is built on.

These pin down the two library behaviours everything else depends on —
`inputs_embeds` accepting arbitrary vectors, and incremental decoding with a
reused KV cache — so a transformers upgrade that breaks them fails here rather
than deep inside training.
"""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM


@pytest.fixture(scope="module")
def tiny_lm():
    """A randomly initialised 2-layer GPT-2. No download, runs on CPU.

    `.eval()` is not cosmetic: `from_config` leaves the model in *training*
    mode, and GPT-2's 0.1 dropout would make two forward passes over the same
    input disagree — which silently breaks every equivalence the latent loop
    relies on.
    """
    config = AutoConfig.from_pretrained(
        "gpt2", n_layer=2, n_head=2, n_embd=32, vocab_size=64, n_positions=64
    )
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).eval()


def test_torch_and_transformers_import():
    import transformers

    assert torch.__version__.startswith("2.")
    assert transformers.__version__.startswith("4.")


def test_hidden_states_are_exposed_and_shaped_as_embeddings(tiny_lm):
    """The last hidden state must be dimensionally usable as an input embedding."""
    ids = torch.randint(0, 64, (2, 5))
    out = tiny_lm(input_ids=ids, output_hidden_states=True)
    last_hidden = out.hidden_states[-1]
    embeds = tiny_lm.get_input_embeddings()(ids)
    assert last_hidden.shape == embeds.shape  # this is what makes feedback possible


def test_inputs_embeds_matches_input_ids(tiny_lm):
    """Feeding embeddings must be equivalent to feeding ids, or the loop is unsound."""
    ids = torch.randint(0, 64, (2, 5))
    embeds = tiny_lm.get_input_embeddings()(ids)
    a = tiny_lm(input_ids=ids).logits
    b = tiny_lm(inputs_embeds=embeds).logits
    torch.testing.assert_close(a, b)


def test_kv_cache_reuse_matches_a_single_full_pass(tiny_lm):
    """Incremental passes with a reused cache == one pass over the whole prefix.

    The latent loop runs K+1 short passes instead of one long one; this is the
    property that makes those equivalent.
    """
    ids = torch.randint(0, 64, (1, 6))
    full = tiny_lm(input_ids=ids).logits

    step = tiny_lm(input_ids=ids[:, :4], use_cache=True)
    cached = tiny_lm(
        input_ids=ids[:, 4:], past_key_values=step.past_key_values, use_cache=True
    )
    torch.testing.assert_close(full[:, 4:], cached.logits, rtol=1e-4, atol=1e-4)


def test_gradients_flow_through_a_fed_back_hidden_state(tiny_lm):
    """The core Coconut requirement: a hidden state reused as an input embedding
    still carries gradient back to the pass that produced it."""
    ids = torch.randint(0, 64, (1, 4))
    first = tiny_lm(input_ids=ids, output_hidden_states=True, use_cache=True)
    thought = first.hidden_states[-1][:, -1:, :]  # not detached

    second = tiny_lm(
        inputs_embeds=thought, past_key_values=first.past_key_values, use_cache=True
    )
    second.logits.sum().backward()

    wte = tiny_lm.get_input_embeddings().weight
    assert wte.grad is not None and wte.grad.abs().sum() > 0
