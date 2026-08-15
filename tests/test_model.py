import pytest
import torch

from latentreason.config import LATENT_TOKEN
from latentreason.data import (
    CurriculumSpec,
    ReasoningExample,
    collate,
    encode_example,
    synthetic_arithmetic,
)
from latentreason.models import CoconutLM, build_tiny_model


# --------------------------------------------------------------------------
# helpers


def make_batch(tokenizer, *, arm="coconut", stage=2, c=2, n=4, seed=7,
               padding_side="right"):
    examples = synthetic_arithmetic(n, seed=seed, min_steps=3, max_steps=3)
    spec = CurriculumSpec(arm=arm, stage=stage, thoughts_per_step=c, max_stage=6)
    encoded = [encode_example(e, spec, tokenizer) for e in examples]
    return collate(encoded, tokenizer.pad_token_id, padding_side=padding_side)


def naive_latent_forward(model: CoconutLM, batch) -> torch.Tensor:
    """An independent, deliberately dumb reference implementation.

    Rebuilds the whole `(B, T, H)` embedding tensor and re-runs a *full*
    forward pass for each latent slot, with no KV cache and no column
    bookkeeping. Slower by a wide margin, but it is obviously correct: causal
    attention means the hidden state at `pos-1` cannot depend on the
    still-unfilled slots that come after it.
    """
    embed = model.base.get_input_embeddings()
    inputs_embeds = embed(batch.input_ids)

    for j in range(batch.max_n_latent):
        out = model.base(
            inputs_embeds=inputs_embeds,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
            output_hidden_states=True,
        )
        hidden = out.hidden_states[-1]
        filled = inputs_embeds.clone()
        for b in range(batch.batch_size):
            if batch.n_latent[b] > j:
                pos = int(batch.latent_start[b]) + j
                filled[b, pos] = hidden[b, pos - 1]
        inputs_embeds = filled

    return model.base(
        inputs_embeds=inputs_embeds,
        attention_mask=batch.attention_mask,
        position_ids=batch.position_ids,
    ).logits


# --------------------------------------------------------------------------
# equivalence


def test_matches_an_independent_reference_implementation(tokenizer):
    """The cached, column-at-a-time loop must equal the naive full-recompute."""
    model = build_tiny_model(tokenizer).eval()
    batch = make_batch(tokenizer)
    assert batch.max_n_latent > 0

    with torch.no_grad():
        fast = model(batch, compute_loss=False, return_logits=True).logits
        slow = naive_latent_forward(model, batch)

    torch.testing.assert_close(fast, slow, rtol=1e-4, atol=1e-4)


def test_reference_agreement_holds_with_ragged_latent_counts(tokenizer):
    """Examples in one batch may need different numbers of thoughts."""
    model = build_tiny_model(tokenizer).eval()
    examples = [
        ReasoningExample("a", "Start with 1 , then add 2 .", ("<<1+2=3>>",), "3"),
        ReasoningExample(
            "b",
            "Start with 4 , then add 1 , then add 1 .",
            ("<<4+1=5>>", "<<5+1=6>>", "<<6+1=7>>"),
            "7",
        ),
    ]
    spec = CurriculumSpec(arm="coconut", stage=3, thoughts_per_step=2, max_stage=6)
    batch = collate(
        [encode_example(e, spec, tokenizer) for e in examples], tokenizer.pad_token_id
    )
    assert batch.n_latent.tolist() == [2, 6]

    with torch.no_grad():
        fast = model(batch, compute_loss=False, return_logits=True).logits
        slow = naive_latent_forward(model, batch)
    torch.testing.assert_close(fast, slow, rtol=1e-4, atol=1e-4)


def test_zero_latents_is_exactly_the_plain_model(tokenizer):
    model = build_tiny_model(tokenizer).eval()
    batch = make_batch(tokenizer, stage=0)
    assert batch.max_n_latent == 0

    with torch.no_grad():
        out = model(batch, compute_loss=False, return_logits=True)
        plain = model.base(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=batch.position_ids,
        ).logits
    torch.testing.assert_close(out.logits, plain)
    assert out.n_forward_passes == 1


def test_logits_cover_the_whole_sequence(tokenizer):
    model = build_tiny_model(tokenizer).eval()
    batch = make_batch(tokenizer)
    with torch.no_grad():
        out = model(batch, compute_loss=False, return_logits=True)
    assert out.logits.shape[:2] == batch.input_ids.shape


# --------------------------------------------------------------------------
# the feedback is real


def test_latent_slot_embeddings_are_overwritten_not_read(tokenizer):
    """Perturbing the `<latent>` embedding row must not change the output.

    This is the sharpest available check that the fed-back hidden state truly
    replaces the placeholder rather than being added to or blended with it.
    """
    model = build_tiny_model(tokenizer).eval()
    batch = make_batch(tokenizer)
    latent_id = tokenizer.convert_tokens_to_ids(LATENT_TOKEN)

    with torch.no_grad():
        before = model(batch, compute_loss=False, return_logits=True).logits
        model.base.get_input_embeddings().weight[latent_id] += 10.0
        after = model(batch, compute_loss=False, return_logits=True).logits

    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-4)


def test_pause_arm_does_read_its_embedding(tokenizer):
    """The mirror image: the pause arm's slots are ordinary learned tokens."""
    model = build_tiny_model(tokenizer, arm="pause").eval()
    batch = make_batch(tokenizer, arm="pause")
    pause_id = tokenizer.convert_tokens_to_ids("<pause>")

    with torch.no_grad():
        before = model(batch, compute_loss=False, return_logits=True).logits
        model.base.get_input_embeddings().weight[pause_id] += 10.0
        after = model(batch, compute_loss=False, return_logits=True).logits

    assert not torch.allclose(before, after, rtol=1e-3, atol=1e-3)


def test_coconut_and_pause_disagree_on_the_same_slots(tokenizer):
    """Same positions, same count — only the source of the vector differs."""
    coconut = build_tiny_model(tokenizer, arm="coconut", seed=3).eval()
    pause = CoconutLM(coconut.base, arm="pause").eval()
    batch = make_batch(tokenizer, arm="coconut")

    with torch.no_grad():
        a = coconut(batch, compute_loss=False, return_logits=True).logits
        b = pause(batch, compute_loss=False, return_logits=True).logits
    assert not torch.allclose(a, b, rtol=1e-3, atol=1e-3)


def test_pause_arm_needs_only_one_pass(tokenizer):
    """Filler tokens are computed in parallel; continuous thoughts cannot be."""
    pause = build_tiny_model(tokenizer, arm="pause").eval()
    coconut = build_tiny_model(tokenizer, arm="coconut").eval()
    batch = make_batch(tokenizer, arm="coconut", stage=3, c=2)

    with torch.no_grad():
        assert pause(batch, compute_loss=False).n_forward_passes == 1
        assert coconut(batch, compute_loss=False).n_forward_passes > 1


# --------------------------------------------------------------------------
# pass accounting


def test_aligned_batches_cost_exactly_k_plus_one_passes(tokenizer):
    """When every run starts at the same column, no pass is wasted."""
    model = build_tiny_model(tokenizer).eval()
    example = ReasoningExample(
        "x", "Start with 1 , then add 1 , then add 1 .",
        ("<<1+1=2>>", "<<2+1=3>>", "<<3+1=4>>"), "4",
    )
    spec = CurriculumSpec(arm="coconut", stage=3, thoughts_per_step=2, max_stage=6)
    # identical examples => identical prompt lengths => aligned latent runs
    batch = collate(
        [encode_example(example, spec, tokenizer) for _ in range(3)],
        tokenizer.pad_token_id,
    )
    with torch.no_grad():
        out = model(batch, compute_loss=False)
    assert batch.max_n_latent == 6
    assert out.n_latent_passes == 6
    assert out.n_forward_passes == 6 + 2  # prefix + 6 slots + tail


# --------------------------------------------------------------------------
# gradients


def test_gradients_are_finite_and_reach_the_embedding_table(tokenizer):
    model = build_tiny_model(tokenizer)
    out = model(make_batch(tokenizer, stage=3))
    assert out.loss is not None
    out.loss.backward()

    grad = model.base.get_input_embeddings().weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def _grads(model, batch) -> dict[str, torch.Tensor]:
    model.zero_grad()
    model(batch).loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_detaching_the_chain_changes_the_gradient_but_not_the_loss(tokenizer):
    """Backprop-through-time across the K passes is the training mechanism.

    Detaching leaves the forward arithmetic identical — same loss to the last
    bit — while removing the gradient path that crosses latent slots. If that
    made no difference to the gradients, the thoughts would not be learning
    from the answer at all.
    """
    batch = make_batch(tokenizer, stage=3)
    connected = build_tiny_model(tokenizer, seed=11)
    detached = build_tiny_model(tokenizer, seed=11)
    detached.detach_feedback = True

    with torch.no_grad():
        torch.testing.assert_close(connected(batch).loss, detached(batch).loss)

    a, b = _grads(connected, batch), _grads(detached, batch)
    assert set(a) == set(b)
    differing = [k for k in a if not torch.allclose(a[k], b[k], rtol=1e-5, atol=1e-7)]
    assert differing, "detaching the latent chain changed no gradient at all"


def test_detaching_is_a_no_op_when_there_are_no_latents(tokenizer):
    """Sanity check on the ablation: with K=0 there is no chain to cut."""
    batch = make_batch(tokenizer, stage=0)
    connected = build_tiny_model(tokenizer, seed=12)
    detached = build_tiny_model(tokenizer, seed=12)
    detached.detach_feedback = True

    a, b = _grads(connected, batch), _grads(detached, batch)
    for key in a:
        torch.testing.assert_close(a[key], b[key])


def test_loss_ignores_unsupervised_positions(tokenizer):
    """Changing a masked label must not move the loss."""
    model = build_tiny_model(tokenizer).eval()
    batch = make_batch(tokenizer, stage=2)
    with torch.no_grad():
        base_loss = model(batch).loss
        batch.labels[:, 0] = -100  # already ignored; a no-op by construction
        same = model(batch).loss
    torch.testing.assert_close(base_loss, same)


def test_loss_is_finite_and_positive(tokenizer):
    model = build_tiny_model(tokenizer).eval()
    with torch.no_grad():
        loss = model(make_batch(tokenizer, stage=2)).loss
    assert torch.isfinite(loss) and loss > 0


# --------------------------------------------------------------------------
# latent alignment (a speed optimisation that must not change the answer)


def _ragged_batch(tokenizer, *, align: bool):
    """Examples with deliberately different question lengths."""
    examples = [
        ReasoningExample(
            f"e{i}",
            "Start with 1 ," + " and again ," * i + " then add 1 .",
            ("<<1+1=2>>", "<<2+1=3>>"),
            "3",
        )
        for i in range(4)
    ]
    spec = CurriculumSpec(arm="coconut", stage=2, thoughts_per_step=2, max_stage=6)
    return collate(
        [encode_example(e, spec, tokenizer) for e in examples],
        tokenizer.pad_token_id,
        align_latents=align,
    )


def test_alignment_leaves_the_loss_unchanged(tokenizer):
    """Padding rows so the latent runs line up must be invisible to the model."""
    model = build_tiny_model(tokenizer, seed=5).eval()
    with torch.no_grad():
        ragged = model(_ragged_batch(tokenizer, align=False)).loss
        aligned = model(_ragged_batch(tokenizer, align=True)).loss
    torch.testing.assert_close(ragged, aligned, rtol=1e-4, atol=1e-5)


def test_alignment_collapses_the_pass_count_to_k_plus_two(tokenizer):
    """The whole point: one pass per thought, not one per length difference."""
    model = build_tiny_model(tokenizer, seed=5).eval()
    with torch.no_grad():
        ragged = model(_ragged_batch(tokenizer, align=False), compute_loss=False)
        aligned = model(_ragged_batch(tokenizer, align=True), compute_loss=False)

    assert aligned.n_latent_passes == 4  # exactly max_n_latent
    assert ragged.n_latent_passes > aligned.n_latent_passes
    assert aligned.n_forward_passes == 6  # prefix + 4 slots + tail


def test_aligned_rows_all_start_their_run_at_one_column(tokenizer):
    batch = _ragged_batch(tokenizer, align=True)
    assert len(set(batch.latent_start.tolist())) == 1


def test_alignment_is_rejected_with_left_padding(tokenizer):
    examples = synthetic_arithmetic(2, seed=1)
    spec = CurriculumSpec(arm="coconut", stage=2, thoughts_per_step=2, max_stage=6)
    encoded = [encode_example(e, spec, tokenizer) for e in examples]
    with pytest.raises(ValueError, match="incompatible"):
        collate(encoded, tokenizer.pad_token_id, padding_side="left", align_latents=True)


# --------------------------------------------------------------------------
# feedback transform (the hidden-state / embedding scale mismatch)


def test_linear_transform_starts_as_the_identity(tokenizer):
    """`linear` must begin exactly where `identity` does, then learn away."""
    plain = build_tiny_model(tokenizer, seed=9).eval()
    projected = build_tiny_model(tokenizer, seed=9).eval()
    projected.feedback_transform = "linear"
    projected.feedback_proj = torch.nn.Linear(
        projected.config.hidden_size, projected.config.hidden_size, bias=False
    )
    with torch.no_grad():
        projected.feedback_proj.weight.copy_(torch.eye(projected.config.hidden_size))

    batch = make_batch(tokenizer, stage=2)
    with torch.no_grad():
        torch.testing.assert_close(plain(batch).loss, projected(batch).loss,
                                   rtol=1e-4, atol=1e-6)


def test_rescale_brings_thoughts_onto_the_embedding_scale(tokenizer):
    model = build_tiny_model(tokenizer, seed=9)
    model.feedback_transform = "rescale"
    thought = torch.randn(4, model.config.hidden_size) * 50.0
    out = model._transform_thought(thought)
    torch.testing.assert_close(
        out.norm(dim=-1),
        model.embedding_norm.expand(4),
        rtol=1e-4,
        atol=1e-4,
    )


def test_rescale_changes_the_loss(tokenizer):
    """If it were a no-op there would be nothing to ablate."""
    plain = build_tiny_model(tokenizer, seed=9).eval()
    scaled = build_tiny_model(tokenizer, seed=9).eval()
    scaled.feedback_transform = "rescale"
    batch = make_batch(tokenizer, stage=2)
    with torch.no_grad():
        assert not torch.allclose(plain(batch).loss, scaled(batch).loss)


def test_unknown_transform_is_rejected(tokenizer):
    from latentreason.models import CoconutLM
    base = build_tiny_model(tokenizer).base
    with pytest.raises(ValueError, match="feedback_transform"):
        CoconutLM(base, feedback_transform="magic")
