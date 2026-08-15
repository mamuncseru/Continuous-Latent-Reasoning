import pytest

from latentreason.config import BOT_TOKEN, EOT_TOKEN, LATENT_TOKEN, PAUSE_TOKEN
from latentreason.data import (
    IGNORE_INDEX,
    CurriculumSpec,
    ReasoningExample,
    collate,
    encode_example,
    encode_prompt,
    synthetic_arithmetic,
    synthetic_graph,
)
from latentreason.data.sources import parse_gsm8k_aug_line, parse_prosqa_record

GSM_LINE = (
    "Out of 600 employees, 30% got promoted. How many did not?||"
    "<<600*30/100=180>> <<600-180=420>> #### 420"
)


# --------------------------------------------------------------------------
# parsing


def test_parses_a_gsm8k_aug_line_into_atomic_steps():
    ex = parse_gsm8k_aug_line(GSM_LINE, "e0")
    assert ex.question.endswith("How many did not?")
    assert ex.steps == ("<<600*30/100=180>>", "<<600-180=420>>")
    assert ex.answer == "420"
    assert ex.n_steps == 2


@pytest.mark.parametrize("bad", ["no separator here", "q||chain with no marker", ""])
def test_rejects_malformed_gsm8k_lines(bad):
    assert parse_gsm8k_aug_line(bad, "e0") is None


def test_parses_a_prosqa_record_and_keeps_the_two_way_choice():
    ex = parse_prosqa_record(
        {
            "question": "Every shumpus is a rempus. Is Tom a lempus or scrompus?",
            "answer": "Tom is a lempus.",
            "steps": ["Tom is a terpus.", "Every terpus is a lempus."],
            "target": 16,
            "neg_target": 13,
        },
        "p0",
    )
    assert ex.n_steps == 2
    assert ex.meta["target"] == 16 and ex.meta["neg_target"] == 13


# --------------------------------------------------------------------------
# synthetic data


def test_synthetic_arithmetic_is_deterministic_and_self_consistent():
    a = synthetic_arithmetic(20, seed=1)
    b = synthetic_arithmetic(20, seed=1)
    assert [x.answer for x in a] == [x.answer for x in b]
    for ex in a:
        # the last step's stated result must be the answer
        assert ex.steps[-1].split("=")[-1].rstrip(">") == ex.answer


def test_synthetic_graph_answer_lies_on_the_reasoning_chain():
    for ex in synthetic_graph(20, seed=2):
        final_concept = ex.answer.rstrip(".").split(" a ")[-1]
        assert final_concept == ex.meta["target"]
        assert final_concept != ex.meta["neg_target"]
        # both options must actually be offered in the question
        assert ex.meta["target"] in ex.question
        assert ex.meta["neg_target"] in ex.question


# --------------------------------------------------------------------------
# curriculum arithmetic


@pytest.mark.parametrize(
    "stage,n_steps,expected",
    [(0, 3, 0), (1, 3, 2), (2, 3, 4), (3, 3, 6), (5, 3, 6)],  # clamped at n_steps
)
def test_latent_count_follows_the_stage(stage, n_steps, expected):
    spec = CurriculumSpec(arm="coconut", stage=stage, thoughts_per_step=2, max_stage=6)
    assert spec.n_latent(n_steps) == expected


def test_pad_latent_to_max_gives_every_example_the_same_budget():
    spec = CurriculumSpec(
        arm="coconut", stage=6, thoughts_per_step=2, max_stage=6, pad_latent_to_max=True
    )
    assert spec.n_latent(2) == spec.n_latent(5) == 12


def test_cot_and_nocot_arms_never_get_latents():
    for arm in ("cot", "nocot"):
        spec = CurriculumSpec(arm=arm, stage=4, thoughts_per_step=2)
        assert spec.n_latent(5) == 0


# --------------------------------------------------------------------------
# encoding


@pytest.fixture
def example():
    return ReasoningExample(
        example_id="e0",
        question="Start with 3 , then add 4 .",
        steps=("<<3+4=7>>", "<<7*2=14>>"),
        answer="14",
    )


def test_stage_zero_coconut_is_plain_cot(example, tokenizer):
    spec = CurriculumSpec(arm="coconut", stage=0)
    enc = encode_example(example, spec, tokenizer)
    text = tokenizer.decode(enc.input_ids)
    assert enc.latent_positions == []
    assert LATENT_TOKEN not in text and BOT_TOKEN not in text
    assert "<<3+4=7>>" in text and "### 14" in text


def test_latent_slots_occupy_exactly_one_position_each(example, tokenizer):
    """The special tokens must not be re-split by the BPE tokenizer."""
    spec = CurriculumSpec(arm="coconut", stage=1, thoughts_per_step=2)
    enc = encode_example(example, spec, tokenizer)

    latent_id = tokenizer.convert_tokens_to_ids(LATENT_TOKEN)
    assert len(enc.latent_positions) == 2
    assert all(enc.input_ids[p] == latent_id for p in enc.latent_positions)
    # bracketed by <bot> / <eot>
    first, last = enc.latent_positions[0], enc.latent_positions[-1]
    assert enc.input_ids[first - 1] == tokenizer.convert_tokens_to_ids(BOT_TOKEN)
    assert enc.input_ids[last + 1] == tokenizer.convert_tokens_to_ids(EOT_TOKEN)


def test_replaced_steps_disappear_and_the_rest_stay(example, tokenizer):
    spec = CurriculumSpec(arm="coconut", stage=1, thoughts_per_step=2, max_stage=6)
    text = tokenizer.decode(encode_example(example, spec, tokenizer).input_ids)
    assert "<<3+4=7>>" not in text  # step 1 became latent
    assert "<<7*2=14>>" in text  # step 2 still written out


def test_final_stage_internalises_the_whole_chain(example, tokenizer):
    spec = CurriculumSpec(arm="coconut", stage=6, thoughts_per_step=2, max_stage=6)
    text = tokenizer.decode(encode_example(example, spec, tokenizer).input_ids)
    assert "<<" not in text
    assert "### 14" in text


def test_loss_covers_the_answer_and_nothing_before_eot(example, tokenizer):
    spec = CurriculumSpec(arm="coconut", stage=1, thoughts_per_step=2)
    enc = encode_example(example, spec, tokenizer)

    eot = enc.input_ids.index(tokenizer.convert_tokens_to_ids(EOT_TOKEN))
    assert all(l == IGNORE_INDEX for l in enc.labels[: eot + 1])
    assert all(l != IGNORE_INDEX for l in enc.labels[eot + 1 :])
    # latent slots are never supervised
    assert all(enc.labels[p] == IGNORE_INDEX for p in enc.latent_positions)


def test_supervised_labels_match_their_input_ids(example, tokenizer):
    enc = encode_example(example, CurriculumSpec(arm="coconut", stage=1), tokenizer)
    for i, label in enumerate(enc.labels):
        if label != IGNORE_INDEX:
            assert label == enc.input_ids[i]


def test_pause_arm_uses_pause_slots_not_latent_slots(example, tokenizer):
    spec = CurriculumSpec(arm="pause", stage=2, thoughts_per_step=2)
    enc = encode_example(example, spec, tokenizer)
    pause_id = tokenizer.convert_tokens_to_ids(PAUSE_TOKEN)
    assert len(enc.latent_positions) == 4
    assert all(enc.input_ids[p] == pause_id for p in enc.latent_positions)


def test_nocot_arm_emits_only_the_answer(example, tokenizer):
    enc = encode_example(example, CurriculumSpec(arm="nocot"), tokenizer)
    text = tokenizer.decode(enc.input_ids)
    assert "<<" not in text and "### 14" in text


def test_prompt_encoding_stops_at_eot(example, tokenizer):
    spec = CurriculumSpec(arm="coconut", stage=6, thoughts_per_step=2, max_stage=6)
    prompt = encode_prompt(example, spec, tokenizer)
    assert prompt.input_ids[-1] == tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    assert "###" not in tokenizer.decode(prompt.input_ids)
    # the prompt is a strict prefix of the training sequence
    full = encode_example(example, spec, tokenizer)
    assert full.input_ids[: len(prompt.input_ids)] == prompt.input_ids


def test_overlong_examples_truncate_the_question_not_the_answer(tokenizer):
    long_example = ReasoningExample(
        example_id="long",
        question="word " * 400,
        steps=("<<1+1=2>>",),
        answer="2",
    )
    spec = CurriculumSpec(arm="coconut", stage=1, thoughts_per_step=2, max_length=64)
    enc = encode_example(long_example, spec, tokenizer)
    assert len(enc) == 64
    assert "### 2" in tokenizer.decode(enc.input_ids)
    latent_id = tokenizer.convert_tokens_to_ids(LATENT_TOKEN)
    assert all(enc.input_ids[p] == latent_id for p in enc.latent_positions)


# --------------------------------------------------------------------------
# collation


def test_collate_pads_and_locates_latent_runs(tokenizer):
    examples = synthetic_arithmetic(4, seed=3)
    spec = CurriculumSpec(arm="coconut", stage=2, thoughts_per_step=2, max_stage=6)
    encoded = [encode_example(e, spec, tokenizer) for e in examples]
    batch = collate(encoded, tokenizer.pad_token_id)

    assert batch.input_ids.shape == batch.labels.shape == batch.attention_mask.shape
    latent_id = tokenizer.convert_tokens_to_ids("<latent>")
    mask = batch.latent_mask()
    assert mask.sum().item() == batch.n_latent.sum().item()
    assert (batch.input_ids[mask] == latent_id).all()


def test_left_padding_keeps_latent_runs_and_positions_aligned(tokenizer):
    examples = synthetic_arithmetic(4, seed=4)
    spec = CurriculumSpec(arm="coconut", stage=2, thoughts_per_step=2, max_stage=6)
    encoded = [encode_prompt(e, spec, tokenizer) for e in examples]
    batch = collate(encoded, tokenizer.pad_token_id, padding_side="left")

    latent_id = tokenizer.convert_tokens_to_ids("<latent>")
    assert (batch.input_ids[batch.latent_mask()] == latent_id).all()
    # every row ends on a real token, and positions restart at 0 after the pad
    assert (batch.attention_mask[:, -1] == 1).all()
    for row in range(batch.batch_size):
        first_real = int(batch.attention_mask[row].argmax())
        assert batch.position_ids[row, first_real] == 0


def test_batch_reports_the_largest_latent_count(tokenizer):
    short = ReasoningExample("s", "q", ("<<1+1=2>>",), "2")
    long = ReasoningExample("l", "q", ("<<1+1=2>>", "<<2+2=4>>", "<<4+4=8>>"), "8")
    spec = CurriculumSpec(arm="coconut", stage=3, thoughts_per_step=2, max_stage=6)
    batch = collate(
        [encode_example(e, spec, tokenizer) for e in (short, long)],
        tokenizer.pad_token_id,
    )
    assert batch.n_latent.tolist() == [2, 6]
    assert batch.max_n_latent == 6
