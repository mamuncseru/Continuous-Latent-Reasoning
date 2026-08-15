"""Constructing a tokenizer/model pair that agree about the special tokens."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..config import ModelConfig
from ..data.encoding import prepare_tokenizer
from .coconut import CoconutLM

_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def build_tokenizer(base_model: str):
    return prepare_tokenizer(AutoTokenizer.from_pretrained(base_model))


def build_model(cfg: ModelConfig, tokenizer) -> CoconutLM:
    """Load the base LM and wrap it.

    The embedding matrix is resized *after* the tokenizer has our four special
    tokens, so `<bot>`, `<eot>`, `<latent>` and `<pause>` get freshly
    initialised rows. `<pause>`'s row is what the pause arm learns; `<latent>`'s
    is a placeholder the coconut arm overwrites at every slot, and exists only
    so unfilled positions (and the `K=0` case) still have a defined embedding.
    """
    base = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=_DTYPES[cfg.dtype]
    )
    if base.get_input_embeddings().weight.size(0) != len(tokenizer):
        base.resize_token_embeddings(len(tokenizer))
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable()
    return CoconutLM(
        base,
        arm=cfg.arm,
        detach_feedback=cfg.detach_feedback,
        feedback_transform=cfg.feedback_transform,
    )


def build_tiny_model(tokenizer, *, arm: str = "coconut", n_layer: int = 2,
                     n_embd: int = 32, seed: int = 0) -> CoconutLM:
    """A randomly-initialised miniature GPT-2 for tests and the offline demo.

    Dropout is disabled so repeated passes over the same input agree — without
    that, every equivalence the latent loop relies on becomes untestable.
    """
    config = AutoConfig.from_pretrained(
        "gpt2",
        n_layer=n_layer,
        n_head=2,
        n_embd=n_embd,
        n_positions=512,
        vocab_size=len(tokenizer),
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    torch.manual_seed(seed)
    return CoconutLM(AutoModelForCausalLM.from_config(config), arm=arm)
