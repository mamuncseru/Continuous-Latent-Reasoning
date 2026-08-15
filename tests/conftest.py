import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from latentreason.data import prepare_tokenizer


@pytest.fixture(scope="session")
def tokenizer():
    """Real GPT-2 tokenizer with our special tokens added.

    Cached by HF after the first run; no training data is downloaded.
    """
    return prepare_tokenizer(AutoTokenizer.from_pretrained("gpt2"))


@pytest.fixture(scope="session")
def tiny_config(tokenizer):
    return AutoConfig.from_pretrained(
        "gpt2",
        n_layer=2,
        n_head=2,
        n_embd=32,
        n_positions=512,
        vocab_size=len(tokenizer),
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )


@pytest.fixture
def tiny_model(tiny_config):
    """Fresh 2-layer GPT-2 with dropout disabled, so passes are reproducible."""
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(tiny_config)
