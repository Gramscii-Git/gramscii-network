"""What a GGUF header says about the memory of a model's context."""

import pytest
from conftest import gguf_file, tiny_header

from gramscii_network import gguf


def test_layers_with_their_own_heads_and_head_widths_are_counted_one_by_one():
    hybrid = {
        "general.architecture": "hybrid",
        "hybrid.block_count": 4,
        "hybrid.embedding_length": 2048,
        "hybrid.attention.head_count": 16,
        "hybrid.attention.head_count_kv": [0, 0, 0, 4],  # three recurrent layers, one with attention
        "hybrid.attention.key_length": 256,
        "hybrid.attention.value_length": 128,
    }
    assert gguf.cache_per_token(gguf_file(hybrid, b"")) == 4 * (256 + 128) * 2


def test_a_model_without_attention_keeps_no_cache_of_its_context():
    recurrent = {"general.architecture": "mamba", "mamba.block_count": 24, "mamba.embedding_length": 768}
    assert gguf.cache_per_token(gguf_file(recurrent, b"")) == 0


def test_a_header_cut_short_asks_for_more_and_another_file_is_refused():
    whole = gguf_file(tiny_header(2), b"")
    assert gguf.cache_per_token(whole) == 256
    with pytest.raises(gguf.Short):
        gguf.cache_per_token(whole[:-5])
    with pytest.raises(ValueError, match="not a GGUF file"):
        gguf.cache_per_token(b"PK\x03\x04" + whole[4:])
