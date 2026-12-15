"""What a GGUF file's header says about the memory a model takes while loaded: the cache of its context, which
llama-server allocates whole when it starts, grows with every token of context the catalogue gives the model."""

import struct

# The value types of a GGUF header, with the struct code of those that are numbers.
NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class Short(Exception):
    """The header goes on past the bytes read so far."""


def metadata(head: bytes) -> dict[str, object]:
    """The key-value pairs of a GGUF header, read from its first bytes. Arrays of numbers are kept, arrays of strings
    (the tokenizer's) are skipped."""
    if head[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    at = 4

    def take(size: int) -> bytes:
        nonlocal at
        if at + size > len(head):
            raise Short
        at += size
        return head[at - size : at]

    def unpack(code: str):
        return struct.unpack(f"<{code}", take(struct.calcsize(code)))[0]

    def value(kind: int):
        if kind in NUMBERS:
            return unpack(NUMBERS[kind])
        if kind == STRING:
            return take(unpack("Q")).decode("utf-8", "replace")
        if kind == ARRAY:
            inner, count = unpack("I"), unpack("Q")
            if inner in NUMBERS:
                return list(struct.unpack(f"<{count}{NUMBERS[inner]}", take(count * struct.calcsize(NUMBERS[inner]))))
            for _ in range(count):
                value(inner)
            return None
        raise ValueError(f"a GGUF header value of unknown type {kind}")

    if unpack("I") < 2:
        raise ValueError("a GGUF file older than version 2")
    unpack("Q")  # tensors, described after the metadata
    pairs = {}
    for _ in range(unpack("Q")):
        key = take(unpack("Q")).decode("utf-8", "replace")
        pairs[key] = value(unpack("I"))
    return pairs


def cache_per_token(head: bytes) -> int:
    """Bytes the cache of the context takes for each token, at 16 bits a value: every layer keeps a key and a value
    for each of its key-value heads. A layer without attention heads keeps none."""
    pairs = metadata(head)
    architecture = pairs["general.architecture"]

    def per_layer(name: str) -> list[int]:
        found = pairs.get(f"{architecture}.attention.{name}", 0)
        return found if isinstance(found, list) else [found] * pairs[f"{architecture}.block_count"]

    heads = per_layer("head_count")
    kv_heads = per_layer("head_count_kv") if f"{architecture}.attention.head_count_kv" in pairs else heads
    if not any(heads):
        return 0
    width = pairs[f"{architecture}.embedding_length"] // max(heads)
    key = pairs.get(f"{architecture}.attention.key_length", width)
    value = pairs.get(f"{architecture}.attention.value_length", width)
    return sum(kv_heads) * (key + value) * 2


def trained_context(head: bytes) -> int | None:
    """The tokens of context the model was trained for, as its header says; None when it does not say."""
    pairs = metadata(head)
    value = pairs.get(f"{pairs['general.architecture']}.context_length")
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
