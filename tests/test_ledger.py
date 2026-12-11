"""The counts a device keeps of what its gateway and door did, read from answers as they pass."""

import pytest

from gramscii_network.ledger import Tokens


def read(*pieces: bytes) -> tuple[int, int]:
    tokens = Tokens()
    for piece in pieces:
        tokens.feed(piece)
    return tokens.read, tokens.written


@pytest.mark.parametrize(
    ("pieces", "counts"),
    [
        # a whole Chat Completions answer
        ([b'{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}'], (12, 5)),
        # a streamed one whose last piece gives the counts, cut inside a number and inside a name
        (
            [
                b'data: {"choices":[{"delta":{"content":"Ciao"}}]}\n\ndata: {"usage":{"prompt_t',
                b'okens":1',
                b'23,"completion_tokens":45}}\n\n',
            ],
            (123, 45),
        ),
        # Messages: the start gives the prompt and one token, the end the tokens written
        (
            [
                b'event: message_start\ndata: {"message":{"usage":{"input_tokens":30,"output_tokens":1}}}\n\n',
                b'event: message_delta\ndata: {"usage":{"output_tokens":9}}\n\n',
            ],
            (30, 9),
        ),
        # a count's name inside the text the model wrote is not a count
        (
            [
                b'{"choices":[{"message":{"content":"\\"prompt_tokens\\": 99"}}],'
                b'"usage":{"prompt_tokens":4,"completion_tokens":2}}'
            ],
            (4, 2),
        ),
        # an answer that gives none
        ([b'data: {"choices":[{"delta":{"content":"Ciao"}}]}\n\n'], (0, 0)),
    ],
)
def test_the_tokens_an_answer_says_are_read_however_it_comes(pieces, counts):
    assert read(*pieces) == counts
