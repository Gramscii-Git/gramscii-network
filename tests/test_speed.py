"""How fast a device answers: measured from llama-server's timings, kept across restarts, used by the plan in steps
that double and by the gateway to ask the fastest device first."""

import json

import pytest
from conftest import Node, created, paired

from gramscii_network import peers, speed
from gramscii_network.catalogue import GIB, HUB, Model
from gramscii_network.discovery import Seen
from gramscii_network.ledger import Tokens
from gramscii_network.placement import Device, plan
from gramscii_network.serving import Serving


def model(name: str, size: int) -> Model:
    url = f"{HUB}/example/{name}-GGUF/resolve/{'a' * 40}/{name}.gguf"
    return Model(name, url, "0" * 64, size, 4096, 0, (), "2026-12-10T00:00:00.000000Z")


def test_the_pace_of_an_answer_is_read_from_llama_server_s_timings_even_cut_between_two_pieces():
    tokens = Tokens()
    tokens.feed(b'data: {"timings": {"predicted_n": 40, "predicted_per_')
    tokens.feed(b'second": 52.5}}\n\n')
    assert tokens.pace == 52.5 and tokens.written == 40


def test_a_device_s_speed_is_the_middle_of_its_answers_kept_across_restarts(tmp_path):
    chat = model("chat", 2 * GIB)
    measured = speed.Speed(tmp_path)
    assert measured.figure() == 0 and measured.rates() == {}
    for pace in (40.0, 50.0, 1000.0):  # one answer that came out far too fast moves nothing
        measured.observe(chat, pace, 100)
    measured.observe(chat, 5.0, 3)  # too short to be measured: mostly waiting
    assert measured.rates() == {"chat": 50.0}
    assert measured.figure() == int(50 * chat.size / 1e6)
    assert speed.Speed(tmp_path).rates() == {"chat": 50.0}  # after a restart


@pytest.mark.parametrize(
    "data", ["not json", '{"samples":{"chat":[20]},"sizes":{}}', '{"samples":{"chat":[0]},"sizes":{"chat":100}}']
)
def test_invalid_measurements_report_the_file_instead_of_resetting_speed(tmp_path, data):
    (tmp_path / speed.KEPT).write_text(data)
    with pytest.raises(ValueError, match=speed.KEPT):
        speed.Speed(tmp_path)


def test_a_new_model_goes_to_the_fastest_device_that_fits_it():
    slow = Device("slow", "metal", 16 * GIB, 100 * GIB, speed=100_000)
    fast = Device("fast", "metal", 64 * GIB, 100 * GIB, speed=800_000)
    chat = model("chat", 4 * GIB)
    assert plan([slow, fast], (chat,)).seeds["chat"] == "fast"
    # Within the same step, the one with the least room still takes it, keeping the large room for large models.
    near = Device("fast", "metal", 64 * GIB, 100 * GIB, speed=110_000)
    assert plan([slow, near], (chat,)).seeds["chat"] == "slow"


def test_speed_never_leaves_a_model_without_a_home_that_room_alone_would_place():
    slow = Device("slow", "metal", 8 * GIB, 100 * GIB, speed=100_000)
    fast = Device("fast", "metal", 12 * GIB, 100 * GIB, speed=800_000)
    small, large = model("small", 4 * GIB), model("large", 9 * GIB)
    placed = plan([slow, fast], (small, large))
    assert placed.homeless == () and placed.seeds == {"small": "slow", "large": "fast"}


def test_a_state_with_a_speed_of_another_shape_is_not_believed():
    assert speed.checked(0, {}) and speed.checked(120_000, {"chat": 31.5})
    for wrong in ((-1, {}), (1.5, {}), (True, {}), (0, {"chat": 0}), (0, {"chat": float("nan")}), (0, [])):
        assert not speed.checked(*wrong)


async def test_the_gateway_asks_the_fastest_other_device_first_and_this_device_before_any(tmp_path, fake_hub):
    from conftest import tiny_model

    from gramscii_network import catalogue

    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    others = [paired(tmp_path / name, first, None) for name in ("b", "c")]
    for me in (first, *others):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    nodes = [await Node(me, f"Mac {name}").start() for me, name in zip((first, *others), "ABC", strict=True)]
    a, b, c = nodes
    try:
        for node in (b, c):
            a.agent.seen(node.me.device, Seen(node.me.device, ("127.0.0.1",), node.port))
        for node in nodes:
            await node.agent.keeper.download(tiny)
        b.agent.speed.samples, b.agent.speed.sizes = {"tiny": [10.0]}, {"tiny": tiny.size}
        c.agent.speed.samples, c.agent.speed.sizes = {"tiny": [80.0]}, {"tiny": tiny.size}
        await a.agent._mesh_round()
        order = [device for device, _ in a.agent.serving._holders(tiny, True, None)]
        assert order == [a.me.device, c.me.device, b.me.device]  # this device, then the fastest of the others
        state = a.agent.peers[c.me.device].state
        assert state["rates"] == {"tiny": 80.0} and json.dumps(peers.checked(state))
    finally:
        for node in nodes:
            await node.close()


def test_an_unmeasured_accelerator_has_no_invented_speed():
    chat = model("chat", GIB)
    measured = Device("measured", "cpu", 8 * GIB, 10 * GIB, speed=1)
    unknown = Device("unknown", "cuda", 8 * GIB, 10 * GIB)
    assert plan([unknown, measured], (chat,)).seeds == {"chat": measured.id}
    state = {"speed": 800_000, "rates": {"another": 50.0}, "accelerator": "cuda"}
    assert Serving._pace(chat, state) == 0
    assert Serving._pace(chat, {**state, "rates": {"chat": 0.5}}) > 0
