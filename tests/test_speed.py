"""How fast a device answers: measured from llama-server's timings, kept across restarts, used by the plan in steps
that double and by the gateway to ask the fastest device first."""

import json

from conftest import Node, created, paired

from gramscii_network import peers, speed
from gramscii_network.catalogue import GIB, HUB, Model
from gramscii_network.discovery import Seen
from gramscii_network.ledger import Tokens
from gramscii_network.placement import Device, plan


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
    (tmp_path / speed.KEPT).write_text("not json")
    assert speed.Speed(tmp_path).figure() == 0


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


async def test_the_gateway_asks_a_device_far_faster_than_this_one_first_and_this_one_before_a_little_faster(
    tmp_path, fake_hub
):
    from conftest import tiny_model

    from gramscii_network import catalogue

    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    first = created(tmp_path / "a", "home")
    second = paired(tmp_path / "b", first, None)
    for me in (first, second):
        catalogue.save(me.root, catalogue.Catalogue(()).put(tiny))
    a, b = await Node(first, "Mac A").start(), await Node(second, "Mac B").start()
    try:
        a.agent.seen(second.device, Seen(second.device, ("127.0.0.1",), b.port))
        for node in (a, b):
            await node.agent.keeper.download(tiny)
        a.agent.speed.samples, a.agent.speed.sizes = {"tiny": [10.0]}, {"tiny": tiny.size}
        b.agent.speed.samples, b.agent.speed.sizes = {"tiny": [30.0]}, {"tiny": tiny.size}  # about 3 times: 1 step
        await a.agent._mesh_round()
        assert [device for device, _ in a.agent.serving._holders(tiny, True, None)][0] == a.me.device
        b.agent.speed.samples = {"tiny": [45.0]}  # 4.5 times: 2 steps
        await a.agent._mesh_round()
        assert [device for device, _ in a.agent.serving._holders(tiny, True, None)][0] == b.me.device
        state = next(peer.state for peer in a.agent.peers.values())
        assert state["rates"] == {"tiny": 45.0} and json.dumps(peers.checked(state))
    finally:
        await a.close()
        await b.close()
