import pytest
from aiohttp import ClientSession
from conftest import REVISION, WEIGHTS, tiny_model

from gramscii_network import catalogue, hub
from gramscii_network.backend import Files


async def test_a_model_is_pinned_to_the_revision_and_the_file_s_sha256(fake_hub):
    model = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    assert model.url.endswith(f"/example/tiny-GGUF/resolve/{REVISION}/tiny-Q4_K_M.gguf")
    assert len(model.sha256) == 64 and model.bytes == len(WEIGHTS["tiny-Q4_K_M.gguf"])
    assert fake_hub == []  # the header was read, the file not downloaded


async def test_the_memory_a_model_takes_grows_with_its_context(fake_hub):
    async with ClientSession() as session:
        short = await hub.resolve(session, "example/tiny-GGUF", "tiny-Q4_K_M.gguf", "short", 4096, ())
        long = await hub.resolve(session, "example/tiny-GGUF", "tiny-Q4_K_M.gguf", "long", 65536, ())
    # Two layers of two key-value heads, 16 wide: a key and a value of 16 bits each, for every token.
    assert short.cache == long.cache == 2 * 2 * (16 + 16) * 2
    assert long.memory - short.memory == (65536 - 4096) * short.cache


async def test_a_header_longer_than_the_first_bytes_read_is_read_whole(fake_hub, monkeypatch):
    monkeypatch.setattr(hub, "HEADER", 64)  # shorter than the header: the read goes on, four times longer each time
    model = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    assert model.cache == 256


def test_two_models_whose_files_have_the_same_name_keep_apart(tmp_path):
    first = catalogue.imported([_entry(name="first", sha256="b" * 64)]).models[0]
    url = f"{catalogue.HUB}/someone/else-GGUF/resolve/{'c' * 40}/tiny-Q4_K_M.gguf"
    second = catalogue.imported([_entry(name="second", url=url, sha256="d" * 64)]).models[0]
    assert first.file == second.file
    files = Files(tmp_path)
    assert files.path(first) != files.path(second) and files.partial(first) != files.partial(second)
    both = catalogue.Catalogue((first, second))
    assert both.holding("b" * 64) == (first, first.weights) and both.holding("d" * 64) == (second, second.weights)


async def test_a_repository_with_several_files_asks_which_one(fake_hub):
    async with ClientSession() as session:
        with pytest.raises(SystemExit, match="choose one with --file"):
            await hub.resolve(session, "example/tiny-GGUF", None, None, 2048, ())
        with pytest.raises(SystemExit, match="no public repository"):
            await hub.resolve(session, "nobody/nothing", None, None, 2048, ())


async def test_copies_merge_to_the_same_catalogue_whatever_the_order(fake_hub, tmp_path):
    tiny = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    small = await tiny_model("small", "small-Q8_0.gguf")
    a = catalogue.Catalogue(()).put(tiny)
    b = catalogue.Catalogue(()).put(small).put(tiny).remove("tiny")
    assert catalogue.merge(a, b) == catalogue.merge(b, a)
    merged = catalogue.merge(a, b)
    # The removal came after the addition, so it wins.
    assert [model.name for model in merged.models] == ["small"]
    catalogue.save(tmp_path, merged)
    assert catalogue.load(tmp_path) == merged and catalogue.load(tmp_path).digest == merged.digest


def test_a_new_network_starts_with_an_empty_catalogue(tmp_path):
    assert catalogue.load(tmp_path).models == ()


def _entry(**changes) -> dict:
    entry = {
        "name": "tiny",
        "url": f"{catalogue.HUB}/example/tiny-GGUF/resolve/{'a' * 40}/tiny-Q4_K_M.gguf",
        "sha256": "b" * 64,
        "bytes": 3900,
        "context": 2048,
        "cache": 256,
        "flags": [],
        "changed": catalogue.now(),
        "removed": False,
    }
    return {**entry, **changes}


def test_an_entry_from_another_device_reaches_nothing_but_its_own_model_file():
    refused = [
        _entry(name="../../.ssh/authorized_keys"),
        _entry(url=f"http://192.168.0.1/example/tiny-GGUF/resolve/{'a' * 40}/tiny-Q4_K_M.gguf"),
        _entry(url=f"{catalogue.HUB}/example/tiny-GGUF/resolve/{'a' * 40}/../../escape.gguf"),
        _entry(url=f"{catalogue.HUB}/example/tiny-GGUF/resolve/{'a' * 40}/tiny.bin"),
        _entry(sha256="not a digest"),
        _entry(flags=["--log-file", "/Users/someone/.zshrc"]),
        _entry(flags=["--pooling", "../mean"]),
        _entry(changed="9999-01-01T00:00:00.000000Z"),
        _entry(flags=["-fa=on"]),  # llama-server takes the value as the next argument only
        _entry(flags=["--pooling"]),
    ]
    assert catalogue.imported(refused).entries == ()
    allowed = _entry(name="embedding", flags=["--embedding", "--pooling", "mean", "-fa", "on"])
    assert [model.name for model in catalogue.imported([allowed, *refused]).models] == ["embedding"]


def test_entries_of_another_shape_are_refused_and_nothing_stops():
    assert catalogue.imported([_entry(flags=[1]), _entry(bytes=float("inf"))]).entries == ()
    assert catalogue.imported(5).entries == catalogue.imported(None).entries == ()


def test_speculative_decoding_of_any_kind_llama_cpp_may_name_is_admitted_and_nothing_of_another_shape():
    admitted = [
        ["--spec-type", "draft-mtp"],  # from layers of the model itself: no second file
        ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "4"],
        ["--spec-type", "draft-future2"],  # a kind of a later llama.cpp: each device's llama-server decides
        ["--spec-type", "ngram-mod"],
        [
            "--spec-type",
            "ngram-simple,ngram-map-k4v",
            "--spec-ngram-simple-size-n",
            "8",
            "--spec-ngram-simple-size-m",
            "32",
        ],
        ["--spec-type", "ngram-cache", "--spec-ngram-mod-n-max", "64"],
    ]
    refused = [
        ["--spec-type", ""],
        ["--spec-type", "ngram-mod,"],
        ["--spec-type", "Draft-MTP"],
        ["--spec-type", "../draft.gguf"],
        ["--spec-type", "ngram--mod"],
        ["--spec-type", "a" * 33],
        ["--spec-ngram-mod-n-max", "lots"],
        ["--spec-ngram-mod-n-max", "1e9"],
        ["--draft-max", "16"],  # a name llama-server has removed
        ["--spec-draft-model", "draft.gguf"],
        ["--spec-type=ngram-mod"],
    ]
    for flags in admitted:
        assert len(catalogue.imported([_entry(flags=flags)]).models) == 1, flags
    for flags in refused:
        assert catalogue.imported([_entry(flags=flags)]).entries == (), flags
    model = catalogue.imported([_entry(flags=admitted[4])]).models[0]  # n-grams with their sizes
    assert model.options == {
        "--spec-type",
        "--spec-type ngram-simple",
        "--spec-type ngram-map-k4v",
        "--spec-ngram-simple-size-n",
        "--spec-ngram-simple-size-m",
    }


def test_a_draft_model_is_a_second_file_of_the_entry_named_with_its_kind():
    url = f"{catalogue.HUB}/example/small-GGUF/resolve/{'c' * 40}/small-Q8_0.gguf"
    draft = {"url": url, "sha256": "e" * 64, "bytes": 2000, "cache": 128}
    entry = _entry(name="drafted", flags=["--spec-type", "draft-simple", "--spec-draft-n-max", "8"], draft=draft)
    model = catalogue.imported([entry]).models[0]
    assert model.draft == catalogue.Weights(**draft) and [weights.sha256 for weights in model.files] == [
        "b" * 64,
        "e" * 64,
    ]
    alone = catalogue.imported([_entry()]).models[0]
    assert (
        model.size == 3900 + 2000 and model.memory == alone.memory + 2000 * 11 // 10 + 2048 * 128 + 512 * catalogue.MIB
    )
    assert {"--spec-draft-model", "--spec-type draft-simple", "--spec-draft-n-max"} <= model.options
    assert catalogue.imported(catalogue.Catalogue((model,)).export()).models == (model,)
    refused = [
        _entry(draft=draft),  # a draft model without a draft kind
        _entry(flags=["--spec-type", "ngram-mod"], draft=draft),
        _entry(flags=["--spec-type", "draft-simple"], draft={**draft, "url": "http://192.168.0.1/small-Q8_0.gguf"}),
        _entry(flags=["--spec-type", "draft-simple"], draft={**draft, "sha256": "not a digest"}),
        _entry(flags=["--spec-type", "draft-simple"], draft="small-Q8_0.gguf"),
        _entry(flags=["--spec-type", "draft-simple", "--spec-draft-model", "small-Q8_0.gguf"], draft=draft),
    ]
    assert catalogue.imported(refused).entries == ()
    heads = _entry(name="heads", flags=["--spec-type", "draft-mtp"], draft=draft)  # its layers in a file of their own
    assert catalogue.imported([heads]).models[0].draft == catalogue.Weights(**draft)


async def test_a_draft_model_is_pinned_as_the_model_is(fake_hub):
    async with ClientSession() as session:
        draft, _ = await hub.weights(session, "example/tiny-GGUF", "small-Q8_0.gguf", "--draft-file")
        flags = ("--spec-type", "draft-simple")
        model = await hub.resolve(session, "example/tiny-GGUF", "tiny-Q4_K_M.gguf", "drafted", 2048, flags, draft)
        with pytest.raises(SystemExit, match="choose one with --draft-file"):
            await hub.weights(session, "example/tiny-GGUF", None, "--draft-file")
    assert model.draft.url.endswith(f"/resolve/{REVISION}/small-Q8_0.gguf")
    assert model.draft.bytes == len(WEIGHTS["small-Q8_0.gguf"]) and fake_hub == []


def test_the_slots_of_an_entry_are_a_number_from_1_to_64_given_once():
    moment = catalogue.now()
    url = f"{catalogue.HUB}/example/chat-GGUF/resolve/{'0' * 40}/chat-Q4_K_M.gguf"

    def entry(*flags: str) -> catalogue.Model:
        return catalogue.Model("chat", url, "0" * 64, 1 << 30, 4096, 1024, flags, moment)

    four = entry("--parallel", "4", "-fa", "on")
    assert four.slots == 4 and four.launch == ("-fa", "on")
    assert four.memory == entry().memory + 3 * 4096 * 1024  # each slot holds the cache of the whole context
    for wrong in (("-np", "0"), ("-np", "65"), ("-np", "-1"), ("-np", "auto"), ("-np", "2", "--parallel", "2")):
        with pytest.raises(ValueError):
            entry(*wrong)
