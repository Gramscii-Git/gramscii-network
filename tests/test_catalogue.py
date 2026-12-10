import pytest
from aiohttp import ClientSession
from conftest import REVISION, tiny_model

from gramscii_network import catalogue, hub


async def test_a_model_is_pinned_to_the_revision_and_the_file_s_sha256(fake_hub):
    model = await tiny_model("tiny", "tiny-Q4_K_M.gguf")
    assert model.url.endswith(f"/example/tiny-GGUF/resolve/{REVISION}/tiny-Q4_K_M.gguf")
    assert len(model.sha256) == 64 and model.bytes == len(b"tiny weights " * 300)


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
