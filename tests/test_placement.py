import random
from dataclasses import replace

from gramscii_network.catalogue import HUB, Model, Weights
from gramscii_network.hardware import GIB, Hardware, disk_budget, memory_budget
from gramscii_network.placement import Device, Plan, plan


def _models(*sizes_gb: float) -> tuple[Model, ...]:
    """Models named m0, m1, ... in catalogue order, with files of the given sizes."""
    return tuple(
        Model(
            f"m{index}",
            f"{HUB}/example/models-GGUF/resolve/{'a' * 40}/m{index}.gguf",
            "0" * 64,
            int(size * GIB),
            4096,
            0,
            (),
            f"2026-12-10T00:00:{index:02d}.000000Z",
        )
        for index, size in enumerate(sizes_gb)
    )


MODELS = _models(0.6, 2.8, 1.2, 4.6, 7.2, 22.0)


def test_a_large_device_keeps_every_model():
    alone = plan([Device("mac", "metal", 64 * GIB, 200 * GIB)], MODELS)
    assert alone.holds["mac"] == tuple(model.name for model in MODELS) and alone.homeless == ()


def test_the_plan_does_not_depend_on_the_order_devices_are_seen():
    devices = [
        Device(f"d{i}", kind, size * GIB, 100 * GIB)
        for i, (kind, size) in enumerate([("metal", 10), ("cpu", 20), ("metal", 30), ("cuda", 7), ("metal", 4)])
    ]
    first = plan(devices, MODELS)
    for seed in range(20):
        random.Random(seed).shuffle(devices)
        assert plan(devices, MODELS) == first


def test_small_models_go_to_the_small_device_and_the_large_room_stays_for_the_large_model():
    result = plan([Device("big", "metal", 44 * GIB, 100 * GIB), Device("small", "metal", 10 * GIB, 100 * GIB)], MODELS)
    assert {"m0", "m1", "m2"} <= set(result.holds["small"])
    # Had the small models gone to the big device, the 22 GB model would not fit there any more.
    assert "m5" in result.holds["big"] and result.homeless == ()


def test_a_device_with_only_a_processor_gets_what_no_accelerated_device_can_take():
    result = plan([Device("gpu", "metal", 5 * GIB, 100 * GIB), Device("cpu", "cpu", 40 * GIB, 100 * GIB)], MODELS)
    assert "m0" in result.holds["gpu"]
    assert "m4" in result.holds["cpu"] and "m4" not in result.holds["gpu"]


def test_a_device_that_never_lends_is_no_model_s_only_home():
    result = plan(
        [Device("owner", "metal", 64 * GIB, 100 * GIB, lends=False), Device("lender", "metal", 6 * GIB, 100 * GIB)],
        MODELS,
    )
    assert "m0" in result.holds["lender"]
    # The large models fit only on the device that does not lend: it keeps copies for itself, the network has none.
    assert "m5" in result.holds["owner"] and "m5" in result.homeless


def test_disk_limits_what_a_device_keeps():
    result = plan([Device("mac", "metal", 48 * GIB, 12 * GIB)], MODELS)
    assert "m5" in result.homeless
    assert sum(model.bytes for model in MODELS if model.name in result.holds["mac"]) <= 12 * GIB


def test_an_empty_catalogue_gives_an_empty_plan():
    assert plan([Device("mac", "metal", 48 * GIB, 100 * GIB)], ()).holds == {"mac": ()}


def test_budgets_leave_the_owner_room():
    mac16 = Hardware("m", 16 * GIB, "metal", 16 * GIB * 2 // 3)
    assert memory_budget(mac16, None) == 10 * GIB  # 16 GiB minus the 6 GiB always left to the owner
    mac64 = Hardware("m", 64 * GIB, "metal", 48 * GIB)
    assert memory_budget(mac64, None) == 48 * GIB
    assert memory_budget(mac64, 20 * GIB) == 20 * GIB
    nvidia = Hardware("pc", 32 * GIB, "cuda", 12 * GIB)
    assert memory_budget(nvidia, None) == 11 * GIB
    assert disk_budget(30 * GIB, 5 * GIB) == 25 * GIB


def test_a_model_stays_with_a_device_that_already_has_its_file():
    models = _models(6, 6)  # 7.7 GiB each once loaded: one per device
    roomy, tight = Device("roomy", "metal", 12 * GIB, 100 * GIB), Device("tight", "metal", 8 * GIB, 100 * GIB)
    assert plan([roomy, tight], models).holds == {"roomy": ("m1",), "tight": ("m0",)}  # the least room that fits
    holder = Device("roomy", "metal", 12 * GIB, 100 * GIB, ready=frozenset({"m0"}))
    assert plan([holder, tight], models).holds == {"roomy": ("m0",), "tight": ("m1",)}  # no file travels


def test_a_device_that_does_not_download_holds_only_the_files_it_has():
    models = _models(1, 1)
    keeper = Device("keeper", "metal", 64 * GIB, 100 * GIB, ready=frozenset({"m1"}), downloads=False)
    assert plan([keeper], models) == Plan({"keeper": ("m1",)}, ("m0",), {"m1": "keeper"})
    other = Device("other", "cpu", 8 * GIB, 100 * GIB)
    assert plan([keeper, other], models).holds == {"keeper": ("m1",), "other": ("m0", "m1")}


def test_no_device_takes_a_model_whose_options_its_llama_server_does_not_know():
    fast = replace(MODELS[0], name="fast", flags=("--spec-type", "ngram-mod"))
    older = Device("older", "metal", 64 * GIB, 200 * GIB)  # the larger, whose llama-server does not know --spec-type
    newer = Device("newer", "metal", 8 * GIB, 200 * GIB, options=frozenset({"--spec-type", "--spec-type ngram-mod"}))
    placed = plan([older, newer], (fast, MODELS[1]))
    assert "fast" in placed.holds["newer"] and "fast" not in placed.holds["older"]
    assert MODELS[1].name in placed.holds["older"]
    assert plan([older], (fast,)).homeless == ("fast",)


def test_a_draft_model_takes_memory_and_disk_with_its_model_and_needs_its_option():
    url = f"{HUB}/example/draft-GGUF/resolve/{'a' * 40}/draft.gguf"
    drafted = replace(
        MODELS[1], name="drafted", flags=("--spec-type", "draft-simple"), draft=Weights(url, "1" * 64, GIB, 0)
    )
    options = frozenset({"--spec-type", "--spec-type draft-simple", "--spec-draft-model"})
    assert drafted.size == MODELS[1].bytes + GIB and drafted.memory > MODELS[1].memory + GIB
    tight = Device("tight", "metal", 64 * GIB, MODELS[1].bytes + GIB // 2, options=options)  # room for one file
    roomy = Device("roomy", "metal", 64 * GIB, 200 * GIB, options=options)
    older = Device("older", "metal", 64 * GIB, 200 * GIB, options=options - {"--spec-draft-model"})
    assert plan([tight], (drafted,)).homeless == ("drafted",)
    assert plan([roomy, older], (drafted,)).holds == {"roomy": ("drafted",), "older": ()}


def test_a_ready_copy_on_the_workstation_leaves_room_for_the_only_model_the_laptop_cannot_run():
    small, large = _models(3, 8)
    laptop = Device("laptop", "cpu", 6 * GIB, 100 * GIB)
    workstation = Device("workstation", "metal", 12 * GIB, 100 * GIB, ready=frozenset({"m0"}), speed=800_000)
    expected = Plan({"laptop": ("m0",), "workstation": ("m1",)}, (), {"m0": "laptop", "m1": "workstation"})
    for ready in (frozenset(), frozenset({"m0"})):
        devices = [replace(laptop, ready=ready), workstation]
        for models in ((small, large), (large, small)):
            assert plan(devices, models) == plan(devices[::-1], models) == expected


def test_a_device_with_the_only_supported_option_keeps_room_for_the_model_that_needs_it():
    ordinary, special = _models(4, 2)
    special = replace(special, flags=("--embedding",))
    only = Device("only", "metal", 16 * GIB, 5 * GIB, options=special.options, ready=frozenset({"m0"}))
    other = Device("other", "cpu", 16 * GIB, 5 * GIB)
    result = plan([only, other], (ordinary, special))
    assert result.homeless == () and result.seeds == {"m0": "other", "m1": "only"}
    fixed = replace(other, downloads=False)
    assert plan([only, fixed], (ordinary, special)).homeless == ("m1",)
