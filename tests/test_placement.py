import random

from gramscii_rete.catalogue import load
from gramscii_rete.hardware import GIB, Hardware, disk_budget, memory_budget
from gramscii_rete.placement import Device, plan

MODELS = load().models
NAMES = [model.name for model in MODELS]


def test_the_catalogue_is_pinned():
    for model in MODELS:
        assert len(model.sha256) == 64 and model.url.endswith(model.file) and "/resolve/" in model.url


def test_a_large_mac_keeps_every_model():
    alone = plan([Device("mac", "metal", 48 * GIB, 200 * GIB)], MODELS)
    assert alone.holds["mac"] == tuple(NAMES) and alone.homeless == ()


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
    result = plan([Device("big", "metal", 28 * GIB, 100 * GIB), Device("small", "metal", 10 * GIB, 100 * GIB)], MODELS)
    assert set(result.holds["small"]) >= {"embeddinggemma-300m", "qwen3.5-4b", "qwen3.5-0.8b", "qwen3-reranker-0.6b"}
    assert "qwen3.5-9b" in result.holds["big"]
    # Every model has a home except the 35B, which needs more than either device has left.
    assert result.homeless == ("qwen3.5-35b-a3b",)


def test_a_device_with_only_a_processor_gets_what_no_accelerated_device_can_take():
    result = plan([Device("gpu", "metal", 5 * GIB, 100 * GIB), Device("cpu", "cpu", 40 * GIB, 100 * GIB)], MODELS)
    assert "embeddinggemma-300m" in result.holds["gpu"]
    assert "qwen3.5-9b" in result.holds["cpu"] and "qwen3.5-9b" not in result.holds["gpu"]


def test_disk_limits_what_a_device_keeps():
    result = plan([Device("mac", "metal", 48 * GIB, 12 * GIB)], MODELS)
    assert "qwen3.5-35b-a3b" in result.homeless
    assert sum(model.bytes for model in MODELS if model.name in result.holds["mac"]) <= 12 * GIB


def test_budgets_leave_the_owner_room():
    mac16 = Hardware("m", 16 * GIB, "metal", 16 * GIB * 2 // 3, 0)
    assert memory_budget(mac16, None) == 10 * GIB  # 16 GiB minus the 6 GiB always left to the owner
    mac64 = Hardware("m", 64 * GIB, "metal", 48 * GIB, 0)
    assert memory_budget(mac64, None) == 48 * GIB
    assert memory_budget(mac64, 20 * GIB) == 20 * GIB
    nvidia = Hardware("pc", 32 * GIB, "cuda", 12 * GIB, 0)
    assert memory_budget(nvidia, None) == 11 * GIB
    assert disk_budget(Hardware("m", 0, "metal", 0, 30 * GIB), 5 * GIB) == 25 * GIB
