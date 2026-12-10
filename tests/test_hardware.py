"""What a device reads of its own accelerator."""

from gramscii_network import hardware

NVIDIA = {
    "--query-gpu=utilization.gpu,memory.used": "37, 9000\n80, 1000",
    "--query-compute-apps=pid,used_memory": "4242, 6000\n17, 2000\n99, [N/A]",
}


def test_nvidia_gives_the_busiest_gpu_and_the_memory_the_owner_s_programs_take(monkeypatch):
    monkeypatch.setattr(hardware, "_run", lambda *command: NVIDIA[command[1]])
    busy, owner = hardware.gpu_use("cuda", {4242})  # 4242 is this device's llama-server
    assert (busy, owner) == (80.0, (9000 + 1000 - 6000) << 20)


def test_a_mac_gives_how_busy_its_gpu_is(monkeypatch):
    statistics = '| "PerformanceStatistics" = {"Device Utilization %"=42,"Renderer Utilization %"=40}'
    monkeypatch.setattr(hardware, "_run", lambda *command: statistics)
    assert hardware.gpu_use("metal", set()) == (42.0, 0)


def test_an_accelerator_that_cannot_be_read_counts_as_unknown(monkeypatch):
    monkeypatch.setattr(hardware, "_run", lambda *command: "")
    assert hardware.gpu_use("metal", set()) == (None, 0)
    assert hardware.gpu_use("cuda", set()) == (None, 0)
    assert hardware.gpu_use("cpu", set()) == (None, 0)
