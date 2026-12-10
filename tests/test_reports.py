"""The record of refusals that may repeat: once an hour, a share for each device, lines cut and on one line."""

from gramscii_network import reports


def test_a_line_from_elsewhere_is_cut_and_stays_on_one_line(caplog):
    once = reports.Once("refusals")
    once.warn("device a refused:\ndevice b is admitted " + "x" * 10_000, "a")
    (line,) = caplog.messages
    assert line.startswith("device a refused:?device b is admitted x") and line.endswith("x (cut)")
    assert len(line) == reports.LENGTH + len(" (cut)")
    assert list(once.seen["a"]) == [line]


def test_a_device_spends_only_its_own_share(caplog, monkeypatch):
    monkeypatch.setattr(reports, "LIMIT", 2)
    once = reports.Once("refusals")
    for index in range(5):
        once.warn(f"device a refused: {index}", "a")
        once.warn(f"a page refused: {index}")
    once.warn("device b refused: 0", "b")
    assert caplog.messages == [
        "device a refused: 0",
        "a page refused: 0",
        "device a refused: 1",
        "a page refused: 1",
        "2 refusals of device a logged this hour: the next ones are counted",
        "2 refusals logged this hour: the next ones are counted",
        "device b refused: 0",
    ]
    once.since -= reports.WINDOW
    once.warn("device a refused: 5", "a")
    assert caplog.messages[-3:] == [
        "3 more refusals of device a in the last hour, not logged",
        "3 more refusals in the last hour, not logged",
        "device a refused: 5",
    ]
