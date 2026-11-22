"""Startup must reserve ports before expensive imports and always release them."""
import signal
import socket
import sys
from types import SimpleNamespace

import pytest

import view_dataset
from roof_segmentation.viewer.server import make_server


def test_occupied_port_fails_before_torch_or_catalog(monkeypatch, capsys):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        monkeypatch.setattr(sys, "argv", ["view_dataset.py", "--port", str(port),
                                           "--catalog", "/missing/catalog.json"])
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setitem(sys.modules, "roof_segmentation.viewer.service", None)
        with pytest.raises(SystemExit) as error:
            view_dataset.main()
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert f"Port {port}" in message and "No dataset was loaded" in message
    assert "--port 0" in message and "Traceback" not in message


def prepare(monkeypatch, factory):
    server, token = make_server(None, port=0)
    monkeypatch.setattr(view_dataset, "make_server", lambda *args: (server, token))
    monkeypatch.setattr(sys, "argv", ["view_dataset.py", "--port", "0"])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "roof_segmentation.viewer.service", SimpleNamespace(
        ViewerService=factory, WMSProvider=lambda **kwargs: None))
    monkeypatch.setitem(sys.modules, "roof_segmentation.viewer.labeling", SimpleNamespace(
        LabelingService=lambda *args: None))
    return server


def assert_released(server, port):
    assert server.fileno() == -1
    with socket.socket() as next_server:
        next_server.bind(("127.0.0.1", port))


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_initialization_failure_releases_reserved_port(monkeypatch, error_type):
    def fail(*args):
        raise error_type("catalog loading interrupted")
    server = prepare(monkeypatch, fail)
    port = server.server_port
    if error_type is KeyboardInterrupt:
        view_dataset.main()
    else:
        with pytest.raises(error_type, match="catalog loading interrupted"):
            view_dataset.main()
    assert_released(server, port)


@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_stop_signals_release_port_and_restore_handlers(monkeypatch, signal_name):
    if not hasattr(signal, signal_name):
        pytest.skip("signal unavailable on this platform")
    server = prepare(monkeypatch, lambda *args: SimpleNamespace(scenes=[]))
    port = server.server_port
    signum = getattr(signal, signal_name)
    previous = signal.getsignal(signum)
    monkeypatch.setattr(server, "serve_forever", lambda: signal.raise_signal(signum))
    view_dataset.main()
    assert_released(server, port)
    assert signal.getsignal(signum) == previous
