"""app.main() takes the host and port from the environment, so the Docker image can
publish the app (GRADIO_SERVER_NAME=0.0.0.0) while a local run stays on 127.0.0.1."""

import app


class FakeUI:
    def __init__(self):
        self.kwargs = None

    def launch(self, **kwargs):
        self.kwargs = kwargs


def launch_with(monkeypatch, **env):
    for name in ("GRADIO_SERVER_NAME", "GRADIO_SERVER_PORT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    ui = FakeUI()
    monkeypatch.setattr(app, "require_api_key", lambda: "test")
    monkeypatch.setattr("music_support.graph.build_graph", lambda: None)
    monkeypatch.setattr(app, "build_ui", lambda graph: ui)
    app.main()
    return ui.kwargs


def test_local_run_stays_on_this_computer(monkeypatch):
    kwargs = launch_with(monkeypatch)
    assert kwargs["server_name"] == "127.0.0.1" and kwargs["server_port"] == 7860
    assert kwargs["inbrowser"] is True


def test_docker_settings_publish_the_app(monkeypatch):
    kwargs = launch_with(monkeypatch, GRADIO_SERVER_NAME="0.0.0.0", GRADIO_SERVER_PORT="8080")
    assert kwargs["server_name"] == "0.0.0.0" and kwargs["server_port"] == 8080
    assert kwargs["inbrowser"] is False  # no browser inside a container
