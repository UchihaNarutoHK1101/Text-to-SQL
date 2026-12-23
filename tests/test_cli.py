from typer.testing import CliRunner

from text2sql import cli

runner = CliRunner()


def test_help_lists_commands():
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.output
    assert "model-check" in result.output


def test_doctor_prints_each_line(monkeypatch):
    monkeypatch.setattr(cli, "collect_report", lambda: [("GPU", "RTX"), ("Python", "3.11")])
    result = runner.invoke(cli.app, ["doctor"])
    assert result.exit_code == 0
    assert result.output.splitlines() == ["GPU: RTX", "Python: 3.11"]


def test_model_check_reads_config_without_loading_model(monkeypatch):
    seen = []

    def fake_generate(config):
        seen.append(config)
        return {"text": "SELECT 1", "device": "cpu"}

    monkeypatch.setattr(cli, "generate_once", fake_generate)
    result = runner.invoke(cli.app, ["model-check"])
    assert result.exit_code == 0
    assert seen[0].model == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert result.output.splitlines() == ["SELECT 1", "device: cpu"]
