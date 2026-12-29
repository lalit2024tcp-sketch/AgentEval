from pathlib import Path

from typer.testing import CliRunner

from agenteval.cli.main import app

runner = CliRunner()


def test_cli_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "init" in result.output
    assert "run" in result.output


def test_cli_subcommand_help() -> None:
    for cmd in ("init", "run"):
        result = runner.invoke(app, [cmd, "--help"])
        assert result.exit_code == 0
        assert cmd in result.output


def test_cli_run_fails_cleanly_when_baseline_missing_or_invalid(tmp_path: Path) -> None:
    missing_res = runner.invoke(app, ["run", "--project-root", str(tmp_path)])
    assert missing_res.exit_code == 1
    assert "Storage manifest not found" in missing_res.output

    agenteval_dir = tmp_path / "agenteval"
    agenteval_dir.mkdir()
    (agenteval_dir / "manifest.json").write_text("{bad-json", encoding="utf-8")
    invalid_res = runner.invoke(app, ["run", "--project-root", str(tmp_path)])
    assert invalid_res.exit_code == 1
    assert "Invalid storage manifest" in invalid_res.output
