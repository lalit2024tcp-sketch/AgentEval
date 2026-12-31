from pathlib import Path

from typer.testing import CliRunner

from agenteval.cli.main import app
from agenteval.core.exceptions import ScenarioError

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


def test_scenarios_command_wires_options_to_workflow(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    calls: list[tuple[Path, str | None]] = []

    def workflow(*, project_root: Path, provider: object, reuse_from: str | None) -> list[object]:
        calls.append((project_root, reuse_from))
        return []

    monkeypatch.setattr("agenteval.cli.commands.run_scenarios_workflow", workflow)
    result = runner.invoke(
        app,
        ["scenarios", "--project-root", str(tmp_path), "--reuse-from", "v1"],
    )
    assert result.exit_code == 0
    assert calls == [(tmp_path, "v1")]


def test_cli_command_translates_domain_error_to_exit(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)

    def fail(**_: object) -> list[object]:
        raise ScenarioError("scenario workflow failed")

    monkeypatch.setattr("agenteval.cli.commands.run_scenarios_workflow", fail)
    result = runner.invoke(app, ["scenarios", "--project-root", str(tmp_path)])
    assert result.exit_code == 1
    assert "Error: scenario workflow failed" in result.output


def test_init_command_translates_domain_error_to_exit(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)

    def fail_init(**_: object) -> None:
        raise ScenarioError("init failed")

    monkeypatch.setattr("agenteval.cli.commands.run_init", fail_init)
    result = runner.invoke(app, ["init", "--config", str(tmp_path / "agenteval.yaml")])
    assert result.exit_code == 1
    assert "Error: init failed" in result.output


def test_cli_reports_approval_cancellation_without_success(monkeypatch: object, tmp_path: Path) -> None:
    import typer
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)

    def cancel(**_: object) -> None:
        raise typer.Abort()

    monkeypatch.setattr("agenteval.cli.commands.run_init", cancel)
    result = runner.invoke(app, ["init", "--config", str(tmp_path / "missing.yaml")])
    assert result.exit_code == 1
    assert "Operation cancelled" in result.output
    assert "Saved approved baseline" not in result.output


def test_init_reports_actionable_configuration_error(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    from agenteval.core.exceptions import ConfigurationError

    assert isinstance(monkeypatch, MonkeyPatch)

    def fail_init(**_: object) -> None:
        raise ConfigurationError("Invalid field workflow.entrypoint in config.yaml")

    monkeypatch.setattr("agenteval.cli.commands.run_init", fail_init)
    result = runner.invoke(app, ["init", "--config", str(tmp_path / "config.yaml")])
    assert result.exit_code == 1
    assert "workflow.entrypoint" in result.output
    assert "Saved approved baseline" not in result.output


def test_run_command_invokes_evaluation(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "agenteval.cli.commands.run_evaluation",
        lambda *args, **kwargs: calls.append((*args, kwargs)),
    )
    result = runner.invoke(app, ["run", "--project-root", str(tmp_path), "--repetitions", "2"])
    assert result.exit_code == 0
    assert calls[0][:2] == (tmp_path, 2)


def test_cli_command_propagates_unexpected_exception(monkeypatch: object, tmp_path: Path) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)

    def fail(**_: object) -> list[object]:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(
        "agenteval.cli.commands.run_scenarios_workflow",
        fail,
    )
    result = runner.invoke(app, ["scenarios", "--project-root", str(tmp_path)])
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "unexpected"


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

    # Invalid UTF-8 in manifest
    (agenteval_dir / "manifest.json").write_bytes(b"\xff\xfe\xfd")
    utf8_res = runner.invoke(app, ["run", "--project-root", str(tmp_path)])
    assert utf8_res.exit_code == 1
    assert "Failed to read" in utf8_res.output

    # Valid manifest pointing to invalid active artifact
    v1_dir = agenteval_dir / "versions" / "v1"
    v1_dir.mkdir(parents=True)
    (agenteval_dir / "manifest.json").write_text(
        '{"schema_version": 1, "active_version": "v1", "versions": ["v1"]}',
        encoding="utf-8",
    )
    (v1_dir / "config.json").write_text("{}", encoding="utf-8")
    (v1_dir / "specification.json").write_text("{}", encoding="utf-8")
    (v1_dir / "formalization.json").write_text("[]", encoding="utf-8")
    artifact_res = runner.invoke(app, ["run", "--project-root", str(tmp_path)])
    assert artifact_res.exit_code == 1
    assert "Invalid persisted baseline" in artifact_res.output
