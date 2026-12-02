import os
from pathlib import Path

import pytest
from gauntlet.cli import app
from typer.testing import CliRunner

KEY = "GAUNTLET_TEST_DOTENV_KEY"


@pytest.fixture
def env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / ".env").write_text(f"{KEY}=from-file\n")
    monkeypatch.chdir(tmp_path)
    # setenv first so monkeypatch restores (removes) KEY after the test, even though
    # load_dotenv writes to os.environ behind its back.
    monkeypatch.setenv(KEY, "")
    monkeypatch.delenv(KEY)
    return tmp_path


def test_dotenv_loaded_from_cwd(env_file: Path) -> None:
    result = CliRunner().invoke(app, ["show", "--help"])

    assert result.exit_code == 0
    assert os.environ[KEY] == "from-file"
    assert "from-file" not in result.output


def test_shell_env_wins_over_dotenv(env_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY, "from-shell")

    CliRunner().invoke(app, ["show", "--help"])

    assert os.environ[KEY] == "from-shell"
