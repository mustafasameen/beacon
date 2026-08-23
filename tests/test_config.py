

# -- the file the README tells a reader to create ----------------------------------------------


def test_a_dotenv_file_beside_the_project_supplies_the_credential(tmp_path, monkeypatch):
    """The setup instructions say to copy .env.example to .env and put a key in it. If nothing
    reads that file, a reader who follows them is told the key is missing while it sits on disk."""
    from beacon import config

    (tmp_path / ".env").write_text(
        "BEACON_API_KEY=from-the-file\nBEACON_MODEL=a-model\n# a comment\n\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BEACON_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BEACON_MODEL", raising=False)
    monkeypatch.setattr(config, "_LOADED", False)

    assert config.api_key() == "from-the-file"
    assert config.model() == "a-model"


def test_a_value_already_exported_is_not_overridden_by_the_file(tmp_path, monkeypatch):
    """An operator who set a variable in their shell chose it deliberately."""
    from beacon import config

    (tmp_path / ".env").write_text("BEACON_API_KEY=from-the-file\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BEACON_API_KEY", "from-the-shell")
    monkeypatch.setattr(config, "_LOADED", False)

    assert config.api_key() == "from-the-shell"


def test_quotes_around_a_value_are_not_part_of_the_value(tmp_path, monkeypatch):
    from beacon import config

    (tmp_path / ".env").write_text('BEACON_API_KEY="quoted-key"\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BEACON_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(config, "_LOADED", False)

    assert config.api_key() == "quoted-key"


def test_no_dotenv_anywhere_is_not_an_error(tmp_path, monkeypatch):
    from beacon import config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "_LOADED", False)
    config.api_key()  # must not raise
