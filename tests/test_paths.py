import pytest

from chalcedon.paths import (
    get_data_path,
    get_repository_path,
    get_visuals_path,
    prefix_visual_filename,
)


def test_visual_prefix_is_idempotent_and_preserves_input_type(tmp_path):
    path = tmp_path / 'caustic.png'
    prefixed = tmp_path / 'chalcedon_caustic.png'

    assert prefix_visual_filename(path) == prefixed
    assert prefix_visual_filename(prefixed) == prefixed
    assert prefix_visual_filename(str(path)) == str(prefixed)


def test_visual_filename_prefix_is_idempotent_and_preserves_input_type(tmp_path):
    path = tmp_path / 'caustic.png'
    prefixed = tmp_path / 'chalcedon_caustic.png'

    assert prefix_visual_filename(path) == prefixed
    assert prefix_visual_filename(prefixed) == prefixed
    assert prefix_visual_filename(str(path)) == str(prefixed)


def test_repository_runtime_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("CHALCEDON_PATH", str(tmp_path))

    assert get_repository_path() == tmp_path
    assert get_data_path() == tmp_path / "data"
    assert get_visuals_path() == tmp_path / "visuals"


def test_repository_path_is_required(monkeypatch):
    monkeypatch.delenv("CHALCEDON_PATH", raising=False)

    with pytest.raises(EnvironmentError, match="CHALCEDON_PATH"):
        get_repository_path()