import pytest
from inference.validate import validate_file


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        validate_file("khong_ton_tai.png")


def test_modality(tmp_path):
    p = tmp_path / "a.png"; p.write_bytes(b"x")
    q = tmp_path / "b.wav"; q.write_bytes(b"x")
    assert validate_file(str(p)) == "image"
    assert validate_file(str(q)) == "audio"


def test_unsupported(tmp_path):
    p = tmp_path / "a.jpg"; p.write_bytes(b"x")
    with pytest.raises(ValueError):
        validate_file(str(p))
