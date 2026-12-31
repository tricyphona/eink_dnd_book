"""Tests for vocabulary building and label encoding."""

import json

import pytest
from ocr_service.vocabulary import (
    LabelEncoder,
    build_vocabulary,
    load_vocabulary,
    parse_label,
    save_vocabulary,
)


def test_parse_label_single_char() -> None:
    assert parse_label("img_7_12.bmp") == "7"


def test_parse_label_multi_char() -> None:
    assert parse_label("img_-10_0.bmp") == "-10"


def test_parse_label_plus_sign() -> None:
    assert parse_label("img_+_3.png") == "+"


def test_parse_label_rejects_nonconforming_names() -> None:
    assert parse_label("photo.png") is None
    assert parse_label("img_7.bmp") is None
    assert parse_label("img__0.bmp") is None


def test_build_vocabulary_is_sorted_char_set() -> None:
    assert build_vocabulary(["-10", "7", "+3"]) == ["+", "-", "0", "1", "3", "7"]


def test_encoder_index_layout() -> None:
    encoder = LabelEncoder(vocabulary=["0", "1"], max_len=3)
    assert encoder.unk_index == 2
    assert encoder.pad_index == 2
    assert encoder.blank_index == 3
    assert encoder.num_classes == 4


def test_encode_decode_roundtrip() -> None:
    encoder = LabelEncoder(vocabulary=["+", "-", "0", "1"], max_len=4)
    encoded, lengths = encoder.encode(["+1", "-10"])
    assert lengths == [2, 3]
    assert encoded[0] == [0, 3]
    assert encoded[1] == [1, 3, 2]
    assert encoder.decode(encoded[1]) == "-10"


def test_encode_unknown_char_maps_to_unk() -> None:
    encoder = LabelEncoder(vocabulary=["0"], max_len=2)
    encoded, _ = encoder.encode(["0x"])
    assert encoded[0] == [0, encoder.unk_index]


def test_encode_rejects_overlong_labels() -> None:
    encoder = LabelEncoder(vocabulary=["0"], max_len=1)
    with pytest.raises(ValueError):
        encoder.encode(["00"])


def test_pad_uses_pad_index() -> None:
    encoder = LabelEncoder(vocabulary=["0", "1"], max_len=3)
    encoded, _ = encoder.encode(["1"])
    padded = encoder.pad(encoded)
    assert padded.shape == (1, 3)
    assert padded[0, 0] == 1
    assert list(padded[0, 1:]) == [encoder.pad_index, encoder.pad_index]


def test_save_load_roundtrip(tmp_path) -> None:
    encoder = LabelEncoder(vocabulary=["a", "b"], max_len=5)
    path = tmp_path / "vocab.json"
    save_vocabulary(encoder, path)
    loaded = load_vocabulary(path)
    assert loaded == encoder
    assert json.loads(path.read_text(encoding="utf-8"))["blank_index"] == 3
