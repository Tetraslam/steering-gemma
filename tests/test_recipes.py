import json

import pytest

from tui.recipes import (
    RecipeError,
    RecipeStore,
    format_mix,
    parse_mix,
    parse_share_line,
)


def test_format_and_parse_round_trip():
    mix = [
        {"name": "happy", "magnitude": 3.0},
        {"name": "poetic", "magnitude": 2.5},
        {"name": "formal", "magnitude": -2.0},
    ]
    line = format_mix(mix)
    assert line == "happy +3, poetic +2.5, formal -2"
    assert parse_mix(line) == mix


def test_parse_accepts_ui_and_cli_spellings():
    assert parse_mix("formal −2, pirate=1.5, verbose - 0.5") == [
        {"name": "formal", "magnitude": -2.0},
        {"name": "pirate", "magnitude": 1.5},
        {"name": "verbose", "magnitude": -0.5},
    ]


def test_parse_clamps_drops_zero_and_keeps_last_duplicate():
    assert parse_mix("happy +40, pirate 0, happy -12") == [{"name": "happy", "magnitude": -10.0}]


@pytest.mark.parametrize("bad", ["", "happy", "happy +", "happy +three", "pirate 0", "a b +1"])
def test_parse_rejects_garbage(bad):
    with pytest.raises(RecipeError):
        parse_mix(bad)


def test_share_line():
    name, mix = parse_share_line("tetraslam mode: happy +3, poetic +2, formal -2")
    assert name == "tetraslam mode"
    assert [s["name"] for s in mix] == ["happy", "poetic", "formal"]
    with pytest.raises(RecipeError):
        parse_share_line("no colon here +3")
    with pytest.raises(RecipeError):
        parse_share_line(": happy +3")


def test_store_persists_overwrites_and_deletes(tmp_path):
    path = tmp_path / "nested" / "recipes.json"
    store = RecipeStore(path)
    store.save("sunny", [{"name": "happy", "magnitude": 4.0}, {"name": "pirate", "magnitude": 0.0}])
    store.save("salty", [{"name": "pirate", "magnitude": 5.0}])
    store.save("sunny", [{"name": "happy", "magnitude": 6.0}])

    reloaded = RecipeStore(path)
    assert [r.name for r in reloaded.all()] == ["salty", "sunny"]
    assert reloaded.get("sunny").steering == [{"name": "happy", "magnitude": 6.0}]

    assert reloaded.delete("salty") is True
    assert reloaded.delete("salty") is False
    assert [r["name"] for r in json.loads(path.read_text())["recipes"]] == ["sunny"]


def test_store_refuses_empty_mix_and_bad_names(tmp_path):
    store = RecipeStore(tmp_path / "r.json")
    with pytest.raises(RecipeError):
        store.save("flat", [{"name": "happy", "magnitude": 0.0}])
    with pytest.raises(RecipeError):
        store.save("bad/name", [{"name": "happy", "magnitude": 1.0}])
    assert not (tmp_path / "r.json").exists()


def test_store_survives_corrupt_file(tmp_path):
    path = tmp_path / "r.json"
    path.write_text("{not json")
    assert RecipeStore(path).all() == []
    path.write_text(json.dumps({"recipes": [{"name": "ok", "steering": [{"name": "happy", "magnitude": 1}]}, {"oops": 1}]}))
    assert [r.name for r in RecipeStore(path).all()] == ["ok"]
