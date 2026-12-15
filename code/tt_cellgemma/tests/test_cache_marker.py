import json

import pytest

from tt_cellgemma.tt.model import cache_dir, cached_key, cached_layers, mark_complete, weights_revision

REV = "6212145e0131d3744171739ea5232afc6aaa7c76"


def test_weights_revision(tmp_path):
    hub = tmp_path / "snapshots" / REV
    hub.mkdir(parents=True)
    assert weights_revision(hub) == REV
    local = tmp_path / "cellgemma-e4b"
    local.mkdir()
    with pytest.raises(FileNotFoundError):
        weights_revision(local)
    (local / "snapshot.json").write_text(json.dumps({"revision": REV}))
    assert weights_revision(local) == REV


def test_marker_round_trip(tmp_path):
    path = cache_dir(tmp_path, REV, "bf16")
    (path / "layer_0").mkdir(parents=True)
    (path / "layer_0" / "w.tensorbin").write_bytes(b"x")
    assert cached_layers(path, REV, "bf16") == 0
    mark_complete(path, REV, "bf16", 42)
    assert cached_layers(path, REV, "bf16") == 42
    assert cached_layers(path, REV, "bfp8") == 0
    (path / "layer_0" / "w.tensorbin").unlink()
    assert cached_layers(path, REV, "bf16") == 0


def test_cached_key():
    k = cached_key(2)
    assert k("model.embed_tokens.weight") and k("model.layers.1.mlp.up_proj.weight")
    assert not k("model.layers.2.mlp.up_proj.weight")
    assert not cached_key(0)("model.norm.weight")


def test_a_cache_built_by_another_tt_metal_is_not_reused(tmp_path):
    from tt_cellgemma.tt import model

    path = cache_dir(tmp_path, REV, "bf16")
    path.mkdir(parents=True)
    (path / "w.tensorbin").write_bytes(b"x")
    mark_complete(path, REV, "bf16", 42)
    meta = json.loads((path / model.MARKER).read_text())
    assert meta["tt_metal"] == model.TT_METAL_SHA == "18b718f8cc9c9f15ecec754e28489d1dc915dd81"
    (path / model.MARKER).write_text(json.dumps({**meta, "tt_metal": "0" * 40}))
    assert cached_layers(path, REV, "bf16") == 0
