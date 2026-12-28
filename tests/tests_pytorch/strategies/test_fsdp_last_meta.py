from pathlib import Path

import torch

from lightning.pytorch.strategies.fsdp import FSDPStrategy


def test_sharded_resave_drops_metadata_before_rewriting_shards(tmp_path, monkeypatch):
    path = tmp_path / "last.ckpt"
    path.mkdir()
    torch.save({"global_step": 2, "marker_step": 2}, path / "meta.pt")

    def fake_save(state, dest):
        fake_save.meta_exists = (Path(dest) / "meta.pt").is_file()
        (Path(dest) / "shard").write_text("4")

    monkeypatch.setattr("lightning.pytorch.strategies.fsdp._distributed_checkpoint_save", fake_save)
    strategy = FSDPStrategy(state_dict_type="sharded")
    strategy.save_checkpoint(
        {"state_dict": {}, "optimizer_states": [], "global_step": 4, "marker_step": 4},
        path,
    )
    meta = torch.load(path / "meta.pt", weights_only=False)
    assert fake_save.meta_exists is False
    assert meta["global_step"] == 4
    assert meta["marker_step"] == 4
    assert (path / "shard").read_text() == "4"
