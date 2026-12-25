import sys
from unittest.mock import ANY, Mock

import pytest
import torch

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.demos.boring_classes import BoringDataModule, BoringModel
from tests_pytorch.conftest import mock_cuda_count, mock_mps_count
from tests_pytorch.helpers.runif import RunIf


def create_boring_checkpoint(tmp_path, model, accelerator="cuda"):
    checkpoint_callback = ModelCheckpoint(dirpath=tmp_path, filename="checkpoint")
    trainer = pl.Trainer(
        default_root_dir=tmp_path,
        logger=False,
        devices=1,
        accelerator=accelerator,
        max_epochs=1,
        enable_model_summary=False,
        enable_progress_bar=False,
        callbacks=[checkpoint_callback],
    )
    trainer.fit(model)


@pytest.mark.parametrize(
    "accelerator",
    [
        "cpu",
        pytest.param("cuda", marks=RunIf(min_cuda_gpus=1)),
        pytest.param("mps", marks=RunIf(mps=True)),
    ],
)
def test_load_from_checkpoint_map_location_automatic(accelerator, tmp_path, monkeypatch):
    """Test that the default `map_location` provided by Lightning moves parameters to CPU if the accelerator is not
    available at the time of loading."""
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator=accelerator)

    # The checkpoint contains tensors with storage tag on the accelerator
    checkpoint = torch.load(f"{tmp_path}/checkpoint.ckpt", weights_only=True)
    assert checkpoint["state_dict"]["layer.weight"].device.type.startswith(accelerator)

    # Pretend that the accelerator is not available
    mock_cuda_count(monkeypatch, 0)
    mock_mps_count(monkeypatch, 0)

    model = BoringModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt")
    _ = BoringDataModule.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt")
    assert model.device.type == "cpu"
    assert model.layer.weight.device.type == "cpu"


@pytest.mark.parametrize(
    "map_location", [None, "cpu", torch.device("cpu"), lambda storage, loc: storage, {"cpu": "cpu"}]
)
def test_load_from_checkpoint_map_location_cpu(tmp_path, map_location):
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator="cpu")
    model = BoringModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    _ = BoringDataModule.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    assert model.device.type == "cpu"


@RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(
    "map_location", [None, "cuda", torch.device("cuda"), lambda storage, loc: storage.cuda(), {"cpu": "cuda"}]
)
def test_load_from_checkpoint_map_location_gpu(tmp_path, map_location):
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator="cuda")
    model = BoringModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    _ = BoringDataModule.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    assert model.device.type == "cuda"


@RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize("map_location", ["cpu", torch.device("cpu"), lambda storage, loc: storage, {"cuda": "cpu"}])
def test_load_from_checkpoint_map_location_gpu_to_cpu(tmp_path, map_location):
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator="cpu")
    model = BoringModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    _ = BoringDataModule.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    assert model.device.type == "cpu"


@RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(
    "map_location", ["cuda", torch.device("cuda"), lambda storage, loc: storage.cuda(), {"cpu": "cuda"}]
)
def test_load_from_checkpoint_map_location_cpu_to_gpu(tmp_path, map_location):
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator="cpu")
    model = BoringModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    _ = BoringDataModule.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=map_location)
    assert model.device.type == "cuda"


@RunIf(min_cuda_gpus=1)
def test_load_from_checkpoint_device_placement_with_extra_state(tmp_path):
    """Test that the device gets chosen based on the device of the saved tensors in the checkpoint."""

    class ExtraStateModel(BoringModel):
        def get_extra_state(self):
            return {"extra": "state"}  # state without tensors

        def set_extra_state(self, state):
            pass

    create_boring_checkpoint(tmp_path, ExtraStateModel(), accelerator="cuda")
    model = ExtraStateModel.load_from_checkpoint(f"{tmp_path}/checkpoint.ckpt", map_location=None)
    assert model.device.type == "cuda"


def test_load_from_checkpoint_warn_on_empty_state_dict(tmp_path):
    """Test that checkpoints can be loaded with an empty state dict and that the appropriate warning is raised."""
    create_boring_checkpoint(tmp_path, BoringModel(), accelerator="cpu")
    # Now edit so the state_dict is empty
    checkpoint = torch.load(tmp_path / "checkpoint.ckpt", weights_only=True)
    checkpoint["state_dict"] = {}
    torch.save(checkpoint, tmp_path / "checkpoint.ckpt")

    with pytest.warns(UserWarning, match="contains no parameters"):
        model = BoringModel.load_from_checkpoint(tmp_path / "checkpoint.ckpt", strict=False)
    assert model.device.type == "cpu"


@pytest.mark.parametrize(
    ("strict", "strict_loading", "expected"),
    [
        (None, None, True),
        (None, True, True),
        (None, False, False),
        (True, None, True),
        (True, True, True),
        (True, False, "error"),
        (False, None, False),
        (False, True, "error"),
        (False, False, False),
    ],
)
def test_load_from_checkpoint_strict(strict, strict_loading, expected, tmp_path):
    """Test that strict loading works both with the `strict` argument and the model's `strict_loading` attribute."""

    class LoadingModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.strict_loading = strict_loading

    LoadingModel.load_state_dict = Mock()

    create_boring_checkpoint(tmp_path, LoadingModel(), accelerator="cpu")

    if expected == "error":
        with pytest.raises(ValueError, match="in conflict with .*strict_loading"):
            LoadingModel.load_from_checkpoint(tmp_path / "checkpoint.ckpt", strict=strict)
    else:
        model = LoadingModel.load_from_checkpoint(tmp_path / "checkpoint.ckpt", strict=strict)
        model.load_state_dict.assert_called_once_with(ANY, strict=expected)


def test_load_from_checkpoint_blocks_untrusted_instantiator(tmp_path):
    """A checkpoint pointing ``_instantiator`` at an arbitrary import target must be rejected, not executed."""
    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {"_instantiator": "os.system"},
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "malicious.ckpt"
    torch.save(checkpoint, ckpt_path)

    with pytest.raises(ValueError, match="not in the allowlist of trusted instantiators"):
        BoringModel.load_from_checkpoint(ckpt_path, strict=False)


def test_load_from_checkpoint_allows_lightning_instantiator(tmp_path, monkeypatch):
    """An allowlisted instantiator is still resolved and used to build the model."""
    import lightning.pytorch.cli as cli

    instantiator = Mock(side_effect=lambda cls, kwargs: cls())
    monkeypatch.setattr(cli, "instantiate_module", instantiator)

    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {"_instantiator": "lightning.pytorch.cli.instantiate_module"},
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "checkpoint.ckpt"
    torch.save(checkpoint, ckpt_path)

    model = BoringModel.load_from_checkpoint(ckpt_path, strict=False)
    assert isinstance(model, BoringModel)
    instantiator.assert_called_once()


def test_load_from_checkpoint_blocks_non_string_instantiator(tmp_path):
    """A non-string ``_instantiator`` must be rejected instead of failing on the allowlist lookup."""
    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {"_instantiator": ["os", "system"]},
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "malicious.ckpt"
    torch.save(checkpoint, ckpt_path)

    with pytest.raises(ValueError, match="not in the allowlist of trusted instantiators"):
        BoringModel.load_from_checkpoint(ckpt_path, strict=False)


def test_load_from_checkpoint_blocks_unimported_class_path(tmp_path, monkeypatch):
    """A ``_class_path`` living in a module that is not imported yet must not be imported to resolve it."""
    module_name = "unimported_checkpoint_class_path"
    (tmp_path / f"{module_name}.py").write_text("raise AssertionError('the module must not be imported')")
    monkeypatch.syspath_prepend(tmp_path)

    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {
            "_instantiator": "lightning.pytorch.cli.instantiate_module",
            "_class_path": f"{module_name}.AnyModel",
        },
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "malicious.ckpt"
    torch.save(checkpoint, ckpt_path)

    with pytest.raises(ValueError, match="does not resolve to an already imported subclass"):
        pl.LightningModule.load_from_checkpoint(ckpt_path, strict=False)
    assert module_name not in sys.modules


@pytest.mark.parametrize(
    "class_path",
    [
        "collections.OrderedDict",
        "subprocess.Popen",
        f"{BoringDataModule.__module__}.{BoringDataModule.__qualname__}",
        ["not", "a", "string"],
    ],
)
def test_load_from_checkpoint_blocks_class_path_outside_hierarchy(tmp_path, class_path):
    """An imported ``_class_path`` that is not a subclass of the loaded class must be rejected."""
    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {
            "_instantiator": "lightning.pytorch.cli.instantiate_module",
            "_class_path": class_path,
        },
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "malicious.ckpt"
    torch.save(checkpoint, ckpt_path)

    with pytest.raises(ValueError, match="does not resolve to an already imported subclass"):
        pl.LightningModule.load_from_checkpoint(ckpt_path, strict=False)


def test_load_from_checkpoint_allows_imported_subclass_class_path(tmp_path, monkeypatch):
    """A ``_class_path`` naming an already imported subclass is still accepted."""
    import lightning.pytorch.cli as cli

    instantiator = Mock(side_effect=lambda cls, kwargs: BoringModel())
    monkeypatch.setattr(cli, "instantiate_module", instantiator)

    checkpoint = {
        "state_dict": {},
        "hyper_parameters": {
            "_instantiator": "lightning.pytorch.cli.instantiate_module",
            "_class_path": f"{BoringModel.__module__}.{BoringModel.__qualname__}",
        },
        "pytorch-lightning_version": pl.__version__,
    }
    ckpt_path = tmp_path / "checkpoint.ckpt"
    torch.save(checkpoint, ckpt_path)

    model = pl.LightningModule.load_from_checkpoint(ckpt_path, strict=False)
    assert isinstance(model, BoringModel)
    instantiator.assert_called_once()


@pytest.fixture
def rng_checkpoint(tmp_path):
    path = tmp_path / "model.ckpt"
    state = BoringModel().state_dict()
    torch.save({"state_dict": state, "pytorch-lightning_version": pl.__version__}, path)
    return path, state


@pytest.mark.parametrize(("kwargs", "preserved"), [({}, False), ({"preserve_rng_state": True}, True)])
def test_load_from_checkpoint_rng_state(rng_checkpoint, kwargs, preserved):
    path, state = rng_checkpoint
    before = torch.get_rng_state()
    model = BoringModel.load_from_checkpoint(path, **kwargs)
    assert torch.equal(before, torch.get_rng_state()) == preserved
    assert torch.equal(model.layer.weight, state["layer.weight"])
    assert torch.equal(model.layer.bias, state["layer.bias"])


def test_load_from_checkpoint_rng_partial(tmp_path):
    path = tmp_path / "model.ckpt"
    weight = BoringModel().state_dict()["layer.weight"]
    torch.save({"state_dict": {"layer.weight": weight}, "pytorch-lightning_version": pl.__version__}, path)

    before = torch.get_rng_state()
    with pytest.warns(UserWarning, match="layer.bias"):
        model = BoringModel.load_from_checkpoint(path, strict=False, preserve_rng_state=True)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(model.layer.weight, weight)
    # The missing bias keeps its initial value from the same RNG state.
    assert torch.equal(model.layer.bias, BoringModel().layer.bias)


def test_load_from_checkpoint_rng_configure_model_and_hook(rng_checkpoint):
    class DeferredModel(pl.LightningModule):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.sample = torch.rand(1)

        def configure_model(self):
            self.deferred_sample = torch.rand(1)
            self.layer = torch.nn.Linear(32, 2)

        def on_load_checkpoint(self, checkpoint):
            assert "preserve_rng_state" not in checkpoint["hyper_parameters"]
            self.hook_sample = torch.rand(1)

    path, state = rng_checkpoint
    generator = torch.Generator().set_state(torch.get_rng_state())
    expected = torch.rand(1, generator=generator)
    model = DeferredModel.load_from_checkpoint(path, preserve_rng_state=True)
    assert torch.equal(model.sample, expected)
    assert torch.equal(model.hook_sample, expected)
    assert torch.equal(torch.get_rng_state(), generator.get_state())
    assert torch.equal(model.deferred_sample, torch.rand(1, generator=generator))
    assert torch.equal(model.layer.weight, state["layer.weight"])


@pytest.mark.parametrize("fail_in_init", [True, False])
def test_load_from_checkpoint_rng_exception(rng_checkpoint, fail_in_init):
    class FailingModel(BoringModel):
        def __init__(self):
            super().__init__()
            if fail_in_init:
                raise RuntimeError("initialization failed")

        def configure_model(self):
            torch.rand(1)
            raise RuntimeError("initialization failed")

    path, _ = rng_checkpoint
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="initialization failed"):
        FailingModel.load_from_checkpoint(path, preserve_rng_state=True)
    assert torch.equal(before, torch.get_rng_state())


def test_load_from_checkpoint_rng_saved_hyperparameter(tmp_path):
    class Model(BoringModel):
        def __init__(self, preserve_rng_state):
            super().__init__()
            self.value = preserve_rng_state

    path = tmp_path / "model.ckpt"
    checkpoint = {
        "state_dict": BoringModel().state_dict(),
        "hyper_parameters": {"preserve_rng_state": False},
        "pytorch-lightning_version": pl.__version__,
    }
    torch.save(checkpoint, path)
    before = torch.get_rng_state()
    model = Model.load_from_checkpoint(path, preserve_rng_state=True)
    assert model.value is False
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("initialized", [False, True])
def test_load_from_checkpoint_rng_cuda(rng_checkpoint, monkeypatch, initialized):
    path, _ = rng_checkpoint
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    get_cuda_rng = Mock(return_value=[])
    set_cuda_rng = Mock()
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", get_cuda_rng)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", set_cuda_rng)
    BoringModel.load_from_checkpoint(path, preserve_rng_state=True)
    assert get_cuda_rng.call_count == set_cuda_rng.call_count == int(initialized)


def test_load_from_checkpoint_rng_datamodule(tmp_path):
    class DataModule(pl.LightningDataModule):
        def __init__(self, preserve_rng_state):
            super().__init__()
            self.value = preserve_rng_state
            self.sample = torch.rand(1)

    path = tmp_path / "data.ckpt"
    checkpoint = {
        "datamodule_hyper_parameters": {"preserve_rng_state": False},
        "pytorch-lightning_version": pl.__version__,
    }
    torch.save(checkpoint, path)
    before = torch.get_rng_state()
    data = DataModule.load_from_checkpoint(path, preserve_rng_state=True)
    assert data.value is True
    assert not torch.equal(before, torch.get_rng_state())
