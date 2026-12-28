import os
import re
from io import BytesIO
from pathlib import Path

import pytest
import torch

import tests_pytorch.helpers.pipelines as pipes
from lightning.pytorch.core.module import _TORCH_TRT_AVAILABLE
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from lightning.pytorch.utilities.imports import _TORCH_EQUAL_2_9
from tests_pytorch.helpers.runif import RunIf

if _TORCH_TRT_AVAILABLE:
    from torch_tensorrt import ENABLED_FEATURES

    # the TS frontend ships in `libtorchtrt.so`, which the `+cuXXX` wheels omit since 2.13.0
    _TORCH_TRT_TS_AVAILABLE = bool(ENABLED_FEATURES.torchscript_frontend)
else:
    _TORCH_TRT_TS_AVAILABLE = False

# keep both `ir="ts"` skips separate so the report names the one that applies
_skip_ts_ir = [
    pytest.mark.skipif(bool(_TORCH_EQUAL_2_9), reason="TorchScript IR crashes with torch_tensorrt on PyTorch 2.9"),
    pytest.mark.skipif(
        not _TORCH_TRT_TS_AVAILABLE,
        reason="torch_tensorrt build does not include the TorchScript frontend (libtorchtrt.so)",
    ),
]


@pytest.mark.skipif(_TORCH_TRT_AVAILABLE, reason="Run this test only if tensorrt is not available.")
def test_missing_tensorrt_package():
    model = BoringModel()
    with pytest.raises(
        ModuleNotFoundError,
        match=re.escape(f"`{type(model).__name__}.to_tensorrt` requires `torch_tensorrt` to be installed. "),
    ):
        model.to_tensorrt("model.trt")


def test_tensorrt_restores_training_mode_and_device_on_error(monkeypatch):
    import sys
    import types

    import lightning.pytorch.core.module as module_mod

    monkeypatch.setattr(module_mod, "_TORCH_TRT_AVAILABLE", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _fake_to(self, device, *args, **kwargs):
        self._device = torch.device(device)
        return self

    # Simulate CUDA device transfer without attempting real tensor CUDA allocation on CPU-only builds
    monkeypatch.setattr(BoringModel, "to", _fake_to)

    model = BoringModel()
    model.train(True)
    model.example_input_array = None

    with pytest.raises(ValueError, match="Could not export to TensorRT"):
        model.to_tensorrt("model.trt")
    assert model.training
    assert model.device == torch.device("cpu")

    fake_trt = types.ModuleType("torch_tensorrt")

    def _failing_compile(module, *args, **kwargs):
        assert not module.training
        assert module.device.type == "cuda"
        raise RuntimeError("trt compile failed")

    fake_trt.compile = _failing_compile
    monkeypatch.setitem(sys.modules, "torch_tensorrt", fake_trt)
    monkeypatch.setattr(model, "_apply_batch_transfer_handler", lambda x: x)

    with pytest.raises(RuntimeError, match="trt compile failed"):
        model.to_tensorrt("model.trt", input_sample=torch.randn(1, 32))
    assert model.training
    assert model.device == torch.device("cpu")


@RunIf(tensorrt=True, min_torch="2.2.0")
def test_tensorrt_with_wrong_default_device(tmp_path):
    model = BoringModel()
    input_sample = torch.randn((1, 32))
    file_path = os.path.join(tmp_path, "model.trt")
    with pytest.raises(MisconfigurationException):
        model.to_tensorrt(file_path, input_sample, default_device="cpu")


@RunIf(tensorrt=True, min_cuda_gpus=1, min_torch="2.2.0")
def test_tensorrt_saves_with_input_sample(tmp_path):
    model = BoringModel()
    ori_device = model.device
    input_sample = torch.randn((1, 32))

    file_path = os.path.join(tmp_path, "model.trt")
    model.to_tensorrt(file_path, input_sample)

    assert os.path.isfile(file_path)
    assert os.path.getsize(file_path) > 4e2
    assert model.device == ori_device

    file_path = Path(tmp_path) / "model.trt"
    model.to_tensorrt(file_path, input_sample)
    assert os.path.isfile(file_path)
    assert os.path.getsize(file_path) > 4e2
    assert model.device == ori_device

    file_path = BytesIO()
    model.to_tensorrt(file_path, input_sample)
    assert len(file_path.getvalue()) > 4e2


@RunIf(tensorrt=True, min_cuda_gpus=1, min_torch="2.2.0")
def test_tensorrt_error_if_no_input(tmp_path):
    model = BoringModel()
    model.example_input_array = None
    file_path = os.path.join(tmp_path, "model.trt")

    with pytest.raises(
        ValueError,
        match=r"Could not export to TensorRT since neither `input_sample` nor "
        r"`model.example_input_array` attribute is set.",
    ):
        model.to_tensorrt(file_path)


@RunIf(tensorrt=True, min_cuda_gpus=2, min_torch="2.2.0")
def test_tensorrt_saves_on_multi_gpu(tmp_path):
    trainer_options = {
        "default_root_dir": tmp_path,
        "max_epochs": 1,
        "limit_train_batches": 10,
        "limit_val_batches": 10,
        "accelerator": "gpu",
        "devices": [0, 1],
        "strategy": "ddp_spawn",
        "enable_progress_bar": False,
    }

    model = BoringModel()
    model.example_input_array = torch.randn((4, 32))

    pipes.run_model_test(trainer_options, model, min_acc=0.08)

    file_path = os.path.join(tmp_path, "model.trt")
    model.to_tensorrt(file_path)

    assert os.path.exists(file_path)


@pytest.mark.parametrize(
    ("ir", "export_type"),
    [
        ("default", torch.fx.GraphModule),
        ("dynamo", torch.fx.GraphModule),
        pytest.param("ts", torch.jit.ScriptModule, marks=_skip_ts_ir),
    ],
)
@RunIf(tensorrt=True, min_cuda_gpus=1, min_torch="2.2.0")
def test_tensorrt_save_ir_type(ir, export_type):
    model = BoringModel()
    model.example_input_array = torch.randn((4, 32))

    ret = model.to_tensorrt(ir=ir)
    assert isinstance(ret, export_type)


@pytest.mark.parametrize(
    "output_format",
    ["exported_program", "torchscript"],
)
@pytest.mark.parametrize(
    "ir",
    [
        "default",
        "dynamo",
        pytest.param("ts", marks=_skip_ts_ir),
    ],
)
@RunIf(tensorrt=True, min_cuda_gpus=1, min_torch="2.2.0")
def test_tensorrt_export_reload(output_format, ir, tmp_path):
    if ir == "ts" and output_format == "exported_program":
        pytest.skip("TorchScript cannot be exported as exported_program")

    import torch_tensorrt

    model = BoringModel()
    model.cuda().eval()
    model.example_input_array = torch.ones((4, 32))

    file_path = os.path.join(tmp_path, "model.trt")
    model.to_tensorrt(file_path, output_format=output_format, ir=ir)

    loaded_model = torch_tensorrt.load(file_path)
    if output_format == "exported_program":
        loaded_model = loaded_model.module()

    with torch.no_grad(), torch.inference_mode():
        model_output = model(model.example_input_array.to("cuda"))
        jit_output = loaded_model(model.example_input_array.to("cuda"))

    assert torch.allclose(model_output, jit_output, rtol=1e-03, atol=1e-06)
