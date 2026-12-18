import socket
from unittest import mock

import pytest
import requests
import torch
from torch import Tensor

from lightning.pytorch import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.serve.servable_module_validator import ServableModule, ServableModuleValidator
from tests_pytorch.helpers.runif import _xfail_gloo_windows


class ServableBoringModel(BoringModel, ServableModule):
    def configure_payload(self):
        return {"body": {"x": list(range(32))}}

    def configure_serialization(self):
        def deserialize(x):
            return torch.tensor(x, dtype=torch.float)

        def serialize(x):
            return x.tolist()

        return {"x": deserialize}, {"output": serialize}

    def serve_step(self, x: Tensor) -> dict[str, Tensor]:
        assert torch.equal(x, torch.arange(32, dtype=torch.float))
        return {"output": torch.tensor([0, 1])}

    def configure_response(self):
        return {"output": [0, 1]}


@pytest.mark.flaky(reruns=3)
def test_servable_module_validator():
    model = ServableBoringModel()
    callback = ServableModuleValidator()
    callback.on_train_start(Trainer(accelerator="cpu"), model)


@_xfail_gloo_windows
@pytest.mark.flaky(reruns=3)
def test_servable_module_validator_with_trainer(tmp_path, mps_count_0):
    callback = ServableModuleValidator()
    trainer = Trainer(
        default_root_dir=tmp_path,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=0,
        callbacks=[callback],
        strategy="ddp_spawn",
        devices=2,
    )
    trainer.fit(ServableBoringModel())


@pytest.mark.timeout(30)
def test_servable_module_validator_server_not_responding():
    # something accepts connections on the port but never answers: the validator must still give up
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        callback = ServableModuleValidator(port=sock.getsockname()[1], timeout=1)
        with (
            mock.patch("lightning.pytorch.serve.servable_module_validator.Process") as process_cls,
            pytest.raises(Exception, match="The server didn't start within 1 seconds"),
        ):
            callback.on_train_start(Trainer(accelerator="cpu"), ServableBoringModel())
    process_cls.return_value.kill.assert_called_once()


def test_servable_module_validator_request_timeout_kills_server():
    callback = ServableModuleValidator(timeout=1)
    with (
        mock.patch("lightning.pytorch.serve.servable_module_validator.Process") as process_cls,
        mock.patch("requests.get", return_value=mock.Mock(status_code=200)) as get,
        mock.patch("requests.post", side_effect=requests.exceptions.ReadTimeout) as post,
        pytest.raises(requests.exceptions.ReadTimeout),
    ):
        callback.on_train_start(Trainer(accelerator="cpu"), ServableBoringModel())
    assert get.call_args.kwargs["timeout"] == 1
    assert post.call_args.kwargs["timeout"] == 1
    process_cls.return_value.kill.assert_called_once()
