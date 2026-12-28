# Copyright The Lightning AI team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.optim import Optimizer

from lightning.pytorch import Trainer
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.plugins import MixedPrecision
from lightning.pytorch.utilities import GradClipAlgorithmType
from lightning.pytorch.utilities.imports import _TORCH_GREATER_EQUAL_2_11
from tests_pytorch.helpers.runif import RunIf


@pytest.mark.parametrize("as_keyword", [True, False])
def test_scaler_step_tracks_fused_overflow_flag(as_keyword):
    class FusedOptimizer(Optimizer):
        def step(self, *, found_inf=None):
            flag = self.found_inf if found_inf is None else found_inf
            flag.fill_(1)

    optimizer = FusedOptimizer([nn.Parameter(torch.zeros(()))], {})
    flag = torch.tensor(0.0)
    if not as_keyword:
        optimizer.found_inf = flag
    scaler = Mock()
    scaler.step.side_effect = lambda opt: opt.step(**({"found_inf": flag} if as_keyword else {}))
    precision = MixedPrecision(precision="16-mixed", device="cpu", scaler=scaler)
    precision._scaler_step(scaler, optimizer)
    assert precision.optimizer_step_was_skipped


def test_clip_gradients():
    """Test that `.clip_gradients()` is a no-op when clipping is disabled."""
    optimizer = Mock(spec=Optimizer)
    precision = MixedPrecision(precision="16-mixed", device="cuda:0", scaler=Mock())
    precision.clip_grad_by_value = Mock()
    precision.clip_grad_by_norm = Mock()
    precision.clip_gradients(optimizer)
    precision.clip_grad_by_value.assert_not_called()
    precision.clip_grad_by_norm.assert_not_called()

    precision.clip_gradients(optimizer, clip_val=1.0, gradient_clip_algorithm=GradClipAlgorithmType.VALUE)
    precision.clip_grad_by_value.assert_called_once()
    precision.clip_grad_by_norm.assert_not_called()

    precision.clip_grad_by_value.reset_mock()
    precision.clip_grad_by_norm.reset_mock()

    precision.clip_gradients(optimizer, clip_val=1.0, gradient_clip_algorithm=GradClipAlgorithmType.NORM)
    precision.clip_grad_by_value.assert_not_called()
    precision.clip_grad_by_norm.assert_called_once()


def test_clip_gradients_in_manual_optimization(tmp_path):
    """Test that ``LightningModule.clip_gradients`` clips at the requested value in manual optimization, where the
    gradients are still scaled, also when several optimizers are clipped before they are stepped."""

    class Model(BoringModel):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.layers = nn.ModuleList([self.layer, nn.Linear(32, 2)])
            self.grad_norms = []

        def training_step(self, batch, batch_idx):
            optimizers = self.optimizers()
            self.manual_backward(sum(layer(batch).sum() for layer in self.layers))
            for optimizer in optimizers:
                self.clip_gradients(optimizer, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
            for optimizer in optimizers:
                optimizer.step()

        def on_before_optimizer_step(self, optimizer):
            grads = [p.grad.flatten() for group in optimizer.param_groups for p in group["params"]]
            self.grad_norms.append(torch.cat(grads).norm())

        def configure_optimizers(self):
            return [torch.optim.SGD(layer.parameters(), lr=0.1) for layer in self.layers]

    model = Model()
    precision = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=16.0))
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        plugins=[precision],
        limit_train_batches=1,
        limit_val_batches=0,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    assert torch.allclose(torch.stack(model.grad_norms), torch.tensor(0.5))


@pytest.mark.parametrize(
    ("precision", "scaler", "should_error"),
    [
        ("16-mixed", Mock(), True),  # fp16 with scaler: fused optimizer + clip = error
        ("bf16-mixed", None, False),  # bf16 no scaler: fused optimizer + clip = ok
    ],
)
def test_optimizer_amp_scaling_support_in_step_method(precision, scaler, should_error):
    """Test that gradient clipping with fused optimizers is only blocked when a scaler is present.

    The `_step_supports_amp_scaling` flag indicates the optimizer handles unscaling internally (e.g., fused Adam).
    This is incompatible with gradient clipping only when using a GradScaler (16-mixed), since we can't unscale
    before clipping. With bf16-mixed there's no scaler, so gradient clipping works normally.

    """
    optimizer = Mock(_step_supports_amp_scaling=True)
    plugin = MixedPrecision(precision=precision, device="cuda:0", scaler=scaler)
    plugin.clip_grad_by_norm = Mock()

    if should_error:
        with pytest.raises(RuntimeError, match="The current optimizer.*does not allow for gradient clipping"):
            plugin.clip_gradients(optimizer, clip_val=1.0)
    else:
        plugin.clip_gradients(optimizer, clip_val=1.0, gradient_clip_algorithm=GradClipAlgorithmType.NORM)
        plugin.clip_grad_by_norm.assert_called_once()


def test_amp_with_no_grad():
    """Test that asserts using `no_grad` context wrapper with a persistent AMP context wrapper does not break gradient
    tracking."""
    layer = nn.Linear(2, 1)
    x = torch.randn(1, 2)
    amp = MixedPrecision(precision="bf16-mixed", device="cpu")

    with amp.forward_context():
        with torch.no_grad():
            _ = layer(x)

        loss = layer(x).mean()
        loss.backward()
        assert loss.grad_fn is not None


def test_amp_with_inference_mode():
    """Test that nested `inference_mode` also clears the autocast cache on exit."""
    layer = nn.Linear(2, 1)
    x = torch.randn(1, 2)
    amp = MixedPrecision(precision="bf16-mixed", device="cpu")

    with amp.forward_context():
        with torch.inference_mode():
            _ = layer(x)

        loss = layer(x).mean()
        loss.backward()
        assert loss.grad_fn is not None


def test_amp_forward_context_restores_grad_mode_context_managers():
    amp = MixedPrecision(precision="bf16-mixed", device="cpu")
    original_no_grad = torch.no_grad
    original_inference_mode = torch.inference_mode

    with amp.forward_context():
        assert torch.no_grad is not original_no_grad
        assert torch.inference_mode is not original_inference_mode

    assert torch.no_grad is original_no_grad
    assert torch.inference_mode is original_inference_mode


@pytest.mark.parametrize(("cache_enabled", "expect_grad"), [(True, False), (False, True)])
def test_torch_autocast_cache_behavior_with_no_grad(cache_enabled, expect_grad):
    """Document the underlying PyTorch autocast behavior that this plugin needs to handle."""
    # PyTorch 2.11 fixed the bug where the autocast cache retained the `no_grad` state correctly.
    # See: https://github.com/pytorch/pytorch/pull/165068
    if cache_enabled and _TORCH_GREATER_EQUAL_2_11:
        expect_grad = True
    layer = nn.Linear(2, 1)
    x = torch.randn(1, 2)

    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache_enabled):
        with torch.no_grad():
            _ = layer(x)

        loss = layer(x).mean()
        if expect_grad:
            loss.backward()
            assert loss.grad_fn is not None
        else:
            assert loss.grad_fn is None
            with pytest.raises(RuntimeError, match="does not require grad"):
                loss.backward()


@RunIf(min_cuda_gpus=1)
@pytest.mark.parametrize(("cache_enabled", "expect_grad"), [(True, False), (False, True)])
def test_torch_autocast_cache_behavior_with_no_grad_cuda(cache_enabled, expect_grad):
    """Document the same autocast cache behavior on CUDA, where the reported regression happens."""
    # PyTorch 2.11 fixed the bug where the autocast cache retained the `no_grad` state correctly.
    # See: https://github.com/pytorch/pytorch/pull/165068
    if cache_enabled and _TORCH_GREATER_EQUAL_2_11:
        expect_grad = True
    layer = nn.Linear(2, 1, device="cuda")
    x = torch.randn(1, 2, device="cuda")

    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=cache_enabled):
        with torch.no_grad():
            _ = layer(x)

        loss = layer(x).mean()
        if expect_grad:
            loss.backward()
            assert loss.grad_fn is not None
        else:
            assert loss.grad_fn is None
            with pytest.raises(RuntimeError, match="does not require grad"):
                loss.backward()


@RunIf(min_cuda_gpus=1)
def test_amp_with_no_grad_cuda():
    """Test the Lightning workaround on the CUDA path used by the reported regression."""
    layer = nn.Linear(2, 1, device="cuda")
    x = torch.randn(1, 2, device="cuda")
    amp = MixedPrecision(precision="16-mixed", device="cuda")

    with amp.forward_context():
        with torch.no_grad():
            _ = layer(x)

        loss = layer(x).mean()
        loss.backward()
        assert loss.grad_fn is not None


def test_amp_autocast_context_manager_disables_cache():
    """Test that the public autocast context manager preserves the existing no-cache workaround."""
    amp = MixedPrecision(precision="bf16-mixed", device="cpu")

    with amp.autocast_context_manager():
        assert not torch.is_autocast_cache_enabled()


def test_amp_forward_context_keeps_cache_enabled():
    """Test that Lightning's internal step context keeps the cached autocast path enabled."""
    amp = MixedPrecision(precision="bf16-mixed", device="cpu")

    with amp.forward_context():
        assert torch.is_autocast_cache_enabled()


def test_clip_gradients_in_manual_optimization_leaves_the_scaler_state(tmp_path):
    """Test that clipping in manual optimization does not unscale the gradients itself: a clip that is not followed by
    a step does not affect the next step, and an overflow in one of several optimizers reduces the scale once."""

    class Model(BoringModel):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.weights = nn.ParameterList([nn.Parameter(torch.tensor(1.0)) for _ in range(2)])
            self.scales = []

        def training_step(self, batch, batch_idx):
            optimizers = self.optimizers()
            for optimizer in optimizers:
                optimizer.zero_grad()
            # the first weight has a gradient of 0.2, the second one overflows in the last batch
            second = float("inf") if batch_idx == 2 else 0.2
            self.manual_backward(0.2 * self.weights[0] + second * self.weights[1])
            for optimizer in optimizers:
                self.clip_gradients(optimizer, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
            if batch_idx == 0:
                return
            for optimizer in optimizers:
                optimizer.step()
            self.scales.append(self.trainer.precision_plugin.scaler.get_scale())

        def configure_optimizers(self):
            return [torch.optim.SGD([weight], lr=0.1) for weight in self.weights]

    model = Model()
    precision = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=16.0))
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        plugins=[precision],
        limit_train_batches=3,
        limit_val_batches=0,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    # two steps with the gradient of 0.2 for the first weight, one for the second
    assert torch.allclose(torch.stack(list(model.weights)), torch.tensor([0.96, 0.98]))
    assert model.scales == [16.0, 8.0]


@pytest.mark.parametrize("where", ["before_step", "closure", "hook"])
def test_clip_gradients_in_manual_optimization_call_sites(tmp_path, where):
    """Test that ``LightningModule.clip_gradients`` clips at the requested value in manual optimization wherever it is
    called: before ``optimizer.step()`` and inside its closure the gradients are still scaled, inside
    ``on_before_optimizer_step`` they are already unscaled."""

    class Model(BoringModel):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.weight = nn.Parameter(torch.tensor(1.0))

        def training_step(self, batch, batch_idx):
            optimizer = self.optimizers()

            def closure():
                optimizer.zero_grad()
                self.manual_backward(10 * self.weight)
                if where == "closure":
                    self.clip_gradients(optimizer, gradient_clip_val=0.5, gradient_clip_algorithm="norm")

            if where == "closure":
                optimizer.step(closure=closure)
                return
            closure()
            if where == "before_step":
                self.clip_gradients(optimizer, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
            optimizer.step()

        def on_before_optimizer_step(self, optimizer):
            if where == "hook":
                self.clip_gradients(optimizer, gradient_clip_val=0.5, gradient_clip_algorithm="norm")

        def configure_optimizers(self):
            return torch.optim.SGD([self.weight], lr=0.1)

    model = Model()
    precision = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=16.0))
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        plugins=[precision],
        limit_train_batches=2,
        limit_val_batches=0,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    # two steps with the gradient of 10 clipped to 0.5
    assert torch.allclose(model.weight, torch.tensor(0.9))
