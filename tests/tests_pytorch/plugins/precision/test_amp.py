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


def test_builtin_fused_adamw_clips_like_the_nonfused_optimizer():
    from lightning.pytorch.core.optimizer import LightningOptimizer

    torch.manual_seed(0)
    layer = nn.Linear(4, 1)
    fused_layer = nn.Linear(4, 1)
    fused_layer.load_state_dict(layer.state_dict())
    x = torch.randn(8, 4)
    y = torch.randn(8, 1)

    class ClippingPrecision(MixedPrecision):
        def _after_closure(self, model, optimizer):
            self.clip_gradients(optimizer, clip_val=0.1, gradient_clip_algorithm=GradClipAlgorithmType.NORM)

    def run(model, optimizer):
        plugin = ClippingPrecision(
            precision="16-mixed",
            device="cpu",
            scaler=torch.amp.GradScaler(device="cpu", init_scale=16.0),
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = plugin.scaler.scale(nn.functional.mse_loss(model(x), y))
            loss.backward()
            return loss

        plugin.optimizer_step(optimizer, model=Mock(automatic_optimization=True), closure=closure)

    run(layer, torch.optim.AdamW(layer.parameters(), lr=0.1))
    fused = torch.optim.AdamW(fused_layer.parameters(), lr=0.1, fused=True)
    run(fused_layer, fused)
    torch.testing.assert_close(fused_layer.weight, layer.weight)
    torch.testing.assert_close(fused_layer.bias, layer.bias)

    # The same fused optimizer, seen through the manual-optimization wrapper, can be clipped.
    wrapped = LightningOptimizer(torch.optim.AdamW(fused_layer.parameters(), lr=0.1, fused=True))
    plugin = ClippingPrecision(precision="16-mixed", device="cpu", scaler=torch.amp.GradScaler(device="cpu"))
    plugin.clip_gradients(wrapped, clip_val=0.1, gradient_clip_algorithm=GradClipAlgorithmType.NORM)


def test_manual_fused_sgd_clips_after_unscale():
    """Manual optimization clips before ``opt.step``.

    The clip has to see the unscaled gradient. Clipping the scaled one and then
    unscaling turns a 0.5 clip into 0.03125 and moves a weight of 1 to 0.996875
    instead of 0.95.
    """
    from lightning.pytorch.core.optimizer import LightningOptimizer

    class QuietPrecision(MixedPrecision):
        def _after_closure(self, model, optimizer):
            return

    weight = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.1, fused=True)
    wrapped = LightningOptimizer(optimizer)
    plugin = QuietPrecision(
        precision="16-mixed",
        device="cpu",
        scaler=torch.amp.GradScaler(device="cpu", init_scale=16.0),
    )
    loss = plugin.scaler.scale(weight * 10)
    loss.backward()
    plugin.clip_gradients(wrapped, clip_val=0.5, gradient_clip_algorithm=GradClipAlgorithmType.NORM)
    plugin.optimizer_step(optimizer, model=Mock(automatic_optimization=False), closure=lambda: None)
    torch.testing.assert_close(weight.detach(), torch.tensor(0.95))
    torch.testing.assert_close(weight.grad, torch.tensor(0.5))


def test_skipped_step_does_not_break_the_next_scaler_step():
    """``training_step`` returning ``None`` must not unscale.

    Otherwise the next ``GradScaler.step`` fails, including for a non-fused optimizer.
    """

    class ClipOnStep(MixedPrecision):
        def _after_closure(self, model, optimizer):
            self.clip_gradients(optimizer, clip_val=0.5, gradient_clip_algorithm=GradClipAlgorithmType.NORM)

    weight = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    plugin = ClipOnStep(
        precision="16-mixed",
        device="cpu",
        scaler=torch.amp.GradScaler(device="cpu", init_scale=16.0),
    )

    def backward():
        optimizer.zero_grad(set_to_none=True)
        loss = plugin.scaler.scale(weight * 10)
        loss.backward()
        return loss

    plugin.optimizer_step(optimizer, model=Mock(automatic_optimization=True), closure=backward)
    plugin.optimizer_step(optimizer, model=Mock(automatic_optimization=True), closure=lambda: None)
    plugin.optimizer_step(optimizer, model=Mock(automatic_optimization=True), closure=backward)
    assert torch.isfinite(weight.detach())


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
