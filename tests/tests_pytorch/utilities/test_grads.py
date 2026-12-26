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
import torch.nn as nn

from lightning.pytorch.utilities import grad_norm


@pytest.mark.parametrize(
    ("norm_type", "expected"),
    [
        (
            1,
            {"grad_1.0_norm/param0": 1 + 2 + 3, "grad_1.0_norm/param1": 4 + 5, "grad_1.0_norm_total": 15.0},
        ),
        (
            2,
            {
                "grad_2.0_norm/param0": pow(1 + 4 + 9, 0.5),
                "grad_2.0_norm/param1": pow(16 + 25, 0.5),
                "grad_2.0_norm_total": pow(1 + 4 + 9 + 16 + 25, 0.5),
            },
        ),
        (
            3.14,
            {
                "grad_3.14_norm/param0": pow(1 + 2**3.14 + 3**3.14, 1 / 3.14),
                "grad_3.14_norm/param1": pow(4**3.14 + 5**3.14, 1 / 3.14),
                "grad_3.14_norm_total": pow(1 + 2**3.14 + 3**3.14 + 4**3.14 + 5**3.14, 1 / 3.14),
            },
        ),
        (
            "inf",
            {
                "grad_inf_norm/param0": max(1, 2, 3),
                "grad_inf_norm/param1": max(4, 5),
                "grad_inf_norm_total": max(1, 2, 3, 4, 5),
            },
        ),
    ],
)
def test_grad_norm(norm_type, expected):
    """Test utility function for computing the p-norm of individual parameter groups and norm in total."""

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.param0 = nn.Parameter(torch.rand(3))
            self.param1 = nn.Parameter(torch.rand(2, 1))
            self.param0.grad = torch.tensor([-1.0, 2.0, -3.0])
            self.param1.grad = torch.tensor([[-4.0], [5.0]])
            # param without grad should not contribute to norm
            self.param2 = nn.Parameter(torch.rand(1))

    model = Model()
    norms = grad_norm(model, norm_type)

    assert norms.keys() == expected.keys()
    for k in norms:
        assert norms[k] == pytest.approx(expected[k])


@pytest.mark.parametrize("norm_type", [-1, 0])
def test_grad_norm_invalid_norm_type(norm_type):
    with pytest.raises(ValueError, match="`norm_type` must be a positive number or 'inf'"):
        grad_norm(Mock(), norm_type)


def test_grad_norm_with_double_dtype():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            dtype = torch.double
            self.param = nn.Parameter(torch.tensor(1.0, dtype=dtype))
            # grad norm of this would become infinite
            self.param.grad = torch.tensor(1e23, dtype=dtype)

    model = Model()
    norms = grad_norm(model, 2)
    assert all(torch.isfinite(torch.tensor(v)) for v in norms.values()), norms


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("norm_type", [1, 2, 3.14, "inf"])
def test_grad_norm_low_precision_accumulation(dtype, norm_type):
    module = nn.Linear(3, 2, dtype=dtype)
    module.weight.grad = torch.full_like(module.weight, 40000.0)
    module.bias.grad = torch.full_like(module.bias, -30000.0)
    gradients = {name: p.grad.clone() for name, p in module.named_parameters()}

    norms = grad_norm(module, norm_type)

    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    for name, p in module.named_parameters():
        norm = norms[f"grad_{float(norm_type)}_norm/{name}"]
        torch.testing.assert_close(norm.double(), p.grad.double().norm(float(norm_type)), rtol=1e-5, atol=0)
        assert norm.dtype == expected_dtype
        torch.testing.assert_close(p.grad, gradients[name])
    expected = torch.cat([grad.flatten().double() for grad in gradients.values()]).norm(float(norm_type))
    torch.testing.assert_close(norms[f"grad_{float(norm_type)}_norm_total"].double(), expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("precision", ["16-true", "bf16-true"])
def test_grad_norm_in_true_precision_training(tmp_path, precision):
    from torch.utils.data import DataLoader

    from lightning.pytorch import LightningModule, Trainer

    class Model(LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(8))
            self.observed_norms = None
            self.reference_norm = None

        def training_step(self, batch, batch_idx):
            return ((self.weight - 1) * 40000).sum()

        def on_before_optimizer_step(self, optimizer):
            self.observed_norms = grad_norm(self, 2)
            self.reference_norm = self.weight.grad.double().norm()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=1e-6)

    model = Model()
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        precision=precision,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, DataLoader(torch.ones(1)))

    assert model.observed_norms is not None
    for norm in model.observed_norms.values():
        torch.testing.assert_close(norm.double(), model.reference_norm, rtol=1e-5, atol=0)
        assert norm.dtype == torch.float32
    assert torch.all(model.weight < 1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_grad_norm_preserves_sparse_gradient(dtype):
    module = nn.Embedding(3, 2, sparse=True, dtype=dtype)
    module(torch.tensor([0, 0, 1])).sum().backward()
    gradient = module.weight.grad
    indices = gradient._indices().clone()
    values = gradient._values().clone()

    norms = grad_norm(module, 2)

    reference = gradient.to_dense().double().norm()
    for norm in norms.values():
        torch.testing.assert_close(norm.double(), reference, rtol=1e-6, atol=0)
    assert module.weight.grad is gradient
    assert not gradient.is_coalesced()
    torch.testing.assert_close(gradient._indices(), indices)
    torch.testing.assert_close(gradient._values(), values)
