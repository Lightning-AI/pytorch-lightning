import gc
import inspect
import weakref
from unittest import mock

import torch

from lightning.pytorch.utilities.signature_utils import is_param_in_hook_signature


def test_param_in_hook_signature():
    class LightningModule:
        def validation_step(self, dataloader_iter): ...

    model = LightningModule()
    assert is_param_in_hook_signature(model.validation_step, "dataloader_iter", explicit=True)

    class LightningModule:
        @torch.no_grad()
        def validation_step(self, dataloader_iter): ...

    model = LightningModule()
    assert is_param_in_hook_signature(model.validation_step, "dataloader_iter", explicit=True)

    class LightningModule:
        def validation_step(self, *args): ...

    model = LightningModule()
    assert not is_param_in_hook_signature(model.validation_step, "dataloader_iter", explicit=True)
    assert is_param_in_hook_signature(model.validation_step, "dataloader_iter", explicit=False)

    class LightningModule:
        def validation_step(self, a, b): ...

    model = LightningModule()
    assert not is_param_in_hook_signature(model.validation_step, "dataloader_iter", min_args=3)
    assert is_param_in_hook_signature(model.validation_step, "dataloader_iter", min_args=2)


def test_param_in_hook_signature_inspects_each_function_once():
    class LightningModule:
        def training_step(self, batch, batch_idx): ...

    with mock.patch("inspect.getfullargspec", wraps=inspect.getfullargspec) as getfullargspec:
        for model in (LightningModule(), LightningModule()):
            assert is_param_in_hook_signature(model.training_step, "batch_idx", explicit=True)
            assert not is_param_in_hook_signature(model.training_step, "dataloader_iter", explicit=True)
        getfullargspec.assert_called_once()

        # a hook that gets replaced is inspected again
        def training_step(self, dataloader_iter): ...

        LightningModule.training_step = training_step
        assert is_param_in_hook_signature(model.training_step, "dataloader_iter", explicit=True)

    # the hook can be garbage collected
    reference = weakref.ref(training_step)
    del LightningModule.training_step, training_step, getfullargspec
    gc.collect()
    assert reference() is None
