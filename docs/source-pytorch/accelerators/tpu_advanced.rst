:orphan:

TPU training (Advanced)
=======================
**Audience:** Users looking to apply advanced performance techniques to TPU training.

.. warning::  This is an :ref:`experimental <versioning:Experimental API>` feature.

----

Weight Sharing/Tying
--------------------
Weight Tying/Sharing is a technique where module weights are shared among two or more layers.
This is a common method to reduce memory consumption and is utilized in many state-of-the-art
architectures today.

With TorchTPU (``torch_tpu``), TPUs use PyTorch's native ``PrivateUse1`` ``"tpu"`` device backend, so tied
weights remain shared cleanly when the model is moved to the TPU device.

Example:

.. code-block:: python

    from lightning.pytorch.core.module import LightningModule
    from torch import nn
    from lightning.pytorch.trainer.trainer import Trainer


    class WeightSharingModule(LightningModule):
        def __init__(self):
            super().__init__()
            self.layer_1 = nn.Linear(32, 10, bias=False)
            self.layer_2 = nn.Linear(10, 32, bias=False)
            self.layer_3 = nn.Linear(32, 10, bias=False)
            self.layer_3.weight = self.layer_1.weight

        def forward(self, x):
            x = self.layer_1(x)
            x = self.layer_2(x)
            x = self.layer_3(x)
            return x


    model = WeightSharingModule()
    trainer = Trainer(max_epochs=1, accelerator="tpu")

----

TorchTPU
--------
Lightning integrates with TPUs via TorchTPU (``torch_tpu``), which registers the ``"tpu"`` device through
PyTorch's native ``PrivateUse1`` backend.

- :class:`~lightning.pytorch.accelerators.TorchTPUAccelerator` handles TPU device discovery, selection, and stats monitoring when ``accelerator="tpu"`` is configured.
- Standard Lightning strategies work directly on TPUs: :class:`~lightning.pytorch.strategies.SingleDeviceStrategy` for single-core execution and :class:`~lightning.pytorch.strategies.DDPStrategy` (``strategy="ddp"`` or ``strategy="ddp_spawn"``) for multi-core distributed training.
- Use ``torch.compile`` on your model or module components alongside static input shapes to minimize compilation overhead and maximize throughput on TPUs (see :doc:`../advanced/compile`).
