:orphan:

.. _tpu_faq:

TPU training (FAQ)
==================

**********************************************************
How to clear up the programs using TPUs in the background?
**********************************************************

.. code-block:: bash

    pgrep python |  awk '{print $2}' | xargs -r kill -9

Sometimes, there can still be old programs running on the TPUs, which would make the TPUs unavailable to use. You could use the above command in the terminal to kill the running processes.

----

***********************************************************
Should I manually move models or tensors to the TPU device?
***********************************************************

Avoid hardcoding ``.to("tpu")`` or manually initializing distributed process groups inside your
``LightningModule``. Lightning's :class:`~lightning.pytorch.accelerators.TorchTPUAccelerator` and strategy
(:class:`~lightning.pytorch.strategies.SingleDeviceStrategy` or :class:`~lightning.pytorch.strategies.DDPStrategy`)
handle TPU device placement and distributed setup automatically. When creating new tensors inside your module
methods, pass ``device=self.device`` so your code stays device-agnostic.

----

**************************************
How to profile and debug TPU training?
**************************************

.. code-block:: python

    import lightning as L

    my_model = MyLightningModule()
    trainer = L.Trainer(accelerator="tpu", devices=8, profiler="pytorch")
    trainer.fit(my_model)

Use :class:`~lightning.pytorch.profilers.pytorch.PyTorchProfiler` (see :ref:`profiler_advanced`) to inspect
operator execution times, host-device transfers, and compilation/runtime bottlenecks on TPU.
