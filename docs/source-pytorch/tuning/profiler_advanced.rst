:orphan:

.. _profiler_advanced:

########################################
Find bottlenecks in your code (advanced)
########################################
**Audience**: Users who want to profile their TPU models to find bottlenecks and improve performance.

----

************************
Profile cloud TPU models
************************
With TorchTPU (``torch_tpu``), PyTorch interfaces with TPUs through the native ``PrivateUse1`` ``"tpu"`` device backend,
so you can profile TPU models using Lightning's :class:`~lightning.pytorch.profilers.pytorch.PyTorchProfiler`
(or ``profiler="pytorch"``):

.. code-block:: python

    from lightning.pytorch import Trainer
    from lightning.pytorch.profilers import PyTorchProfiler

    profiler = PyTorchProfiler(dirpath="./tb_logs", filename="perf_logs")
    trainer = Trainer(accelerator="tpu", profiler=profiler)

----

************************************
View profiling traces in TensorBoard
************************************
You can visualize exported profiler traces in `TensorBoard <https://www.tensorflow.org/tensorboard>`_ or Chrome tracing
(``chrome://tracing``):

1. Start TensorBoard pointing to your trace/log directory:

.. code-block:: bash

    tensorboard --logdir ./tb_logs --port 9001

2. Open ``http://localhost:9001/#profile`` in your browser to inspect operator execution times, device utilization, and host-device transfer bottlenecks.

See :ref:`profiler_intermediate` for additional :class:`~lightning.pytorch.profilers.pytorch.PyTorchProfiler` configuration options.
