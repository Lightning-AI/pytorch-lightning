:orphan:

.. _profiler_basic:

#####################################
Find bottlenecks in your code (basic)
#####################################
**Audience**: Users who want to learn the basics of removing bottlenecks from their code

----

************************
Why do I need profiling?
************************
Profiling helps you find bottlenecks in your code by capturing analytics such as how long a function takes or how much memory is used.

------------

******************************
Find training loop bottlenecks
******************************
The most basic profile measures all the key methods across **Callbacks**, **DataModules** and the **LightningModule** in the training loop.

.. code-block:: python

    trainer = Trainer(profiler="simple")

Once the **.fit()** function has completed, you'll see an output like this:

.. code-block::

    FIT Profiler Report

    -------------------------------------------------------------------------------------------
    |  Action                                          |  Mean duration (s) |  Total time (s) |
    -------------------------------------------------------------------------------------------
    |  [LightningModule]BoringModel.prepare_data       |  10.0001           |  20.00          |
    |  setup_train_dataloader                          |  2.893             |  2.893          |
    |  run_training_epoch                              |  6.1558            |  6.1558         |
    |  run_training_batch                              |  0.0022506         |  0.015754       |
    |  [LightningModule]BoringModel.optimizer_step     |  0.0017477         |  0.012234       |
    |  [LightningModule]BoringModel.val_dataloader     |  0.00024388        |  0.00024388     |
    |  on_train_batch_start                            |  0.00014637        |  0.0010246      |
    |  [LightningModule]BoringModel.teardown           |  2.15e-06          |  2.15e-06       |
    |  [LightningModule]BoringModel.on_train_start     |  1.644e-06         |  1.644e-06      |
    |  [LightningModule]BoringModel.on_train_end       |  1.516e-06         |  1.516e-06      |
    |  [LightningModule]BoringModel.on_fit_end         |  1.426e-06         |  1.426e-06      |
    |  [LightningModule]BoringModel.setup              |  1.403e-06         |  1.403e-06      |
    |  [LightningModule]BoringModel.on_fit_start       |  1.226e-06         |  1.226e-06      |
    -------------------------------------------------------------------------------------------

In this report we can see that the slowest function is **prepare_data**. Now you can figure out why data preparation is slowing down your training.

To see how much time goes into data loading, look for two actions:

- ``setup_train_dataloader`` measures creating the dataloader iterator, which includes launching worker processes.
  It is recorded when the dataloader is set up (once per ``fit``, or once per reload), not once per epoch.
- ``[_TrainingEpochLoop].train_dataloader_next`` measures how long the training loop waits for the next batch.
  Workers can prefetch batches while the model runs, so this time can be short even when preprocessing is expensive.
  The first wait of an epoch also includes the time the workers need to start.

With automatic optimization, compare the **Mean duration** of the following actions to see where the training time goes:

- ``[Strategy]SingleDeviceStrategy.batch_to_device`` measures transferring the batch to the device, including the
  ``transfer_batch_to_device`` and ``on_after_batch_transfer`` hooks. It is also recorded for validation batches.
- ``[Strategy]SingleDeviceStrategy.training_step`` includes the forward pass, loss calculation, and any other work in ``training_step``.
- ``[Strategy]SingleDeviceStrategy.backward`` measures the backward pass, including the ``on_before_backward`` and
  ``on_after_backward`` hooks.

The strategy name in the report depends on your Trainer configuration.
To time just the forward pass, add a named action inside your ``LightningModule``:

.. code-block:: python

    import torch


    def training_step(self, batch, batch_idx):
        x, y = batch
        with self.trainer.profiler.profile("model_forward"):
            prediction = self(x)
        return torch.nn.functional.mse_loss(prediction, y)

The ``model_forward`` time is already included in ``training_step``, so don't add them together.
The simple profiler measures elapsed time on the host. For asynchronous GPU operations, use
``Trainer(profiler="pytorch")`` to inspect device activity.

----

**************************************
Profile the time within every function
**************************************
To profile the time within every function, use the :class:`~lightning.pytorch.profilers.advanced.AdvancedProfiler` built on top of Python's `cProfiler <https://docs.python.org/3/library/profile.html#module-cProfile>`_.


.. code-block:: python

    trainer = Trainer(profiler="advanced")

Once the **.fit()** function has completed, you'll see an output like this:

.. code-block::

    Profiler Report

    Profile stats for: run_training_batch
            9400 function calls (9200 primitive calls) in 0.019 seconds
    Ordered by: cumulative time
    List reduced from 76 to 10 due to restriction <10>
    ncalls  tottime  percall  cumtime  percall filename:lineno(function)
       100    0.001    0.000    0.018    0.000 automatic.py:163(run)
       100    0.001    0.000    0.014    0.000 automatic.py:245(_optimizer_step)
       100    0.002    0.000    0.012    0.000 call.py:155(_call_lightning_module_hook)
       100    0.000    0.000    0.007    0.000 contextlib.py:136(__enter__)
       100    0.000    0.000    0.007    0.000 {built-in method builtins.next}
       100    0.000    0.000    0.007    0.000 profiler.py:57(profile)
       100    0.001    0.000    0.007    0.000 advanced.py:74(start)
      3100    0.006    0.000    0.006    0.000 {method 'disable' of '_lsprof.Profiler' objects}
       100    0.001    0.000    0.003    0.000 automatic.py:199(_make_closure)
       100    0.001    0.000    0.002    0.000 module.py:1971(__setattr__)

If the profiler report becomes too long, you can stream the report to a file:

.. code-block:: python

    from lightning.pytorch.profilers import AdvancedProfiler

    profiler = AdvancedProfiler(dirpath=".", filename="perf_logs")
    trainer = Trainer(profiler=profiler)

----

*************************
Measure accelerator usage
*************************
Another helpful technique to detect bottlenecks is to ensure that you're using the full capacity of your accelerator (GPU/TPU/HPU).
This can be measured with the :class:`~lightning.pytorch.callbacks.device_stats_monitor.DeviceStatsMonitor`:

.. testcode::

    from lightning.pytorch.callbacks import DeviceStatsMonitor

    trainer = Trainer(callbacks=[DeviceStatsMonitor()])

CPU metrics will be tracked by default on the CPU accelerator. To enable it for other accelerators set ``DeviceStatsMonitor(cpu_stats=True)``. To disable logging
CPU metrics, you can specify ``DeviceStatsMonitor(cpu_stats=False)``.

.. warning::

    **Do not wrap** ``Trainer.fit()``, ``Trainer.validate()``, or other Trainer methods inside a manual
    ``torch.profiler.profile`` context manager. This will cause unexpected crashes and cryptic errors due to
    incompatibility between PyTorch Profiler's context management and Lightning's internal training loop.
    Instead, always use the ``profiler`` argument in the ``Trainer`` constructor or the
    :class:`~lightning.pytorch.profilers.pytorch.PyTorchProfiler` profiler class if you want to customize the profiling.

    Example:

    .. code-block:: python

        from lightning.pytorch import Trainer
        from lightning.pytorch.profilers import PyTorchProfiler

        trainer = Trainer(profiler="pytorch")
        # or
        trainer = Trainer(profiler=PyTorchProfiler(dirpath=".", filename="perf_logs"))
