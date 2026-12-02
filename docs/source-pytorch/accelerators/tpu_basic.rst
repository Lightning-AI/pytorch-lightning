:orphan:

TPU training (Basic)
====================
**Audience:** Users looking to train on single or multiple TPU cores.

.. warning::  This is an :ref:`experimental <versioning:Experimental API>` feature.

----

.. video:: https://pl-bolts-doc-images.s3.us-east-2.amazonaws.com/pl_docs/trainer_flags/tpu_cores.mp4
    :poster: https://pl-bolts-doc-images.s3.us-east-2.amazonaws.com/pl_docs/trainer_flags/yt_thumbs/thumb_tpus.png
    :width: 400
    :muted:

Lightning supports running on TPUs via TorchTPU (``torch_tpu``), which integrates PyTorch's native
``PrivateUse1`` ``"tpu"`` device backend through :class:`~lightning.pytorch.accelerators.TorchTPUAccelerator`.
At this moment, TPUs are available on Google Cloud (GCP), Google Colab and Kaggle Environments.
For more information on TPUs `watch this video <https://www.youtube.com/watch?v=kPMpmcl_Pyw>`_.

----------------

What is a TPU?
--------------
Tensor Processing Unit (TPU) is an AI accelerator application-specific integrated circuit (ASIC) developed by Google specifically for neural networks, with systolic matrix-multiply units and high-bandwidth memory.

A Cloud TPU VM slice exposes one or more TPU chips per host (commonly 1, 4, or 8 devices per VM, or multi-host pods for large-scale distributed training). You can provision single-host VMs or multi-host TPU slices on Google Cloud.

----

Run on TPU cores
----------------

To control how many TPU devices are used, pass the ``devices`` count (or ``"auto"``):

.. code-block:: python

    # run on as many TPUs as available by default
    trainer = Trainer(accelerator="auto", devices="auto", strategy="auto")
    # equivalent to
    trainer = Trainer()

    # run on one TPU device
    trainer = Trainer(accelerator="tpu", devices=1)
    # run on 8 TPU devices
    trainer = Trainer(accelerator="tpu", devices=8)
    # choose the number of devices automatically
    trainer = Trainer(accelerator="tpu", devices="auto")

To target a specific physical TPU device in TorchTPU, set ``TPU_VISIBLE_DEVICES`` before starting Python
(for example, ``TPU_VISIBLE_DEVICES=1 python train.py`` with ``devices=1``), because each TorchTPU process binds
logical device ``"tpu:0"``.

----

How to access TPUs
------------------
To access TPUs, there are two main ways.

Google Colab
^^^^^^^^^^^^
Colab offers notebooks with cloud accelerators hosted on GCP.

To use a TPU on Colab, follow these steps:

1. Go to `Google Colab <https://colab.research.google.com/>`_.

2. Click "new notebook" (bottom right of pop-up).

3. Click Runtime > Change runtime type, and select Python 3 with a TPU runtime.

4. Install ``torch_tpu`` (TorchTPU) in your environment so PyTorch can interface with the TPU via its native ``PrivateUse1`` ``"tpu"`` device backend.

5. Once the above is done, install PyTorch Lightning.

   .. code-block::

        !pip install lightning

6. Then set up your LightningModule as normal.

Google Cloud (GCP)
^^^^^^^^^^^^^^^^^^
Refer to the `Google Cloud TPU documentation <https://cloud.google.com/tpu/docs/intro-to-tpu>`_ for provisioning supported Cloud TPU VMs (such as v5e, v5p, v6e, and newer generations).

----

Optimize Performance
--------------------

TPUs are specialized for large-volume matrix multiplications, convolutions, and compiled tensor graphs. Common reasons TPU training can underperform include:

- Too small batch size.
- Explicit evaluation or host synchronization of tensors during training, e.g. ``tensor.item()``.
- Dynamic or frequently changing tensor shapes when using ``torch.compile``.
- Graph compilation overhead during initial steps when using ``torch.compile``.
- Frequent host-device data transfers or unlowered operations interrupting compiled regions.

To diagnose bottlenecks, inspect device execution, and identify host-device transfers, profile your model with
:class:`~lightning.pytorch.profilers.pytorch.PyTorchProfiler` (see :ref:`profiler_advanced`).
