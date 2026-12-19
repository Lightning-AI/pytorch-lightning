:orphan:

TPU training (Intermediate)
===========================
**Audience:** Users looking to use cloud TPUs.

.. warning::  This is an :ref:`experimental <versioning:Experimental API>` feature.

----

DistributedSamplers
-------------------
Lightning automatically inserts the correct samplers - no need to do this yourself!

Usually, with TPUs (and DDP), you would need to define a DistributedSampler to move the right
chunk of data to the appropriate TPU. As mentioned, this is not needed in Lightning

.. note:: Don't add distributedSamplers. Lightning does this automatically

If for some reason you still need to, this is how to construct the sampler
for TPU use:

.. code-block:: python

    import torch.distributed as dist


    def train_dataloader(self):
        dataset = MNIST(os.getcwd(), train=True, download=True, transform=transforms.ToTensor())

        # required for distributed TPU support if not using Lightning's automatic sampler
        sampler = None
        if use_tpu and dist.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True
            )

        loader = DataLoader(dataset, sampler=sampler, batch_size=32)

        return loader

Configure the number of TPU cores in the trainer. With TorchTPU, Lightning uses
:class:`~lightning.pytorch.strategies.SingleDeviceStrategy` for a single core or
:class:`~lightning.pytorch.strategies.DDPStrategy` for multi-core distributed training.

.. code-block:: python

    import lightning as L

    my_model = MyLightningModule()
    trainer = L.Trainer(accelerator="tpu", devices=8)
    trainer.fit(my_model)

That's it! Your model will train on all 8 TPU cores.

----------------

16-bit precision
----------------
Lightning also supports training in `bfloat16 <https://en.wikipedia.org/wiki/Bfloat16_floating-point_format>`_ precision with TPUs.
By default, TPU training uses 32-bit precision. To enable bfloat16 mixed precision (or ``"bf16-true"``), do:

.. code-block:: python

    import lightning as L

    my_model = MyLightningModule()
    trainer = L.Trainer(accelerator="tpu", precision="bf16-mixed")
    trainer.fit(my_model)
