Strategy Registry
=================

Lightning includes a registry that holds information about Training strategies and allows for the registration of new custom strategies.

The Strategies are assigned strings that identify them, such as "ddp", "deepspeed_stage_2_offload", and so on.
It also returns the optional description and parameters for initialising the Strategy that were defined during registration.


.. code-block:: python

    # Training with the DDP Strategy
    trainer = Trainer(strategy="ddp", accelerator="gpu", devices=4)

    # Training with DeepSpeed ZeRO Stage 3 and CPU Offload
    trainer = Trainer(strategy="deepspeed_stage_3_offload", accelerator="gpu", devices=3)

    # Training with the TPU Spawn Strategy with `debug` as True
    trainer = Trainer(strategy="xla_debug", accelerator="tpu", devices=8)


Additionally, you can pass your custom registered training strategies to the ``strategy`` argument.

.. code-block:: python

    from pathlib import Path
    from typing import Any

    from lightning.pytorch import Trainer
    from lightning.pytorch.plugins.io import CheckpointIO
    from lightning.pytorch.strategies import DDPStrategy, StrategyRegistry


    class CustomCheckpointIO(CheckpointIO):
        def save_checkpoint(self, checkpoint: dict[str, Any], path: str | Path, storage_options: Any = None) -> None:
            ...

        def load_checkpoint(
            self, path: str | Path, map_location: Any = None, weights_only: bool | None = None
        ) -> dict[str, Any]:
            ...

        def remove_checkpoint(self, path: str | Path) -> None:
            ...


    custom_checkpoint_io = CustomCheckpointIO()

    # Register the DDP Strategy with your custom CheckpointIO plugin
    StrategyRegistry.register(
        "ddp_custom_checkpoint_io",
        DDPStrategy,
        description="DDP Strategy with custom checkpoint io plugin",
        checkpoint_io=custom_checkpoint_io,
    )

    trainer = Trainer(strategy="ddp_custom_checkpoint_io", accelerator="gpu", devices=2)
