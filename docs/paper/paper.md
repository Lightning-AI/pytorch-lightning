---
title: 'PyTorch Lightning: A Path to Organized and Standardized Deep Learning at Scale'
tags:
  - Python
  - PyTorch
  - deep learning
  - machine learning
  - distributed training
  - reproducibility
authors:
  # Ordering follows the TorchMetrics JOSS convention:
  # (1) current maintainers driving the submission,
  # (2) core architects & emeritus maintainers in descending commit-count order,
  # (3) founder as senior/last author.
  # TODO: Confirm explicit co-author consent, final ordering, affiliations, and remaining ORCIDs before submission.

  # --- Current Maintainers ---
  - name: Justus Perillieux
    orcid: 0000-0003-0512-3053
    corresponding: true
    affiliation: 1
    equal-contrib: true
  - name: Ethan Harris
    orcid: 0000-0003-3545-1349
    affiliation: 1
    equal-contrib: true
  - name: Thomas Chaton
    affiliation: 1
    equal-contrib: true

  # --- Core Architects, Emeritus Maintainers & Major Contributors (by commit count) ---
  - name: Jiří Borovec
    orcid: 0000-0001-7437-824X
    affiliation: 1
  - name: Adrian Wälchli
    affiliation: 1
  - name: Carlos Mocholí
    affiliation: 1
  - name: Rohit Gupta
    affiliation: 1
  - name: Kaushik Bokka
    affiliation: 1
  - name: Sean Narenthiran
    orcid: 0009-0009-4015-2168
    affiliation: 1
  - name: Ananth Subramaniam
    affiliation: 3
  - name: Akihiro Nitta
    affiliation: 1
  - name: Nicki Skafte Detlefsen
    orcid: 0000-0002-8133-682X
    affiliation: "1, 2"
  - name: Danielle Pintz
    affiliation: 3
  - name: Eden Afek
    affiliation: 1
  - name: Mauricio Villegas
    orcid: 0000-0001-7450-6707
  - name: Bhimraj Yadav
    orcid: 0000-0003-3617-673X
    affiliation: 1
  - name: Luca Antiga
    orcid: 0000-0002-8367-227X
    affiliation: 1
  - name: Ota Jasek
    affiliation: 1
  - name: Jeff Yang
    affiliation: 3
  - name: Siyu Wang
    affiliation: 3
  - name: Deependu Jha
    affiliation: 1

  # --- Founder / Senior Author ---
  - name: William Falcon
    affiliation: 1

affiliations:
  # TODO: Fill in accurate current affiliations and ROR identifiers for each confirmed co-author.
  - name: Lightning AI, United States
    index: 1
  - name: Technical University of Denmark, Denmark
    index: 2
    ror: 04qtj9h94
  - name: Meta, United States
    index: 3
    ror: 01zbnvs85
date: 14 December 2026
bibliography: paper.bib
---

# Summary

Today, deep learning models process data in varying modalities such as computer vision, natural language processing, structural biology, chemistry and medical imaging across a multitude of scientific and engineering disciplines.
Coming from lower-level numerical libraries such as NumPy [@harris2020array] and GPU-accelerated libraries like PyTorch [@paszke2019pytorch; @ansel2024pytorch2], researchers and practitioners were able to specify their computational architectures using automatic differentiation. Yet they routinely spend significant time writing repetitive code to facilitate a training loop, place tensors on the correct hardware accelerators, coordinate multi-GPU or even multi-node training and wire their training state management and logging completely custom.

Originally founded by William Falcon in 2019 [@falcon2019lightning], PyTorch Lightning is an open-source framework written in Python [@vanrossum1991interactively] and distributed under the Apache 2.0 license. Its motto has always been "you do the research - we do the engineering" meaning that it separates the scientific part like model and data definition from the training and scaling infrastructure.

PyTorch Lightning consists of two subpackages, providing a high-level declarative trainer in `lightning.pytorch` (also distributed as `pytorch_lightning` for historic reasons and backwards compatibility) as well as lower-level building blocks available as `lightning.fabric`.
While the high-level trainer uses the building blocks internally, these also allow users to write their own trainer without having to care about the underlying engineering and have their code run seamlessly on a single laptop CPU (both ARM and x64), over Apple Silicon GPUs with shared systems memory, single- and multi-GPU setups using CUDA up to TPU clusters without requiring major code changes.
Furthermore, PyTorch Lightning encapsulates a lot of best practices around mixed precision training, checkpointing, logging and more into its internal trainer, making them available to researchers without knowing all the technical implementation details.
Thus it builds a framework for standardized and reproducible research codebases on top of a single, battle-, unit- and integration-tested foundation.

# Statement of need

In typical research code, scientific logic (model architectures, loss definitions, optimization targets and strategies) and underlying training infrastructure code are highly interconnected and even interdependent making it impossible to reuse code efficiently, opening room for errors and inconsistencies across projects even from the same researcher in both training and validation.
These range from subtle engineering mistakes such as omitting PyTorch's `model.eval()` or `torch.no_grad()` during validation, stalled training due to incorrect distributed setups or wrong evaluation results due to repeated or dropped samples during evaluation caused by wrong distributed dataloading setups.
The multitude of possible errors, inconsistencies and inaccuracies made it hard to compare own research to published state of the art.
These challenges intensify as models and experiments scale in both the used compute and data, but also in the increased duration of conducting these trainings. 
A common workflow among academic researchers, graduate students, and applied scientists is to prototype models on local workstations or even laptops before deploying them on increasingly capable institutional high-performance computing clusters (e.g., SLURM) or cloud accelerators. Basic logic checks could often be done on a CPU, while tensors being on the correct device could only be checked with an actual hardware accelerator (typically a CUDA-capable GPU). From there, depending on model and data size, the experiment has to be tested w.r.t. multi-GPU and eventually multi-node setup while using the simplest and cheapest infrastructure available to replicate the required scenario.
Adapting hand-written loops and training modes across single-device execution, Distributed Data Parallel (DDP), Fully Sharded Data Parallel (FSDP) [@zhao2023fsdp], and DeepSpeed [@rasley2020deepspeed] requires invasive code modifications effectively preventing code reuse.

PyTorch Lightning addresses this gap by defining a standardized interface for PyTorch research code isolating scientific components (as self-contained modules) from hardware orchestration, distributed communication, precision management, checkpointing, and logging which are delegated to thoroughly tested, reusable runtime components.

# State of the field

Several libraries aim to reduce boilerplate or simplify scaling in deep learning, each occupying a distinct point in the trade-off between abstraction and control:

- **Raw PyTorch distributed primitives** (`torch.distributed`, `FSDP`, `DTensor`) offer complete flexibility, but require users to assemble process launchers, checkpointing, mixed precision, and fault-tolerance logic for every project.
- **Hugging Face Transformers and Accelerate** [@wolf2020transformers; @gugger2022accelerate] provide widely adopted tooling; however, the `Transformers` trainer is primarily optimized around sequence-modeling workflows, while `Accelerate` focuses on low-level training loop wrapping without a unified, full-featured trainer, data module, callback, and configuration ecosystem built on shared backends.
- **High-level frameworks** such as Keras [@chollet2015keras], fastai [@howard2020fastai], and PyTorch-Ignite [@fomin2020ignite] simplify standard supervised training, but either target a different ecosystem, introduce opinionated data/model abstractions that diverge from idiomatic PyTorch, or rely on event-handler wiring rather than a cohesive module-and-loop architecture.

PyTorch Lightning was created in 2019 prior to the availability of `Accelerate` or native PyTorch sharding abstractions to preserve full PyTorch compatibility while standardizing research code organization and thereby improving code reusability and general reproducibility. Rather than fragmenting the ecosystem, the project has consolidated community efforts (including merging design ideas and maintainers from Torchbearer [@harris2018torchbearer] and Delira [@haarburger2019delira]), currently tracks upstream PyTorch 2 features such as `torch.compile`, and pairs directly with sibling evaluation libraries such as TorchMetrics [@detlefsen2022torchmetrics] after it originally being part of the PyTorch Lightning codebase as well. Its distinct contribution is offering a continuous spectrum of abstraction. From the fully managed `Trainer` down to low-level `Fabric` opt-in building blocks backed by a single shared hardware and distributed-systems engine.

# Software design

PyTorch Lightning is architected around three design principles: separating research logic from engineering mechanics, providing a continuum of abstraction without lock-in, and keeping subsystems composable.

## Research-engineering separation

In `lightning.pytorch`, a `LightningModule` subclasses `torch.nn.Module` directly ensuring models to remain ordinary PyTorch objects usable even outside of PyTorch Lightning (e.g. with advanced inference engines). Users implement their own Model by subclassing `LightningModule` and implementing focused hooks such as `training_step`, `validation_step`, and `configure_optimizers`. With other hooks providing additional customizability while still providing default implementations. Similarly, `LightningDataModule` provides hooks for dataset downloads, splits, transforms, and dataloaders as a reusable unit. 

A Trainer orchestrates these hooks together with hooks from other classes like `Strategies` (defining specific training algorithms like DDP, FSDP or DeepSpeed), `Accelerators` (specifying the kind of hardware the current training runs on), `PrecisionPlugins` (specifying the model's arithmetic precision during training, e.g. fp32, fp16, bfloat16 or mixed-precision setups) or `Callbacks` (arbitrary code being executed at pre-defined locations in the training loop; used to implement e.g. checkpointing).

PyTorch Lightning deliberately supports both *automatic optimization* (the `Trainer` manages zeroing gradients, backward passes and optimizer steps as well as optional gradient clipping and gradient accumulation) eliminating repetitive failure modes for standard training loops in supervised and self-supervised training and *manual optimization* where all these features are managed manually by the user, allowing for a very high degree of customizability. Manual optimization allows for flexible optimizer step implementations and additional flexibility for adversarial or reinforcement learning as well as multi-optimizer setups.

```python
import lightning as L
import torch
import torch.nn.functional as F

class LitRegressor(L.LightningModule):
    def __init__(self, in_features: int = 16, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = F.mse_loss(self.net(x), y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

# The same module scales across hardware and strategies without code changes
trainer = L.Trainer(
    accelerator="auto",
    devices="auto",
    strategy="fsdp",
    precision="bf16-mixed",
)
```

## Continuum of abstraction: Trainer and Fabric

During the Lightning 2.0 redesign, the hardware and distributed backend was extracted into `lightning.fabric`. Both `Trainer` and `Fabric` share modular abstractions for:

- **Accelerators:** CPU, CUDA, Apple Silicon MPS, and XLA/TPU.
- **Strategies:** Single-device, DDP, FSDP, DeepSpeed, Tensor/Pipeline Model Parallelism, and XLA.
- **Precision plugins:** Full, 16-bit and `bfloat16` mixed precision, `bitsandbytes` quantization, and NVIDIA Transformer Engine.
- **Cluster environments:** Automatic discovery and rank coordination for SLURM, MPI, Kubeflow, and TorchElastic.

When a researcher needs complete control over a custom outer loop, `Fabric` exposes those same scaling primitives (`fabric.setup`, `fabric.setup_dataloaders`, `fabric.backward`) with only a few lines of change to plain PyTorch.

## Extensibility, reproducibility, and quality assurance

Cross-cutting behaviors are decoupled and isolated into their own modules via a hook-based `Callback` interface (supporting checkpointing, early stopping, learning-rate monitoring, stochastic weight averaging, gradient accumulation scheduling, and profiling), pluggable experiment `Logger` backends (with out of the box implementations for TensorBoard, Weights & Biases, MLflow, Comet, CSV, and LitLogger), and `LightningCLI` for declarative, reproducible YAML and command-line experiment configuration.

To ensure reliability across diverse research environments, the repository maintains an extensive automated test suite spanning more than 260 test modules executed in continuous integration across Linux, macOS, and Windows, covering CPU, multi-GPU, and TPU targets across multiple Python and PyTorch releases, accompanied by versioned documentation.

# Research impact statement

PyTorch Lightning has been publicly developed on GitHub since March 2019, accumulating over 11,100 non-merge commits from more than 1,100 contributors, over 31,000 GitHub stars, and more than 10 million monthly PyPI downloads. It is an official PyTorch Ecosystem project governed through an open, documented maintainer process.

The framework has been cited tens of thousands of times in research literature and is the foundation for various prominent research releases and domain-specific open-source libraries across disciplines. Notable examples include Latent Diffusion Models / Stable Diffusion in generative computer vision [@rombach2022ldm], TorchGeo for geospatial and remote-sensing machine learning [@stewart2022torchgeo], Anomalib for industrial visual anomaly detection [@akcay2022anomalib], NVIDIA NeMo [@harper2026nemo], Meta adding support for PyTorch Lightning across their platforms [@testuggine2020reengineering] and the companion TorchMetrics evaluation library [@detlefsen2022torchmetrics], as well as large-scale foundation-model codebases built on Lightning Fabric. By providing a stable, shared execution layer across research labs and downstream packages, PyTorch Lightning has materially lowered the barrier to reproducing and scaling PyTorch experiments.

# AI usage disclosure

Generative AI tools were used during manuscript preparation to assist with structuring the initial outline and copy-editing prose for clarity and compliance with JOSS formatting guidelines. All technical claims, software design descriptions, references, and final manuscript text were independently reviewed, verified, and edited by the human authors, who made all core software and architectural decisions and take full responsibility for the work.
Generative AI tools are furthermore used in maintenance and as *additional* reviewer during framework maintenance. AI reviews do not replace human reviews and all contributions require at least one human maintainer approval.

# Acknowledgements

We recognize William Falcon as the founder of PyTorch Lightning for creating the framework in 2019 and shaping its early vision and open-source community. We also thank the more than 1,100 open-source contributors and Lightning Alumni whose bug reports, pull requests, code reviews, and design discussions have shaped PyTorch Lightning since 2019. We are grateful to the PyTorch core team for ongoing collaboration within the PyTorch Ecosystem, and to Lightning AI (formerly Grid.ai) for sponsoring compute resources and continuous integration infrastructure for multi-GPU and cross-platform testing.

# References
