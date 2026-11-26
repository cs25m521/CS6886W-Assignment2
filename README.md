# CS6886W - Systems Engineering for Deep Learning
## Assignment 2: MobileNetV2 Training and Model Compression

IIT Madras

This repository implements MobileNetV2 training on CIFAR-10
and custom weight and activation compression using low-bit
quantization and actual bit-packed tensor representations.

## 1. Environment

Development and correctness testing environment:

- Python: 3.13.18
- PyTorch: 2.11.0
- Torchvision: 0.26.0
- NumPy: 2.1.3
- Pandas: 2.3.3
- Pillow: 13.0.0
- Weights & Biases: 0.28.1
- Platform: Linux
- Development platform: Kaggle

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU execution, install compatible CUDA-enabled builds
of PyTorch and Torchvision.

## 2. Repository Structure

| File | Description |
|---|---|
| mobilenetv2.py | MobileNetV2 architecture |
| dataloader.py | CIFAR-10 preparation and augmentation |
| main.py | Baseline training and checkpoint management |
| train.py | Training and evaluation functions |
| checkpoint_storage.py | Persistent W&B checkpoint backups |
| compression.py | Custom bit packing and unpacking |
| weight_compression.py | Per-channel weight compression |
| activation_compression.py | Dynamic activation compression |
| compressed_layers.py | Packed convolution and linear layers |
| compressed_model.py | Model-wide weight compression |
| compressed_inference.py | Packed activation inference |
| memory_analysis.py | Model memory and metadata accounting |
| evaluate_compression.py | Compression accuracy evaluation |
| run_experiments.py | Automated compression experiments |
| test_compression.py | Consolidated correctness tests |
| requirements.txt | Dependency versions |

## 3. Dataset Preparation

Download CIFAR-10 using Torchvision:

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
```

Use `--data-root data` when running the training and
evaluation scripts.

On Kaggle, the existing attached CIFAR-10 dataset can
be used directly.

Dataset partition:

- Training: 45,000 images
- Validation: 5,000 images
- Testing: 10,000 images
- Random seed: 42

Validation images are selected reproducibly from the
original training dataset.

Training transformations:

1. Random crop with padding of 4
2. Random horizontal flip
3. CIFAR-10 AutoAugment policy
4. Conversion to tensor
5. Channel-wise normalization
6. Cutout with one 16-pixel hole

Normalization:

- Mean: [129.3/255, 124.1/255, 112.4/255]
- Standard deviation: [68.2/255, 65.4/255, 70.4/255]

Validation and test transformations use tensor conversion
and normalization without training augmentation.

## 4. Baseline Model

MobileNetV2 is trained from scratch without pretrained weights.

Default configuration:

| Parameter | Value |
|---|---|
| Number of classes | 10 |
| Width multiplier | 1.0 |
| Initial convolution stride | 1 |
| Dropout | 0.2 |
| Batch normalization | Torchvision defaults |
| Optimizer | SGD with Nesterov momentum |
| Momentum | 0.9 |
| Learning rate | 0.05 |
| Learning rate schedule | Cosine annealing |
| Weight decay | 0.0005 |
| Label smoothing | 0.1 |
| Batch size | 128 |
| Default epochs | 200 |
| Seed | 42 |

The initial convolution stride is changed from 2 to 1
to preserve spatial information in 32x32 CIFAR-10 images.

Baseline parameter count: 2,236,682.

Baseline parameter and buffer storage:
9,083,592 bytes (9.083592 MB).

The final training configuration and measured accuracy
will be recorded after the actual training run.

## 5. Compression Methodology

### Weight Compression

Weights of convolution and linear layers are compressed
using custom per-output-channel affine quantization.

Supported bit widths: 2, 4, 8 and 32.

For each output channel:

    scale = (maximum - minimum) / (2^bits - 1)

    q = round((weight - minimum) / scale)

    reconstructed_weight = q * scale + minimum

Quantized values are clipped to the representable range.

Constant-valued channels are handled separately by
replacing zero scales with one.

The quantized integers are packed into uint8 tensors:

- 2-bit: four values per byte
- 4-bit: two values per byte
- 8-bit: one value per byte
- 32-bit: uncompressed FP32 representation

The original FP32 convolution and linear weights are
not retained in compressed layers.

Weights are temporarily reconstructed for convolution
and linear operations during inference.

### Activation Compression

Dynamic per-tensor affine quantization is applied to
feature-block outputs and the pooled classifier input.

There are 20 activation compression boundaries:

- 19 MobileNetV2 feature-block outputs
- 1 global average pooling output

Activations are quantized, packed, and reconstructed
before the next computation.

Internal residual connections remain unchanged.

### Layer Exceptions

Batch normalization parameters and buffers, biases,
internal block activations, raw input images and final
classification logits remain uncompressed.

Mixed-precision overrides are supported for individual
weight layers and activation boundaries.

No built-in quantization or compression API is used
to implement the compression algorithms.

## 6. Memory Accounting

Model size includes:

- Packed weight payloads
- Quantization scales and minimum values
- Estimated compact structural metadata
- Uncompressed parameters and registered buffers

Weight quantization metadata consists of two FP32
values per output channel.

Activation quantization metadata consists of two FP32
values per compressed tensor.

Structural metadata includes:

- Shape: 4 bytes per dimension
- Original element count: 8 bytes
- Bit width: 1 byte
- Number of dimensions: 1 byte

The compression ratios are calculated as:

    Weight ratio =
        original Conv/Linear weight bytes /
        stored Conv/Linear weight bytes

    Model ratio =
        original model bytes /
        compressed model bytes

    Activation ratio =
        sum of original activation boundary bytes /
        sum of stored activation boundary bytes

Activation measurements include metadata and are
aggregated across all evaluated batches.

Model sizes use decimal MB (1 MB = 1,000,000 bytes).

### Measurement Limitations

Packed payloads and quantization metadata are stored
as actual tensors in memory.

Structural metadata is estimated using a compact
representation rather than Python object sizes.

Temporary reconstructed FP32 tensors, operator
workspaces, allocator overhead, and Python runtime
overhead are not included in the model-size estimate.

Activation boundary storage is not equivalent to
peak process RAM or GPU memory usage.

Compression does not necessarily improve inference
latency or reduce peak runtime memory.

## 7. Correctness Tests

```bash
python test_compression.py
```

The test suite checks:

- Exact bit-packing round trips
- Non-aligned tensor lengths
- Weight quantization error bounds
- Activation quantization error bounds
- Constant and zero tensors
- Standard, depthwise and pointwise convolutions
- Linear layers
- Model memory accounting
- End-to-end inference
- FP32 equivalence
- Mixed-precision compression

These tests do not require a trained checkpoint.

## 8. Baseline Training

Configure W&B authentication using:

```bash
wandb login
```

Alternatively, configure WANDB_API_KEY securely
through the environment.

Default training command:

```bash
python main.py \
    --epochs 200 \
    --batch-size 128 \
    --lr 0.05 \
    --seed 42 \
    --val-size 5000 \
    --device cuda \
    --data-root data \
    --output-dir results/baseline \
    --artifact-interval 5 \
    --wandb
```

The checkpoint with the highest validation accuracy
is saved as:

    results/baseline/checkpoints/best.pth

The latest resumable training checkpoint is saved as:

    results/baseline/checkpoints/latest.pth

Training history and final metrics are saved in CSV files.

The final baseline test accuracy is measured using
the best validation checkpoint.

## 9. Training Recovery

Resume using the same training configuration:

```bash
python main.py \
    --epochs 200 \
    --batch-size 128 \
    --lr 0.05 \
    --seed 42 \
    --val-size 5000 \
    --device cuda \
    --data-root data \
    --output-dir results/baseline \
    --artifact-interval 5 \
    --resume results/baseline/checkpoints/latest.pth \
    --wandb
```

The checkpoint restores model, optimizer, scheduler,
training history and random-number generator states.

Periodic W&B artifacts provide persistent checkpoint
storage across temporary Kaggle sessions.

## 10. Compression Evaluation

Evaluate an individual configuration:

```bash
python evaluate_compression.py \
    --checkpoint results/baseline/checkpoints/best.pth \
    --weight-bits 4 \
    --activation-bits 4 \
    --batch-size 128 \
    --data-root data \
    --split test \
    --device cuda \
    --wandb
```

Use `--split val` for compression tuning.

Use the same validation size and seed as baseline
training when evaluating the validation split.

### Mixed-Precision Evaluation

```bash
python evaluate_compression.py \
    --checkpoint results/baseline/checkpoints/best.pth \
    --weight-bits 4 \
    --activation-bits 4 \
    --weight-overrides '{"features.0.0":8,"classifier.1":8}' \
    --activation-overrides '{"features.0":8,"pool":8}' \
    --split val \
    --batch-size 128 \
    --data-root data \
    --device cuda \
    --run-name mixed_W4_A4 \
    --wandb
```

## 11. Automated Experiments

Validation-based evaluation:

```bash
python run_experiments.py \
    --checkpoint results/baseline/checkpoints/best.pth \
    --batch-size 128 \
    --data-root data \
    --split val \
    --device cuda \
    --wandb
```

Final test evaluation:

```bash
python run_experiments.py \
    --checkpoint results/baseline/checkpoints/best.pth \
    --batch-size 128 \
    --data-root data \
    --split test \
    --device cuda \
    --wandb
```

The sweep evaluates nine compressed configurations
using all combinations of 2, 4 and 8-bit weights
and activations, plus an FP32 reference.

Append `--resume` to recover completed local
experiments using identical settings.

Checkpoint SHA-256 hashes and configuration manifests
are used to verify experiment recovery.

## 12. Experiment Tracking

W&B project:

https://wandb.ai/ncs25m521-iitm/CS6886W-Assignment2

Run groups:

- baseline: actual baseline training
- compression-tuning: validation experiments
- compression: final test experiments
- smoke-tests: implementation verification only

Parallel Coordinates chart axes:

- weight_bits
- activation_bits
- model_compression_ratio
- model_size_mb
- test_accuracy

Smoke-test runs must be excluded from final results.

## 13. Verified Storage Results

The following values were verified using the default
MobileNetV2 architecture and randomly initialized weights.

| Weight bits | Model size (MB) | Weight ratio | Model ratio |
|---|---:|---:|---:|
| 32 | 9.083592 | 1.0000 | 1.0000 |
| 8 | 2.613810 | 3.7643 | 3.4752 |
| 4 | 1.512530 | 7.1097 | 6.0056 |
| 2 | 0.961890 | 12.7956 | 9.4435 |

These are structural storage verification results,
not final trained-model accuracy results.

## 14. References

- Assignment-provided quantization reference:
  https://github.com/DextroLaev/CS6886-Sys_for_dl-Assignment3

- Torchvision MobileNetV2 implementation:
  https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py

The CIFAR-10 data augmentation pipeline is adapted from
the assignment-provided reference repository.

## 15. Repository

https://github.com/cs25m521/CS6886W-Assignment2
