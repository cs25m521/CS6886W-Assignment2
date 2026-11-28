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

Final measured baseline results:

- Best validation accuracy: 92.86% (epoch 192)
- Test top-1 accuracy: 92.18%
- Test loss: 0.312718
- Test samples: 10,000
- Training epochs: 200

## 5. Compression Methodology

### Weight Compression

Weights of convolution and linear layers are compressed
using custom per-output-channel affine quantization.

Supported bit widths: 2, 3, 4, 5, 6, 7, 8 and 32.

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
- 3, 5, 6 and 7-bit: contiguous bit-stream packing
- 8-bit: one value per byte
- 32-bit: uncompressed FP32 representation

The original FP32 convolution and linear weights are
not retained in compressed layers.

Weights are temporarily reconstructed for convolution
and linear operations during inference.

### Activation Compression

Dynamic per-tensor or per-channel affine quantization
is applied to feature-block outputs and the pooled
classifier input.

Per-channel activation quantization uses channel-wise
minimum values and scaling factors, reducing errors
caused by differences in channel dynamic ranges.

Activation precisions from 2 to 8 bits are supported,
along with uncompressed FP32 (32 bits).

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
values per compressed tensor in per-tensor mode, or
two FP32 values per channel in per-channel mode.
Per-channel mode includes one additional metadata byte.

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


## 16. Final Experimental Results

The compression search evaluated 904 validation experiments,
representing 902 distinct configuration signatures.

A total of 24 configurations were evaluated on the full
10,000-image CIFAR-10 test set after validation-based selection.

| Configuration | Accuracy (%) | Model size (MB) | Model ratio | Weight ratio | Activation ratio |
|---|---:|---:|---:|---:|---:|
| TEST_W32_A32 | 92.18 | 9.083592 | 1.0000 | 1.0000 | 1.0000 |
| TEST_W8_A8 | 92.11 | 2.613810 | 3.4752 | 3.7643 | 3.9998 |
| TEST_W4_A8 | 90.03 | 1.512530 | 6.0056 | 7.1097 | 3.9998 |
| TEST_IW_D2_DOWN_01 | 90.70 | 1.153394 | 7.8755 | 10.0112 | 4.5555 |
| TEST_FJ_CW_01 | 90.33 | 1.133674 | 8.0125 | 10.2406 | 5.2391 |
| TEST_FJ_D3_10 | 90.26 | 1.116010 | 8.1393 | 10.4553 | 6.4106 |
| TEST_W2_A2 | 9.99 | 0.961890 | 9.4435 | 12.7956 | 15.9960 |


### Selected Balanced Configuration

FJ_CW_01 was selected using validation results before
final test evaluation.

- Validation accuracy: 92.30%
- Test accuracy: 90.33%
- Accuracy drop: 1.85 percentage points
- Estimated model size: 1.133674 MB
- Model compression ratio: 8.0125x
- Weight compression ratio: 10.2406x
- Activation compression ratio: 5.2391x

FJ_D3_10 provides a stronger compression trade-off,
with 90.26% test accuracy, 8.1393x model compression
and 6.4106x activation compression.

### Maximum Observed Compression

Across the evaluated final configurations:

- Maximum model compression ratio: 9.4435x
- Maximum weight compression ratio: 12.7956x
- Maximum activation compression ratio: 15.9960x

These maximum ratios involve substantial accuracy degradation
and are not recommended as balanced operating points.

### Actual GPU Memory Measurements

Twelve GPU memory experiments were performed on a Tesla T4,
using six configurations at batch sizes 1 and 128.

For the selected FJ_CW_01 configuration:

| Metric | FP32 | Compressed |
|---|---:|---:|
| Persistent GPU model memory (MB) | 9.1648 | 1.2411 |
| Peak allocated GPU memory, batch 1 (MB) | 12.7821 | 6.1737 |
| Peak allocated GPU memory, batch 128 (MB) | 119.7896 | 111.8659 |

The measured persistent GPU memory compression is 7.3845x.
Peak allocated memory compression is 2.0704x at batch size 1
and 1.0708x at batch size 128.

Measurements use PyTorch CUDA allocator statistics,
not device-wide VRAM consumption.

Temporary FP32 reconstruction and operator workspaces
limit peak memory savings. The implementation prioritizes
packed storage rather than accelerated low-bit computation.

GPU experiments were conducted using:

- Python 3.13.16
- PyTorch 2.11.0+cu130
- Torchvision 0.26.0+cu130
- NVIDIA Tesla T4 GPUs
- Random seed 42

Final CPU restoration and correctness testing used
Python 3.13.18 and PyTorch 2.11.0+cpu.



## 17. Reproducing the Final Results

### Recover the trained baseline checkpoint

The trained checkpoint and complete experimental results
are available in the W&B artifact:

ncs25m521-iitm/CS6886W-Assignment2/mobilenetv2-complete-assignment-backup:v0

Authenticate using wandb login before downloading.

    python -c "import wandb; wandb.Api().artifact('ncs25m521-iitm/CS6886W-Assignment2/mobilenetv2-complete-assignment-backup:v0').download(root='artifacts/restored')"

    mkdir -p artifacts/baseline_gpu

    cp artifacts/restored/checkpoint/best.pth artifacts/baseline_gpu/best.pth

Expected checkpoint SHA-256:

    3e75aef9456a3ea8c00eb2f3d96b450188e22035075846364915b3884da8ccca

Alternatively, train the baseline using Section 8 and copy
the resulting best checkpoint to the same location.

### Reproduce all 24 final test configurations

Prepare CIFAR-10 in the data directory as described
in Section 3.

    bash submission_results/reproduce_final_results.sh

The script contains the exact weight precisions,
activation precisions, quantization modes, layer overrides,
seed and batch size for every final test configuration.

The original uniform experiment runner remains available
for the ten uniform configurations.

### Saved Experimental Results

The submission_results directory contains:

- Baseline training history and final metrics.
- All validation experiment summaries.
- All 24 final test results.
- Exact selected compression configurations.
- Validation and test Pareto frontiers.
- GPU memory measurements.
- Final analysis figures.
- Reproduction commands.

The complete original experiment outputs are retained
in the W&B backup artifact.

### GPU Memory Measurement Procedure

The baseline and compressed models were constructed on CPU,
loaded with the same trained checkpoint, and transferred
individually to a Tesla T4 GPU.

Six configurations were evaluated using batch sizes 1 and 128.

For each measurement:

1. Release the previous model and clear the CUDA cache.
2. Record initial allocated GPU memory.
3. Transfer the model to GPU and measure persistent storage.
4. Generate synthetic inputs using seed 42.
5. Perform two warm-up forward passes.
6. Reset peak CUDA memory statistics.
7. Perform three synchronized inference measurements.
8. Record peak allocated memory and mean inference latency.

Initial allocated memory was subtracted from persistent
and peak allocated memory measurements.

The configurations were measured sequentially within
the same process, not isolated subprocesses.

The measurements characterize inference memory usage,
not classification accuracy.

### Reproducibility Limitations

The saved reproduction script covers all 24 final test
configurations. The complete exploratory validation search
is documented through its saved configuration records.

GPU allocator measurements may vary with hardware,
software versions and runtime conditions.

The original trained checkpoint is recommended for
reproducing the reported compression accuracy results.

