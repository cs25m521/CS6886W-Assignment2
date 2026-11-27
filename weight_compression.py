import torch

from compression import (
    pack_bits,
    unpack_bits,
    tensor_bytes
)


@torch.no_grad()
def compress_weight(weight, bits):
    """Per-output-channel affine quantization and packing."""

    if bits not in (2, 3, 4, 5, 6, 7, 8):
        raise ValueError("Supported bit widths: 2, 3, 4, 5, 6, 7, 8")

    weight = weight.detach().float()

    original_shape = tuple(weight.shape)
    channels = weight.shape[0]

    # Flatten each output channel independently.
    w = weight.reshape(channels, -1)

    qmax = (1 << bits) - 1

    w_min = w.amin(dim=1, keepdim=True)
    w_max = w.amax(dim=1, keepdim=True)

    scale = (w_max - w_min) / qmax

    # Prevent division by zero for constant channels.
    scale = torch.where(
        scale == 0,
        torch.ones_like(scale),
        scale
    )

    quantized = torch.round(
        (w - w_min) / scale
    ).clamp(0, qmax).to(torch.uint8)

    packed, count = pack_bits(quantized, bits)

    return {
        "packed": packed,
        "scale": scale,
        "minimum": w_min,
        "shape": original_shape,
        "count": count,
        "bits": bits
    }


@torch.no_grad()
def decompress_weight(compressed):
    """Reconstruct FP32 weights from packed integer codes."""

    packed = compressed["packed"]
    bits = compressed["bits"]
    count = compressed["count"]
    shape = compressed["shape"]

    scale = compressed["scale"]
    minimum = compressed["minimum"]

    quantized = unpack_bits(
        packed, bits, count
    ).reshape(shape[0], -1).float()

    weight = quantized * scale + minimum

    return weight.reshape(shape)


def compressed_weight_bytes(compressed):
    """Estimate packed storage including metadata."""

    packed_bytes = tensor_bytes(compressed["packed"])

    scale_bytes = tensor_bytes(compressed["scale"])

    minimum_bytes = tensor_bytes(compressed["minimum"])

    # Compact structural metadata estimate:
    # Shape: 4 bytes per dimension
    # Element count: 8 bytes
    # Bit width: 1 byte
    # Number of dimensions: 1 byte

    structural_bytes = (
        4 * len(compressed["shape"]) + 8 + 1 + 1
    )

    return (
        packed_bytes
        + scale_bytes
        + minimum_bytes
        + structural_bytes
    )
