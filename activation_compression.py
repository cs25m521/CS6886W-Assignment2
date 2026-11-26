import torch

from compression import (
    pack_bits,
    unpack_bits,
    tensor_bytes
)


@torch.no_grad()
def compress_activation(activation, bits):
    """Dynamic per-tensor activation quantization."""

    if bits not in (2, 4, 8):
        raise ValueError("Supported bit widths: 2, 4, 8")

    activation = activation.detach().float()

    original_shape = tuple(activation.shape)

    qmax = (1 << bits) - 1

    minimum = activation.amin()
    maximum = activation.amax()

    scale = (maximum - minimum) / qmax

    # Handle constant-valued activation tensors.
    scale = torch.where(
        scale == 0,
        torch.ones_like(scale),
        scale
    )

    quantized = torch.round(
        (activation - minimum) / scale
    ).clamp(0, qmax).to(torch.uint8)

    packed, count = pack_bits(quantized, bits)

    return {
        "packed": packed,
        "scale": scale,
        "minimum": minimum,
        "shape": original_shape,
        "count": count,
        "bits": bits
    }


@torch.no_grad()
def decompress_activation(compressed):
    """Reconstruct FP32 activations."""

    quantized = unpack_bits(
        compressed["packed"],
        compressed["bits"],
        compressed["count"]
    ).float()

    activation = (
        quantized * compressed["scale"]
        + compressed["minimum"]
    )

    return activation.reshape(compressed["shape"])


def compressed_activation_bytes(compressed):
    """Estimate activation storage including metadata."""

    packed_bytes = tensor_bytes(compressed["packed"])

    scale_bytes = tensor_bytes(compressed["scale"])

    minimum_bytes = tensor_bytes(compressed["minimum"])

    structural_bytes = (
        4 * len(compressed["shape"]) + 8 + 1 + 1
    )

    return (
        packed_bytes
        + scale_bytes
        + minimum_bytes
        + structural_bytes
    )
