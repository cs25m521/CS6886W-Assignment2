import torch

from compression import (
    pack_bits,
    unpack_bits,
    tensor_bytes,
    SUPPORTED_BITS
)


@torch.no_grad()
def compress_activation(
    activation,
    bits,
    mode="tensor"
):
    """Dynamic per-tensor or per-channel quantization."""

    if bits not in SUPPORTED_BITS:
        raise ValueError("Supported bit widths: 2 through 8")

    if mode not in ("tensor", "channel"):
        raise ValueError("Invalid activation quantization mode")

    activation = activation.detach().float()

    original_shape = tuple(activation.shape)

    qmax = (1 << bits) - 1

    if mode == "tensor":

        # Original per-tensor implementation.
        minimum = activation.amin()
        maximum = activation.amax()

    else:

        # Supported activation layouts:
        # NCHW: convolutional activations
        # NC: pooled activations

        if activation.ndim not in (2, 4):

            raise ValueError(
                "Per-channel quantization requires NC or NCHW"
            )

        # Reduce every dimension except channel dimension.
        reduction_dims = tuple(
            d for d in range(activation.ndim)
            if d != 1
        )

        minimum = activation.amin(
            dim=reduction_dims,
            keepdim=True
        )

        maximum = activation.amax(
            dim=reduction_dims,
            keepdim=True
        )

    scale = (maximum - minimum) / qmax

    # Handle constant tensors and constant channels.
    scale = torch.where(
        scale == 0,
        torch.ones_like(scale),
        scale
    )

    quantized = torch.round(
        (activation - minimum) / scale
    ).clamp(0, qmax).to(torch.uint8)

    packed, count = pack_bits(
        quantized,
        bits
    )

    compressed = {
        "packed": packed,
        "scale": scale,
        "minimum": minimum,
        "shape": original_shape,
        "count": count,
        "bits": bits
    }

    # Preserve the original per-tensor representation.
    if mode == "channel":

        compressed["mode"] = "channel"

    return compressed


@torch.no_grad()
def decompress_activation(compressed):
    """Reconstruct FP32 activations."""

    quantized = unpack_bits(
        compressed["packed"],
        compressed["bits"],
        compressed["count"]
    ).float()

    mode = compressed.get("mode", "tensor")

    if mode == "channel":

        # Restore dimensions before broadcasting
        # channel-specific scale and minimum.
        quantized = quantized.reshape(
            compressed["shape"]
        )

    elif mode != "tensor":

        raise ValueError("Invalid stored quantization mode")

    activation = (
        quantized * compressed["scale"]
        + compressed["minimum"]
    )

    return activation.reshape(
        compressed["shape"]
    )


def compressed_activation_bytes(compressed):
    """Estimate packed activation storage with metadata."""

    packed_bytes = tensor_bytes(
        compressed["packed"]
    )

    scale_bytes = tensor_bytes(
        compressed["scale"]
    )

    minimum_bytes = tensor_bytes(
        compressed["minimum"]
    )

    structural_bytes = (
        4 * len(compressed["shape"])
        + 8 + 1 + 1
    )

    # Account for the additional quantization mode.
    if compressed.get("mode", "tensor") == "channel":

        structural_bytes += 1

    return (
        packed_bytes
        + scale_bytes
        + minimum_bytes
        + structural_bytes
    )
