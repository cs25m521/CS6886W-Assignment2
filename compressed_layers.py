import torch
import torch.nn as nn
import torch.nn.functional as F

from weight_compression import (
    compress_weight,
    decompress_weight,
    compressed_weight_bytes
)


class PackedWeightLayer(nn.Module):
    """Common storage for compressed inference layers."""

    def __init__(self, weight, bias, bits):
        super().__init__()

        compressed = compress_weight(weight, bits)

        # Register compressed tensors as buffers so that
        # model.to(device) moves them automatically.
        self.register_buffer(
            "packed_weight",
            compressed["packed"]
        )

        self.register_buffer(
            "weight_scale",
            compressed["scale"]
        )

        self.register_buffer(
            "weight_minimum",
            compressed["minimum"]
        )

        self.weight_shape = compressed["shape"]
        self.weight_count = compressed["count"]
        self.weight_bits = compressed["bits"]

        # Bias remains uncompressed.
        self.register_buffer(
            "bias",
            bias.detach().clone() if bias is not None else None
        )

    def compressed_weight(self):

        return {
            "packed": self.packed_weight,
            "scale": self.weight_scale,
            "minimum": self.weight_minimum,
            "shape": self.weight_shape,
            "count": self.weight_count,
            "bits": self.weight_bits
        }

    def reconstruct_weight(self):

        return decompress_weight(
            self.compressed_weight()
        )

    def weight_storage_bytes(self):

        return compressed_weight_bytes(
            self.compressed_weight()
        )

    def original_weight_bytes(self):

        return self.weight_count * 4


class CompressedConv2d(PackedWeightLayer):
    """Inference-only convolution with packed weights."""

    def __init__(self, original_layer, bits):

        if not isinstance(original_layer, nn.Conv2d):
            raise TypeError("Expected nn.Conv2d")

        if original_layer.padding_mode != "zeros":
            raise ValueError("Only zero padding is supported")

        super().__init__(
            original_layer.weight,
            original_layer.bias,
            bits
        )

        self.in_channels = original_layer.in_channels
        self.out_channels = original_layer.out_channels

        self.kernel_size = original_layer.kernel_size
        self.stride = original_layer.stride
        self.padding = original_layer.padding
        self.dilation = original_layer.dilation
        self.groups = original_layer.groups

    @torch.no_grad()
    def forward(self, x):

        weight = self.reconstruct_weight()

        output = F.conv2d(
            x,
            weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )

        return output


class CompressedLinear(PackedWeightLayer):
    """Inference-only linear layer with packed weights."""

    def __init__(self, original_layer, bits):

        if not isinstance(original_layer, nn.Linear):
            raise TypeError("Expected nn.Linear")

        super().__init__(
            original_layer.weight,
            original_layer.bias,
            bits
        )

        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features

    @torch.no_grad()
    def forward(self, x):

        weight = self.reconstruct_weight()

        output = F.linear(
            x,
            weight,
            self.bias
        )

        return output
