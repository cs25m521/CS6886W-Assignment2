import torch
import torch.nn as nn
import torch.nn.functional as F

from compression import tensor_bytes

from activation_compression import (
    compress_activation,
    decompress_activation,
    compressed_activation_bytes
)


class CompressedMobileNetV2(nn.Module):
    """
    MobileNetV2 inference with packed activations
    at feature-block boundaries.
    """

    def __init__(
        self,
        model,
        activation_bits=8,
        activation_overrides=None,
        activation_mode="tensor",
        activation_mode_overrides=None
    ):
        super().__init__()

        supported_bits = (2, 3, 4, 5, 6, 7, 8, 32)

        if activation_bits not in supported_bits:
            raise ValueError(
                "Supported activation bits: 2, 3, 4, 5, 6, 7, 8, 32"
            )

        self.model = model

        self.activation_bits = activation_bits

        self.activation_overrides = dict(
            activation_overrides or {}
        )

        valid_names = {
            f"features.{i}"
            for i in range(len(model.features))
        }

        valid_names.add("pool")

        supported_modes = ("tensor", "channel")

        if activation_mode not in supported_modes:
            raise ValueError("Invalid activation mode")

        self.activation_mode = activation_mode

        self.activation_mode_overrides = dict(
            activation_mode_overrides or {}
        )

        for name, mode in self.activation_mode_overrides.items():

            if name not in valid_names:
                raise ValueError(
                    f"Unknown activation boundary: {name}"
                )

            if mode not in supported_modes:
                raise ValueError(
                    f"Invalid activation mode: {mode}"
                )


        for name, bits in self.activation_overrides.items():

            if name not in valid_names:
                raise ValueError(
                    f"Unknown activation boundary: {name}"
                )

            if bits not in supported_bits:
                raise ValueError(
                    f"Invalid activation bits: {bits}"
                )

        self.activation_records = []

        self.eval()
        self.requires_grad_(False)

    def encode(self, x, name):

        bits = self.activation_overrides.get(
            name,
            self.activation_bits
        )

        mode = self.activation_mode_overrides.get(
            name,
            self.activation_mode
        )

        original_bytes = tensor_bytes(x)

        if bits == 32:

            stored = x
            packed_bytes = original_bytes
            metadata_bytes = 0
            stored_bytes = original_bytes

        else:

            stored = compress_activation(
                x,
                bits,
                mode=mode
            )

            packed_bytes = tensor_bytes(
                stored["packed"]
            )

            stored_bytes = (
                compressed_activation_bytes(stored)
            )

            metadata_bytes = (
                stored_bytes - packed_bytes
            )

        self.activation_records.append({
            "layer": name,
            "bits": bits,
            "mode": mode if bits != 32 else "fp32",
            "shape": tuple(x.shape),
            "original_bytes": original_bytes,
            "packed_bytes": packed_bytes,
            "metadata_bytes": metadata_bytes,
            "stored_bytes": stored_bytes,
            "compression_ratio": (
                original_bytes / stored_bytes
            )
        })

        return stored

    def decode(self, stored):

        if isinstance(stored, torch.Tensor):
            return stored

        return decompress_activation(stored)

    @torch.inference_mode()
    def forward(self, x):

        self.activation_records = []

        # First feature block.
        x = self.model.features[0](x)

        stored = self.encode(x, "features.0")

        del x

        # Remaining feature blocks.
        for i in range(1, len(self.model.features)):

            x = self.decode(stored)

            del stored

            x = self.model.features[i](x)

            stored = self.encode(
                x,
                f"features.{i}"
            )

            del x

        # Global average pooling.
        x = self.decode(stored)

        del stored

        x = F.adaptive_avg_pool2d(x, (1, 1))

        x = torch.flatten(x, 1)

        stored = self.encode(x, "pool")

        del x

        # Final classification.
        x = self.decode(stored)

        del stored

        output = self.model.classifier(x)

        return output

    def activation_statistics(self):

        records = self.activation_records

        if not records:
            raise RuntimeError(
                "Run inference before collecting statistics"
            )

        original_bytes = sum(
            r["original_bytes"]
            for r in records
        )

        stored_bytes = sum(
            r["stored_bytes"]
            for r in records
        )

        metadata_bytes = sum(
            r["metadata_bytes"]
            for r in records
        )

        peak_original_bytes = max(
            r["original_bytes"]
            for r in records
        )

        peak_stored_bytes = max(
            r["stored_bytes"]
            for r in records
        )

        return {
            "activation_boundaries": len(records),

            "original_activation_bytes":
                original_bytes,

            "stored_activation_bytes":
                stored_bytes,

            "activation_metadata_bytes":
                metadata_bytes,

            "activation_compression_ratio":
                original_bytes / stored_bytes,

            "peak_original_boundary_bytes":
                peak_original_bytes,

            "peak_stored_boundary_bytes":
                peak_stored_bytes,

            "peak_boundary_compression_ratio":
                peak_original_bytes / peak_stored_bytes,

            "activation_details": list(records)
        }
