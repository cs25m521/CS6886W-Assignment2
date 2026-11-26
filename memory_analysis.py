import torch
import torch.nn as nn

from compression import tensor_bytes
from compressed_layers import PackedWeightLayer


def model_tensor_bytes(model):
    """Total registered parameter and buffer bytes."""

    parameter_bytes = sum(
        tensor_bytes(p)
        for p in model.parameters()
    )

    buffer_bytes = sum(
        tensor_bytes(b)
        for b in model.buffers()
    )

    return parameter_bytes + buffer_bytes


def analyze_model_memory(model):
    """Analyze persistent model and weight storage."""

    original_weight_bytes = 0
    stored_weight_bytes = 0

    packed_payload_bytes = 0
    quantization_metadata_bytes = 0
    structural_metadata_bytes = 0

    uncompressed_weight_bytes = 0

    compressed_layers = 0
    uncompressed_layers = 0

    layer_details = []

    for name, layer in model.named_modules():

        if isinstance(layer, PackedWeightLayer):

            original = layer.original_weight_bytes()

            payload = tensor_bytes(
                layer.packed_weight
            )

            quant_metadata = (
                tensor_bytes(layer.weight_scale)
                + tensor_bytes(layer.weight_minimum)
            )

            structural_metadata = (
                4 * len(layer.weight_shape) + 8 + 1 + 1
            )

            stored = (
                payload
                + quant_metadata
                + structural_metadata
            )

            original_weight_bytes += original
            stored_weight_bytes += stored

            packed_payload_bytes += payload

            quantization_metadata_bytes += quant_metadata

            structural_metadata_bytes += structural_metadata

            compressed_layers += 1

            layer_details.append({
                "layer": name,
                "type": type(layer).__name__,
                "bits": layer.weight_bits,
                "original_bytes": original,
                "packed_bytes": payload,
                "metadata_bytes": (
                    quant_metadata + structural_metadata
                ),
                "stored_bytes": stored,
                "compression_ratio": original / stored
            })

        elif isinstance(layer, (nn.Conv2d, nn.Linear)):

            original = tensor_bytes(layer.weight)

            original_weight_bytes += original
            stored_weight_bytes += original
            uncompressed_weight_bytes += original

            uncompressed_layers += 1

            layer_details.append({
                "layer": name,
                "type": type(layer).__name__,
                "bits": 32,
                "original_bytes": original,
                "packed_bytes": 0,
                "metadata_bytes": 0,
                "stored_bytes": original,
                "compression_ratio": 1.0
            })

    registered_tensor_bytes = model_tensor_bytes(model)

    # Quantization metadata tensors are already included
    # in registered buffers. Do not count them twice.
    model_bytes = (
        registered_tensor_bytes
        + structural_metadata_bytes
    )

    other_model_bytes = (
        model_bytes - stored_weight_bytes
    )

    original_model_bytes = (
        original_weight_bytes + other_model_bytes
    )

    return {
        "original_weight_bytes": original_weight_bytes,

        "stored_weight_bytes": stored_weight_bytes,

        "packed_payload_bytes": packed_payload_bytes,

        "uncompressed_weight_bytes":
            uncompressed_weight_bytes,

        "quantization_metadata_bytes":
            quantization_metadata_bytes,

        "structural_metadata_bytes":
            structural_metadata_bytes,

        "total_metadata_bytes": (
            quantization_metadata_bytes
            + structural_metadata_bytes
        ),

        "other_model_bytes": other_model_bytes,

        "registered_tensor_bytes":
            registered_tensor_bytes,

        "original_model_bytes": original_model_bytes,

        "model_bytes": model_bytes,

        "model_size_mb": model_bytes / 1e6,

        "model_size_mib": model_bytes / (1024 ** 2),

        "weight_compression_ratio": (
            original_weight_bytes / stored_weight_bytes
            if stored_weight_bytes else 1.0
        ),

        "model_compression_ratio": (
            original_model_bytes / model_bytes
            if model_bytes else 1.0
        ),

        "compressed_layers": compressed_layers,

        "uncompressed_layers": uncompressed_layers,

        "layer_details": layer_details
    }
