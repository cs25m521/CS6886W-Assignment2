import copy
import torch
import torch.nn as nn

from compressed_layers import (
    CompressedConv2d,
    CompressedLinear,
    PackedWeightLayer
)


@torch.no_grad()
def compress_model_weights(
    model,
    weight_bits=8,
    layer_bits=None,
    inplace=False
):
    """Replace Conv2d and Linear layers with packed layers."""

    supported_bits = (2, 3, 4, 5, 6, 7, 8, 32)

    if weight_bits not in supported_bits:
        raise ValueError("Supported bits: 2, 3, 4, 5, 6, 7, 8, 32")

    layer_bits = dict(layer_bits or {})

    valid_layers = {
        name
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    }

    for name, bits in layer_bits.items():

        if name not in valid_layers:
            raise ValueError(f"Unknown layer: {name}")

        if bits not in supported_bits:
            raise ValueError(f"Invalid bits for {name}")

    if any(
        isinstance(m, PackedWeightLayer)
        for m in model.modules()
    ):
        raise ValueError("Model is already compressed")

    if not inplace:
        model = copy.deepcopy(model)

    def replace_layers(parent, prefix=""):

        for name, child in list(parent.named_children()):

            full_name = (
                f"{prefix}.{name}" if prefix else name
            )

            bits = layer_bits.get(
                full_name, weight_bits
            )

            if isinstance(child, nn.Conv2d):

                if bits != 32:
                    setattr(
                        parent,
                        name,
                        CompressedConv2d(child, bits)
                    )

            elif isinstance(child, nn.Linear):

                if bits != 32:
                    setattr(
                        parent,
                        name,
                        CompressedLinear(child, bits)
                    )

            else:
                replace_layers(child, full_name)

    replace_layers(model)

    model.eval()
    model.requires_grad_(False)

    return model
