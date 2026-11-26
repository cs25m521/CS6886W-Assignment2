import torch


def pack_bits(values, bits):
    """Pack unsigned quantized integers into uint8 storage."""

    if bits not in (2, 4, 8):
        raise ValueError("Supported bit widths: 2, 4, 8")

    values = values.reshape(-1)
    max_value = (1 << bits) - 1

    if torch.any(values < 0) or torch.any(values > max_value):
        raise ValueError("Values outside supported range")

    if values.is_floating_point():
        if torch.any(values != values.round()):
            raise ValueError("Values must be integers")

    values = values.to(torch.uint8)

    original_count = values.numel()
    values_per_byte = 8 // bits

    padding = (-original_count) % values_per_byte

    if padding:
        values = torch.cat([
            values,
            torch.zeros(
                padding,
                dtype=torch.uint8,
                device=values.device
            )
        ])

    values = values.reshape(-1, values_per_byte)

    packed = torch.zeros(
        values.shape[0],
        dtype=torch.uint8,
        device=values.device
    )

    for i in range(values_per_byte):
        packed |= values[:, i] << (i * bits)

    return packed, original_count


def unpack_bits(packed, bits, original_count):
    """Recover unsigned quantized integers."""

    if bits not in (2, 4, 8):
        raise ValueError("Supported bit widths: 2, 4, 8")

    values_per_byte = 8 // bits
    mask = (1 << bits) - 1

    unpacked = torch.empty(
        (packed.numel(), values_per_byte),
        dtype=torch.uint8,
        device=packed.device
    )

    for i in range(values_per_byte):
        unpacked[:, i] = (
            packed >> (i * bits)
        ) & mask

    return unpacked.reshape(-1)[:original_count]


def tensor_bytes(tensor):
    """Return logical tensor size in bytes."""
    return tensor.numel() * tensor.element_size()
