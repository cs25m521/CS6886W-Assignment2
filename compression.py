import torch


SUPPORTED_BITS = (2, 3, 4, 5, 6, 7, 8)


def pack_bits(values, bits):
    """Pack unsigned quantized integers into uint8 storage."""

    if bits not in SUPPORTED_BITS:
        raise ValueError(
            "Supported bit widths: 2 through 8"
        )

    values = values.reshape(-1)
    max_value = (1 << bits) - 1

    if values.is_floating_point():

        if not torch.isfinite(values).all():
            raise ValueError("Non-finite values")

        if torch.any(values != values.round()):
            raise ValueError("Values must be integers")

    if torch.any(values < 0) or torch.any(values > max_value):
        raise ValueError("Values outside supported range")

    values = values.to(torch.uint8)

    original_count = values.numel()

    # Empty tensor handling.
    if original_count == 0:
        return values.clone(), 0

    # Original optimized packing path.
    if bits in (2, 4, 8):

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

    # Intermediate-bit packing.
    # Eight b-bit values occupy exactly b bytes.

    padding = (-original_count) % 8

    if padding:

        values = torch.cat([
            values,
            torch.zeros(
                padding,
                dtype=torch.uint8,
                device=values.device
            )
        ])

    groups = values.reshape(-1, 8)

    packed = torch.zeros(
        (groups.shape[0], bits),
        dtype=torch.uint8,
        device=values.device
    )

    for i in range(8):

        bit_position = i * bits

        byte_index = bit_position // 8
        bit_offset = bit_position % 8

        value = groups[:, i]

        # Lower portion in the current byte.
        packed[:, byte_index] |= value << bit_offset

        # Remaining portion in the next byte.
        if bit_offset + bits > 8:

            packed[:, byte_index + 1] |= (
                value >> (8 - bit_offset)
            )

    required_bytes = (
        original_count * bits + 7
    ) // 8

    # Remove unnecessary padding bytes.
    # Clone ensures no unused backing storage is retained.
    packed = (
        packed.reshape(-1)[:required_bytes]
        .clone()
    )

    return packed, original_count


def unpack_bits(packed, bits, original_count):
    """Recover unsigned quantized integers."""

    if bits not in SUPPORTED_BITS:
        raise ValueError(
            "Supported bit widths: 2 through 8"
        )

    if original_count < 0:
        raise ValueError("Invalid original count")

    if packed.dtype != torch.uint8:
        raise ValueError("Packed tensor must be uint8")

    packed = packed.reshape(-1)

    expected_bytes = (
        original_count * bits + 7
    ) // 8

    if packed.numel() != expected_bytes:
        raise ValueError("Incorrect packed payload size")

    if original_count == 0:
        return packed.clone()

    mask = (1 << bits) - 1

    # Original optimized unpacking path.
    if bits in (2, 4, 8):

        values_per_byte = 8 // bits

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

    # Intermediate-bit unpacking.

    group_count = (original_count + 7) // 8

    required_group_bytes = group_count * bits

    padding = required_group_bytes - packed.numel()

    if padding:

        packed = torch.cat([
            packed,
            torch.zeros(
                padding,
                dtype=torch.uint8,
                device=packed.device
            )
        ])

    groups = packed.reshape(-1, bits)

    unpacked = torch.empty(
        (group_count, 8),
        dtype=torch.uint8,
        device=packed.device
    )

    for i in range(8):

        bit_position = i * bits

        byte_index = bit_position // 8
        bit_offset = bit_position % 8

        value = groups[:, byte_index] >> bit_offset

        if bit_offset + bits > 8:

            value = value | (
                groups[:, byte_index + 1]
                << (8 - bit_offset)
            )

        unpacked[:, i] = value & mask

    return unpacked.reshape(-1)[:original_count]


def tensor_bytes(tensor):
    """Return logical tensor size in bytes."""

    return tensor.numel() * tensor.element_size()
