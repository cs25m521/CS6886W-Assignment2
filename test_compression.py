import unittest

import torch
import torch.nn as nn

from compression import pack_bits, unpack_bits

from weight_compression import (
    compress_weight,
    decompress_weight
)

from activation_compression import (
    compress_activation,
    decompress_activation
)

from compressed_layers import (
    CompressedConv2d,
    CompressedLinear
)

from mobilenetv2 import mobilenetv2
from compressed_model import compress_model_weights
from compressed_inference import CompressedMobileNetV2
from memory_analysis import analyze_model_memory


class CompressionTests(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_bit_packing(self):

        for bits in (2, 4, 8):

            for count in (1, 7, 32, 1003):

                with self.subTest(bits=bits, count=count):

                    values = torch.randint(
                        0, 2 ** bits,
                        (count,),
                        dtype=torch.uint8
                    )

                    packed, original_count = pack_bits(
                        values, bits
                    )

                    restored = unpack_bits(
                        packed, bits, original_count
                    )

                    self.assertTrue(
                        torch.equal(values, restored)
                    )

                    self.assertEqual(
                        packed.numel(),
                        (count * bits + 7) // 8
                    )

                    self.assertEqual(
                        packed.dtype, torch.uint8
                    )

    def test_weight_compression(self):

        weights = [
            torch.randn(32, 3, 3, 3),
            torch.randn(32, 1, 3, 3),
            torch.randn(10, 1280),
            torch.full((4, 7), -2.5),
            torch.zeros(4, 7)
        ]

        for weight in weights:

            for bits in (2, 4, 8):

                compressed = compress_weight(
                    weight, bits
                )

                restored = decompress_weight(
                    compressed
                )

                self.assertEqual(
                    restored.shape, weight.shape
                )

                self.assertTrue(
                    torch.isfinite(restored).all()
                )

                scale = compressed["scale"]

                error = (
                    restored - weight
                ).reshape(weight.shape[0], -1).abs()

                self.assertTrue(
                    (error <= scale / 2 + 1e-5).all()
                )

    def test_activation_compression(self):

        activations = [
            torch.randn(4, 32, 16, 16),
            torch.rand(4, 16, 8, 8),
            -torch.rand(4, 16, 8, 8),
            torch.full((3, 7), -2.5),
            torch.zeros(3, 7),
            torch.randn(1003)
        ]

        for activation in activations:

            for bits in (2, 4, 8):

                compressed = compress_activation(
                    activation, bits
                )

                restored = decompress_activation(
                    compressed
                )

                self.assertEqual(
                    restored.shape,
                    activation.shape
                )

                self.assertTrue(
                    torch.isfinite(restored).all()
                )

                error = (
                    restored - activation
                ).abs().max()

                self.assertTrue(
                    error <= compressed["scale"] / 2 + 1e-5
                )

    def test_compressed_layers(self):

        layers = [
            nn.Conv2d(3, 32, 3, padding=1),
            nn.Conv2d(
                32, 32, 3,
                padding=1, groups=32
            ),
            nn.Conv2d(32, 16, 1),
            nn.Linear(1280, 10)
        ]

        for layer in layers:

            for bits in (2, 4, 8):

                if isinstance(layer, nn.Conv2d):

                    compressed = CompressedConv2d(
                        layer, bits
                    )

                    x = torch.randn(
                        2, layer.in_channels, 16, 16
                    )

                else:

                    compressed = CompressedLinear(
                        layer, bits
                    )

                    x = torch.randn(
                        2, layer.in_features
                    )

                output = compressed(x)

                self.assertEqual(
                    output.shape, layer(x).shape
                )

                self.assertTrue(
                    torch.isfinite(output).all()
                )

                self.assertFalse(
                    hasattr(compressed, "weight")
                )

                self.assertEqual(
                    len(list(compressed.parameters())),
                    0
                )

                self.assertEqual(
                    compressed.packed_weight.dtype,
                    torch.uint8
                )

    def test_model_memory(self):

        baseline = mobilenetv2().eval()

        expected_sizes = {
            32: 9083592,
            8: 2613810,
            4: 1512530,
            2: 961890
        }

        for bits, expected in expected_sizes.items():

            model = compress_model_weights(
                baseline, weight_bits=bits
            )

            stats = analyze_model_memory(model)

            self.assertEqual(
                stats["model_bytes"], expected
            )

            self.assertEqual(
                stats["original_model_bytes"],
                9083592
            )

            self.assertEqual(
                stats["compressed_layers"],
                0 if bits == 32 else 53
            )

        # Ensure original model was not modified.
        self.assertEqual(
            analyze_model_memory(baseline)["model_bytes"],
            9083592
        )

    def test_end_to_end_inference(self):

        baseline = mobilenetv2().eval()

        x = torch.randn(2, 3, 32, 32)

        with torch.inference_mode():
            reference = baseline(x)

        configurations = [(32, 32)] + [
            (w, a)
            for w in (2, 4, 8)
            for a in (2, 4, 8)
        ]

        for wbits, abits in configurations:

            with self.subTest(wbits=wbits, abits=abits):

                model = compress_model_weights(
                    baseline,
                    weight_bits=wbits
                )

                model = CompressedMobileNetV2(
                    model,
                    activation_bits=abits
                )

                output = model(x)

                stats = model.activation_statistics()

                self.assertEqual(
                    output.shape, (2, 10)
                )

                self.assertTrue(
                    torch.isfinite(output).all()
                )

                self.assertEqual(
                    stats["activation_boundaries"], 20
                )

                if abits == 32:

                    torch.testing.assert_close(
                        output,
                        reference,
                        rtol=0,
                        atol=0
                    )

                else:

                    self.assertGreater(
                        stats["activation_compression_ratio"],
                        1.0
                    )

                    self.assertEqual(
                        stats["activation_metadata_bytes"],
                        672
                    )

    def test_mixed_precision(self):

        baseline = mobilenetv2().eval()

        model = compress_model_weights(
            baseline,
            weight_bits=4,
            layer_bits={
                "features.0.0": 8,
                "classifier.1": 8
            }
        )

        self.assertEqual(
            model.features[0][0].weight_bits, 8
        )

        self.assertEqual(
            model.classifier[1].weight_bits, 8
        )

        self.assertEqual(
            analyze_model_memory(model)["model_bytes"],
            1519362
        )

        model = CompressedMobileNetV2(
            model,
            activation_bits=4,
            activation_overrides={
                "features.0": 8,
                "pool": 32
            }
        )

        output = model(
            torch.randn(2, 3, 32, 32)
        )

        records = model.activation_records

        self.assertEqual(records[0]["bits"], 8)
        self.assertEqual(records[-1]["bits"], 32)
        self.assertEqual(output.shape, (2, 10))


if __name__ == "__main__":

    unittest.main(verbosity=2)
