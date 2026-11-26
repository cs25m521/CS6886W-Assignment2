
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


def mobilenetv2(num_classes=10, width_mult=1.0, dropout=0.2):

    model = mobilenet_v2(
        weights=None,
        num_classes=num_classes,
        width_mult=width_mult,
        dropout=dropout
    )

    # Adapt initial convolution for CIFAR-10
    model.features[0][0].stride = (1, 1)

    return model
