# network/backbone.py
import torch.nn as nn
from torchvision import models


class ResNet(nn.Module):
    def __init__(
        self,
        backbone="resnet50",
        output_stride=16,
        BatchNorm=nn.BatchNorm2d,
        pretrained=True,
    ):
        super(ResNet, self).__init__()
        model = getattr(models, backbone)(pretrained)
        if output_stride == 16:
            self.layer4 = self._make_layer(model.layer4, stride=1, dilation=2)
        elif output_stride == 8:
            self.layer3 = self._make_layer(model.layer3, stride=1, dilation=2)
            self.layer4 = self._make_layer(model.layer4, stride=1, dilation=4)

        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4

    def _make_layer(self, layer, stride=1, dilation=1):
        for i, block in enumerate(layer):
            if i == 0:
                block.conv2.stride = (stride, stride)
            if dilation > 1:
                block.conv2.dilation = (dilation, dilation)
                block.conv2.padding = (dilation, dilation)
        return layer

    def forward(self, input):
        x = self.conv1(input)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        low_level_feat = x
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x, low_level_feat


class MobileNetV2(nn.Module):
    def __init__(self, output_stride=16, BatchNorm=nn.BatchNorm2d, pretrained=True):
        super(MobileNetV2, self).__init__()
        model = models.mobilenet_v2(pretrained=pretrained)
        self.features = model.features[:-1]

        if output_stride == 8:
            for i in range(14, len(self.features)):
                if hasattr(self.features[i], "conv"):
                    for conv in self.features[i].conv:
                        if hasattr(conv, "stride"):
                            conv.stride = (1, 1)
                        if hasattr(conv, "dilation"):
                            conv.dilation = (2, 2)
                            conv.padding = (2, 2)
        elif output_stride == 16:
            for i in range(14, len(self.features)):
                if hasattr(self.features[i], "conv"):
                    for conv in self.features[i].conv:
                        if hasattr(conv, "stride"):
                            conv.stride = (1, 1)

    def forward(self, input):
        x = self.features[0](input)
        x = self.features[1](input)
        low_level_feat = x

        for i in range(2, len(self.features)):
            x = self.features[i](x)

        return x, low_level_feat


def build_backbone(backbone, output_stride, BatchNorm, pretrained=True):
    if backbone == "resnet50":
        return ResNet("resnet50", output_stride, BatchNorm, pretrained)
    elif backbone == "resnet101":
        return ResNet("resnet101", output_stride, BatchNorm, pretrained)
    elif backbone == "mobilenet":
        return MobileNetV2(output_stride, BatchNorm, pretrained)
    else:
        raise NotImplementedError
