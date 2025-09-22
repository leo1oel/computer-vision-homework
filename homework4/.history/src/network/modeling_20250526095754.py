# network/modeling.py
import torch.nn as nn
import torch.nn.functional as F

from .aspp import build_aspp
from .backbone import build_backbone
from .decoder import build_decoder


class DeepLabV3(nn.Module):
    def __init__(
        self,
        backbone="resnet50",
        output_stride=16,
        num_classes=21,
        sync_bn=True,
        freeze_bn=False,
        pretrained=True,
    ):
        super(DeepLabV3, self).__init__()
        if backbone == "drn":
            output_stride = 8

        if sync_bn == True:
            BatchNorm = nn.SyncBatchNorm
        else:
            BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm, pretrained)
        self.aspp = build_aspp(backbone, output_stride, BatchNorm)
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

        self.freeze_bn = freeze_bn

    def forward(self, input):
        x, low_level_feat = self.backbone(input)
        x = self.aspp(x)
        x = self.classifier(x)
        x = F.interpolate(x, size=input.size()[2:], mode="bilinear", align_corners=True)

        return x

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.SyncBatchNorm):
                m.eval()
            elif isinstance(m, nn.BatchNorm2d):
                m.eval()

    def get_1x_lr_params(self):
        modules = [self.backbone]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if (
                        isinstance(m[1], nn.Conv2d)
                        or isinstance(m[1], nn.SyncBatchNorm)
                        or isinstance(m[1], nn.BatchNorm2d)
                    ):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p

    def get_10x_lr_params(self):
        modules = [self.aspp, self.classifier]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if (
                        isinstance(m[1], nn.Conv2d)
                        or isinstance(m[1], nn.SyncBatchNorm)
                        or isinstance(m[1], nn.BatchNorm2d)
                    ):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p


class DeepLabV3Plus(nn.Module):
    def __init__(
        self,
        backbone="resnet50",
        output_stride=16,
        num_classes=21,
        sync_bn=True,
        freeze_bn=False,
        pretrained=True,
    ):
        super(DeepLabV3Plus, self).__init__()
        if backbone == "drn":
            output_stride = 8

        if sync_bn == True:
            BatchNorm = nn.SyncBatchNorm
        else:
            BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm, pretrained)
        self.aspp = build_aspp(backbone, output_stride, BatchNorm)
        self.decoder = build_decoder(num_classes, backbone, BatchNorm)

        self.freeze_bn = freeze_bn

    def forward(self, input):
        x, low_level_feat = self.backbone(input)
        x = self.aspp(x)
        x = self.decoder(x, low_level_feat)
        x = F.interpolate(x, size=input.size()[2:], mode="bilinear", align_corners=True)

        return x

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.SyncBatchNorm):
                m.eval()
            elif isinstance(m, nn.BatchNorm2d):
                m.eval()

    def get_1x_lr_params(self):
        modules = [self.backbone]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if (
                        isinstance(m[1], nn.Conv2d)
                        or isinstance(m[1], nn.SyncBatchNorm)
                        or isinstance(m[1], nn.BatchNorm2d)
                    ):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p

    def get_10x_lr_params(self):
        modules = [self.aspp, self.decoder]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if self.freeze_bn:
                    if isinstance(m[1], nn.Conv2d):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p
                else:
                    if (
                        isinstance(m[1], nn.Conv2d)
                        or isinstance(m[1], nn.SyncBatchNorm)
                        or isinstance(m[1], nn.BatchNorm2d)
                    ):
                        for p in m[1].parameters():
                            if p.requires_grad:
                                yield p


# Model factory functions
def deeplabv3_resnet50(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3 model with a ResNet-50 backbone."""
    return DeepLabV3(
        backbone="resnet50",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )


def deeplabv3_resnet101(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3 model with a ResNet-101 backbone."""
    return DeepLabV3(
        backbone="resnet101",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )


def deeplabv3_mobilenet(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3 model with a MobileNetV2 backbone."""
    return DeepLabV3(
        backbone="mobilenet",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )


def deeplabv3plus_resnet50(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3+ model with a ResNet-50 backbone."""
    return DeepLabV3Plus(
        backbone="resnet50",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )


def deeplabv3plus_resnet101(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3+ model with a ResNet-101 backbone."""
    return DeepLabV3Plus(
        backbone="resnet101",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )


def deeplabv3plus_mobilenet(num_classes=21, output_stride=16, pretrained_backbone=True):
    """Constructs a DeepLabV3+ model with a MobileNetV2 backbone."""
    return DeepLabV3Plus(
        backbone="mobilenet",
        output_stride=output_stride,
        num_classes=num_classes,
        pretrained=pretrained_backbone,
    )
