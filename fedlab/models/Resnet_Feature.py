import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from copy import deepcopy


class MNISTFeatureExtractor(nn.Module):
    def __init__(
        self,
        pretrained_path=None,
        vec_channels=512,
        img_channels=3,
        out_size=32,
        use_in_norm=True,
        resnet_type="resnet18",
        resnet_pretrained=False,
        remove_maxpool=False,
    ):
        super().__init__()

        self.vec_channels = vec_channels
        self.img_channels = img_channels
        self.out_size = out_size
        self.use_in_norm = use_in_norm

        # -----------------------------
        # 1. Backbone: ResNet
        # -----------------------------
        self.backbone, backbone_out_channels = self._create_resnet_backbone(
            resnet_type,
            pretrained=resnet_pretrained,
            remove_maxpool=remove_maxpool,
        )

        # -----------------------------
        # 2. Channel projection
        # -----------------------------
        self.reduce_vec = nn.Conv2d(
            backbone_out_channels, vec_channels, kernel_size=1, bias=False
        )
        self.img_proj = nn.Conv2d(
            vec_channels, img_channels, kernel_size=1, bias=True
        )

        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

        self._init_weights()

        if pretrained_path and os.path.exists(pretrained_path):
            self._load_compatible_weights(pretrained_path)

    # =====================================================
    # Backbone
    # =====================================================
    def _create_resnet_backbone(self, resnet_type, pretrained, remove_maxpool):
        if resnet_type == "resnet18":
            net = models.resnet18(pretrained=pretrained)
            out_channels = 512
        elif resnet_type == "resnet34":
            net = models.resnet34(pretrained=pretrained)
            out_channels = 512
        elif resnet_type == "resnet50":
            net = models.resnet50(pretrained=pretrained)
            out_channels = 2048
        else:
            raise ValueError(f"Unsupported resnet type: {resnet_type}")

        layers = [
            net.conv1,
            net.bn1,
            net.relu,
        ]

        if not remove_maxpool:
            layers.append(net.maxpool)

        layers.extend([
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
        ])

        backbone = nn.Sequential(*layers)
        return backbone, out_channels

    # =====================================================
    # Init
    # =====================================================
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _load_compatible_weights(self, pretrained_path):
        try:
            sd = torch.load(pretrained_path, map_location="cpu")
            if any(k.startswith("module.") for k in sd):
                sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

            self.backbone.load_state_dict(sd, strict=False)
        except Exception:
            pass

    # =====================================================
    # Feature interfaces
    # =====================================================
    def feature_vector(self, x):
        feat = self.backbone(x)
        feat = self.reduce_vec(feat)
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.reduce_vec(feat)

        y = self.img_proj(feat)
        y = F.interpolate(
            y,
            size=(self.out_size, self.out_size),
            mode="bilinear",
            align_corners=False,
        )

        if self.use_in_norm:
            y = self.img_norm(y)

        return torch.tanh(y)

    # =====================================================
    # Teacher Sync (ResNet only, clean version)
    # =====================================================
    def sync_from_teacher(self, teacher, device, freeze=True):
        if isinstance(teacher, nn.DataParallel):
            teacher = teacher.module

        if not hasattr(teacher, "layer1"):
            raise ValueError("Teacher is not a ResNet-like model")

        layers = [
            deepcopy(teacher.conv1),
            deepcopy(teacher.bn1),
            deepcopy(teacher.relu),
        ]

        if hasattr(teacher, "maxpool"):
            layers.append(deepcopy(teacher.maxpool))

        layers.extend([
            deepcopy(teacher.layer1),
            deepcopy(teacher.layer2),
            deepcopy(teacher.layer3),
            deepcopy(teacher.layer4),
        ])

        self.backbone = nn.Sequential(*layers).to(device)

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.to(device)
        self.eval()


class CIFARFeatureExtractor(nn.Module):
    """
    默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
    如需向量特征，可调用 feature_vector(x)。
    ResNet backbone（CIFAR 适配版）。
    """
    def __init__(self,
                 pretrained_path=None,
                 vec_channels=512,     # 中间向量通道数
                 img_channels=3,       # LeNet 期望的输入通道
                 out_size=32,          # LeNet 期望的空间尺寸
                 use_in_norm=True,
                 resnet_type="resnet50"):  # 可选: resnet18 / resnet34 / resnet50
        super().__init__()

        # ========= 1. 构建 ResNet =========
        if resnet_type == "resnet18":
            base = models.resnet18(weights=None)
            backbone_out = 512
        elif resnet_type == "resnet34":
            base = models.resnet34(weights=None)
            backbone_out = 512
        elif resnet_type == "resnet50":
            base = models.resnet50(weights=None)
            backbone_out = 2048
        else:
            raise ValueError(f"Unsupported resnet type: {resnet_type}")

        # ========= 2. CIFAR 适配 =========
        base.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        base.maxpool = nn.Identity()
        base.fc = nn.Linear(backbone_out, 10)

        if pretrained_path is not None:
            sd = torch.load(pretrained_path, map_location="cpu")
            base.load_state_dict(sd, strict=False)

        # ========= 3. 主干（到 layer4 为止） =========
        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,   # Identity
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4
        )

        # ========= 4. 通道压缩 =========
        self.reduce_vec = nn.Conv2d(
            backbone_out, vec_channels, kernel_size=1, bias=False
        )

        # ========= 5. 伪图像投影 =========
        self.img_proj = nn.Conv2d(
            vec_channels, img_channels, kernel_size=1, bias=True
        )
        self.out_size = out_size

        self.use_in_norm = use_in_norm
        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

    # -------------------------------------------------
    # 向量特征
    # -------------------------------------------------
    def feature_vector(self, x):
        """返回 [B, vec_channels] 的全局向量特征"""
        feat = self.backbone(x)              # [B,C,h,w]
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def forward(self, x):
        """
        默认输出 [B,3,32,32] 的“伪图像”，可直接喂给 LeNet。
        """
        feat = self.backbone(x)              # [B,C,h,w]，通常 h=w=4
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        y = self.img_proj(feat)              # [B,3,h,w]
        y = F.interpolate(
            y,
            size=(self.out_size, self.out_size),
            mode="bilinear",
            align_corners=False
        )
        if self.use_in_norm:
            y = self.img_norm(y)
        return y

    def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
        """
        用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
        """
        if isinstance(teacher, nn.DataParallel):
            teacher = teacher.module

        need = ["conv1", "bn1", "relu", "maxpool",
                "layer1", "layer2", "layer3", "layer4"]

        for name in need:
            if not hasattr(teacher, name):
                raise RuntimeError(f"Teacher missing layer: {name}")

        self.backbone = nn.Sequential(
            teacher.conv1,
            teacher.bn1,
            teacher.relu,
            teacher.maxpool,
            teacher.layer1,
            teacher.layer2,
            teacher.layer3,
            teacher.layer4
        )

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.to(device).eval()
