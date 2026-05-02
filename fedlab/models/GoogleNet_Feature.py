import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from copy import deepcopy
import os


# class MNISTFeatureExtractor(nn.Module):
#     def __init__(self, pretrained_path=None, vec_channels=512, img_channels=3, out_size=32, use_in_norm=True):
#         super().__init__()
        
#         self.vec_channels = vec_channels
#         self.img_channels = img_channels
#         self.out_size = out_size
#         self.use_in_norm = use_in_norm
        
#         self.backbone = self._create_backbone()
        
#         # 关键：修正通道数，匹配backbone实际输出
#         backbone_output_channels = 256  # backbone最后一个卷积输出256通道
#         self.reduce_vec = nn.Conv2d(backbone_output_channels, vec_channels, kernel_size=1, bias=False)
#         self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
        
#         if use_in_norm:
#             self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)
        
#         self._init_weights()
        
#         if pretrained_path and os.path.exists(pretrained_path):
#             self._load_compatible_weights(pretrained_path)
    
#     def _create_backbone(self):
#         return nn.Sequential(
#             nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2, bias=False),
#             nn.BatchNorm2d(32),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2, 2),
            
#             nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(64),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2, 2),
            
#             nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(128),
#             nn.ReLU(inplace=True),
            
#             # 关键：确保最后一个卷积输出256通道，与reduce_vec匹配
#             nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(256),
#             nn.ReLU(inplace=True),
#         )
    
#     def _init_weights(self):
#         with torch.no_grad():
#             sobel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32)
#             sobel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32)
            
#             sobel_x = sobel_x.repeat(3, 1, 1)
#             sobel_y = sobel_y.repeat(3, 1, 1)
            
#             sobel_x_5x5 = torch.zeros(3, 5, 5)
#             sobel_y_5x5 = torch.zeros(3, 5, 5)
#             sobel_x_5x5[:, 1:4, 1:4] = sobel_x
#             sobel_y_5x5[:, 1:4, 1:4] = sobel_y
            
#             self.backbone[0].weight[0] = sobel_x_5x5
#             self.backbone[0].weight[1] = sobel_y_5x5
        
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d) and m is not self.backbone[0]:
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm2d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)
    
#     def _load_compatible_weights(self, pretrained_path):
#         try:
#             sd = torch.load(pretrained_path, map_location="cpu")
#             if any(k.startswith("module.") for k in sd):
#                 sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            
#             # 尝试加载第一层卷积
#             for k in sd.keys():
#                 if 'conv1' in k and sd[k].shape == self.backbone[0].weight.shape:
#                     self.backbone[0].weight.data.copy_(sd[k])
#                     break
#         except:
#             pass
    
#     def feature_vector(self, x):
#         feat = self.backbone(x)
#         feat = self.reduce_vec(feat)
#         return F.adaptive_avg_pool2d(feat, 1).flatten(1)
    
#     def forward(self, x):
#         feat = self.backbone(x)
#         feat = self.reduce_vec(feat)
#         y = self.img_proj(feat)
#         y = F.interpolate(y, size=(self.out_size, self.out_size),
#                          mode="bilinear", align_corners=False)
#         if self.use_in_norm:
#             y = self.img_norm(y)
#         return torch.tanh(y)
    
#     def sync_from_teacher(self, teacher, device, freeze=True):
#         # 保留原来的sync_from_teacher逻辑
#         if isinstance(teacher, nn.DataParallel):
#             teacher = teacher.module
        
#         # 如果教师模型是GoogLeNet
#         if hasattr(teacher, 'conv1') and hasattr(teacher, 'inception3a'):
#             need = ["conv1","maxpool1","conv2","conv3","maxpool2",
#                     "inception3a","inception3b","maxpool3",
#                     "inception4a","inception4b","inception4c",
#                     "inception4d","inception4e","maxpool4",
#                     "inception5a","inception5b"]
            
#             layers = []
#             for name in need:
#                 if hasattr(teacher, name):
#                     layers.append(deepcopy(getattr(teacher, name)))
#                 else:
#                     layers.append(nn.Identity())
            
#             self.backbone = nn.Sequential(*layers)
        
#         # 如果教师模型是ResNet
#         elif hasattr(teacher, 'conv1') and hasattr(teacher, 'layer1'):
#             layers = []
            
#             if hasattr(teacher, 'conv1'):
#                 layers.append(deepcopy(teacher.conv1))
            
#             if hasattr(teacher, 'bn1') and hasattr(teacher, 'relu'):
#                 layers.append(deepcopy(teacher.bn1))
#                 layers.append(deepcopy(teacher.relu))
            
#             if hasattr(teacher, 'maxpool'):
#                 layers.append(deepcopy(teacher.maxpool))
#             else:
#                 layers.append(nn.Identity())
            
#             if hasattr(teacher, 'layer1'):
#                 layers.append(deepcopy(teacher.layer1))
            
#             if hasattr(teacher, 'layer2'):
#                 layers.append(deepcopy(teacher.layer2))
            
#             self.backbone = nn.Sequential(*layers)
        
#         # 调整reduce_vec的输入通道
#         with torch.no_grad():
#             test_input = torch.randn(1, 3, 32, 32).to(device)
#             backbone_output = self.backbone(test_input)
#             actual_channels = backbone_output.shape[1]
            
#             if actual_channels != self.reduce_vec.in_channels:
#                 old_reduce_vec = self.reduce_vec
#                 self.reduce_vec = nn.Conv2d(actual_channels, self.vec_channels, 
#                                           kernel_size=1, bias=False).to(device)
#                 nn.init.kaiming_normal_(self.reduce_vec.weight, mode='fan_out', nonlinearity='relu')
        
#         if freeze:
#             for p in self.backbone.parameters():
#                 p.requires_grad = False
        
#         self.to(device)
#         self.eval()


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class CIFARFeatureExtractor(nn.Module):
    """
    默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
    如需向量特征，可调用 feature_vector(x)。
    """
    def __init__(self, pretrained_path=None,
                 vec_channels=512,     # 中间向量通道数
                 img_channels=3,       # LeNet 期望的输入通道
                 out_size=32,          # LeNet 期望的空间尺寸
                 use_in_norm=True):    # 是否对伪图像做 InstanceNorm 稳定分布
        super().__init__()
        base = models.googlenet(weights=None, aux_logits=False)

        # CIFAR 适配
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool1 = nn.Identity()
        base.aux1 = None
        base.aux2 = None

        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu")

            # ---- 兼容 DataParallel ----
            if any(k.startswith("module.") for k in sd):
                sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

            # ---- 核心：在 load 之前删除所有 fc ----
            for k in list(sd.keys()):
                if k.startswith("fc."):
                    sd.pop(k)

            missing, unexpected = base.load_state_dict(sd, strict=False)
        # base.fc = nn.Linear(base.fc.in_features, 10)
        base.fc = nn.Identity()


        # 主干
        self.backbone = nn.Sequential(
            base.conv1, base.maxpool1,
            base.conv2, base.conv3, base.maxpool2,
            base.inception3a, base.inception3b, base.maxpool3,
            base.inception4a, base.inception4b, base.inception4c,
            base.inception4d, base.inception4e, base.maxpool4,
            base.inception5a, base.inception5b
        )

        # 1024 -> vec_channels（为向量或图像投影做准备）
        self.reduce_vec = nn.Conv2d(1024, vec_channels, kernel_size=1, bias=False)

        # 向“图像状”输出的投影：vec_channels -> 3 通道
        self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
        self.out_size = out_size

        self.use_in_norm = use_in_norm
        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

    def feature_vector(self, x):
        """返回 [B, vec_channels] 的全局向量特征（可做别的用途）"""
        feat = self.backbone(x)              # [B,1024,h,w]
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)  # [B,vec_channels]

    def forward(self, x):
        """
        默认输出 [B,3,32,32] 的“伪图像”，可直接喂给 LeNet。
        不改变你调用处的任何参数或写法。
        """
        feat = self.backbone(x)              # [B,1024,h,w]（h,w一般为1~2）
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        y = self.img_proj(feat)              # [B,3,h,w]
        y = F.interpolate(y, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)  # [B,3,32,32]
        if self.use_in_norm:
            y = self.img_norm(y)             # 稳定分布，便于与原图归一化对齐
        return y
    def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
        """
        用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
        注意：这里是“引用替换”，不是 state_dict 拷贝。
        """
        if isinstance(teacher, nn.DataParallel):
            teacher = teacher.module

        need = [
            "conv1","maxpool1",
            "conv2","conv3","maxpool2",
            "inception3a","inception3b","maxpool3",
            "inception4a","inception4b","inception4c",
            "inception4d","inception4e","maxpool4",
            "inception5a","inception5b"
        ]
        for name in need:
            if not hasattr(teacher, name):
                raise RuntimeError(f"Teacher missing layer: {name}")

        self.backbone = nn.Sequential(
            teacher.conv1, teacher.maxpool1,
            teacher.conv2, teacher.conv3, teacher.maxpool2,
            teacher.inception3a, teacher.inception3b, teacher.maxpool3,
            teacher.inception4a, teacher.inception4b, teacher.inception4c,
            teacher.inception4d, teacher.inception4e, teacher.maxpool4,
            teacher.inception5a, teacher.inception5b
        )
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.to(device).eval()

        
# class CIFARFeatureExtractor(nn.Module):
#     """
#     默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
#     如需向量特征，可调用 feature_vector(x)。
#     """
#     def __init__(self,
#                  vec_channels=512,
#                  img_channels=3,
#                  out_size=32,
#                  use_in_norm=True):
#         super().__init__()

#         # === 1. 官方 ImageNet-1K 预训练 GoogLeNet ===
#         from torchvision.models import GoogLeNet_Weights
#         base = models.googlenet(
#             weights=GoogLeNet_Weights.IMAGENET1K_V1,
#             aux_logits=False
#         )

#         # === 2. CIFAR / ImageNet32 适配 ===
#         base.conv1 = nn.Conv2d(
#             3, 64, kernel_size=3, stride=1, padding=1, bias=False
#         )
#         base.maxpool1 = nn.Identity()
#         base.aux1 = None
#         base.aux2 = None

#         # 去掉分类头，只保留 backbone
#         base.fc = nn.Identity()

#         # === 3. 主干（保持你原来的精细拆解） ===
#         self.backbone = nn.Sequential(
#             base.conv1, base.maxpool1,
#             base.conv2, base.conv3, base.maxpool2,
#             base.inception3a, base.inception3b, base.maxpool3,
#             base.inception4a, base.inception4b, base.inception4c,
#             base.inception4d, base.inception4e, base.maxpool4,
#             base.inception5a, base.inception5b
#         )

#         # 1024 → vec_channels
#         self.reduce_vec = nn.Conv2d(1024, vec_channels, kernel_size=1, bias=False)

#         # vec_channels → 3（伪图像）
#         self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
#         self.out_size = out_size

#         self.use_in_norm = use_in_norm
#         if use_in_norm:
#             self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

#     def feature_vector(self, x):
#         feat = self.backbone(x)
#         feat = self.reduce_vec(feat)
#         return F.adaptive_avg_pool2d(feat, 1).flatten(1)

#     def forward(self, x):
#         feat = self.backbone(x)
#         feat = self.reduce_vec(feat)
#         y = self.img_proj(feat)
#         y = F.interpolate(
#             y, size=(self.out_size, self.out_size),
#             mode="bilinear", align_corners=False
#         )
#         if self.use_in_norm:
#             y = self.img_norm(y)
#         return y

#     def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
#         """
#         用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
#         注意：这里是“引用替换”，不是 state_dict 拷贝。
#         """
#         if isinstance(teacher, nn.DataParallel):
#             teacher = teacher.module

#         need = [
#             "conv1","maxpool1",
#             "conv2","conv3","maxpool2",
#             "inception3a","inception3b","maxpool3",
#             "inception4a","inception4b","inception4c",
#             "inception4d","inception4e","maxpool4",
#             "inception5a","inception5b"
#         ]
#         for name in need:
#             if not hasattr(teacher, name):
#                 raise RuntimeError(f"Teacher missing layer: {name}")

#         self.backbone = nn.Sequential(
#             teacher.conv1, teacher.maxpool1,
#             teacher.conv2, teacher.conv3, teacher.maxpool2,
#             teacher.inception3a, teacher.inception3b, teacher.maxpool3,
#             teacher.inception4a, teacher.inception4b, teacher.inception4c,
#             teacher.inception4d, teacher.inception4e, teacher.maxpool4,
#             teacher.inception5a, teacher.inception5b
#         )
#         if freeze:
#             for p in self.backbone.parameters():
#                 p.requires_grad = False
#         self.to(device).eval()


class MNISTFeatureExtractor(nn.Module):
    """
    默认 forward() 输出 [B,3,32,32] 的“图像状增强数据”，能直接送入 LeNet。
    如需向量特征，可调用 feature_vector(x)。
    """
    def __init__(self, pretrained_path=None,
                 vec_channels=512,     # 中间向量通道数
                 img_channels=1,       # LeNet 期望的输入通道
                 out_size=32,          # LeNet 期望的空间尺寸
                 use_in_norm=True):    # 是否对伪图像做 InstanceNorm 稳定分布
        super().__init__()
        base = models.googlenet(weights=None, aux_logits=False)

        # CIFAR 适配
        base.conv1    = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool1 = nn.Identity()
        base.aux1 = None; base.aux2 = None
        base.fc = nn.Linear(base.fc.in_features, 10)

        if pretrained_path:
            sd = torch.load(pretrained_path, map_location="cpu")

            if any(k.startswith("module.") for k in sd):
                sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            drop_keys = [
                "fc.weight", "fc.bias",
                "aux1.fc2.weight", "aux1.fc2.bias",
                "aux2.fc2.weight", "aux2.fc2.bias",
            ]
            for k in drop_keys:
                sd.pop(k, None)
            base.load_state_dict(sd, strict=False)


        # 主干
        self.backbone = nn.Sequential(
            base.conv1, base.maxpool1,
            base.conv2, base.conv3, base.maxpool2,
            base.inception3a, base.inception3b, base.maxpool3,
            base.inception4a, base.inception4b, base.inception4c,
            base.inception4d, base.inception4e, base.maxpool4,
            base.inception5a, base.inception5b
        )

        # 1024 -> vec_channels（为向量或图像投影做准备）
        self.reduce_vec = nn.Conv2d(1024, vec_channels, kernel_size=1, bias=False)

        # 向“图像状”输出的投影：vec_channels -> 3 通道
        self.img_proj = nn.Conv2d(vec_channels, img_channels, kernel_size=1, bias=True)
        self.out_size = out_size

        self.use_in_norm = use_in_norm
        if use_in_norm:
            self.img_norm = nn.InstanceNorm2d(img_channels, affine=True)

    def feature_vector(self, x):
        """返回 [B, vec_channels] 的全局向量特征（可做别的用途）"""
        feat = self.backbone(x)              # [B,1024,h,w]
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)  # [B,vec_channels]

    def forward(self, x):
        """
        默认输出 [B,3,32,32] 的“伪图像”，可直接喂给 LeNet。
        不改变你调用处的任何参数或写法。
        """
        feat = self.backbone(x)              # [B,1024,h,w]（h,w一般为1~2）
        feat = self.reduce_vec(feat)         # [B,vec_channels,h,w]
        y = self.img_proj(feat)              # [B,3,h,w]
        y = F.interpolate(y, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)  # [B,3,32,32]
        if self.use_in_norm:
            y = self.img_norm(y)             # 稳定分布，便于与原图归一化对齐
        return y

    def sync_from_teacher(self, teacher: nn.Module, device, freeze: bool = True):
        """
        用合并后的 teacher 模型刷新 self.backbone 的各个子模块引用。
        注意：这里是“引用替换”，不是 state_dict 拷贝。
        """
        if isinstance(teacher, nn.DataParallel):
            teacher = teacher.module

        need = [
            "conv1","maxpool1",
            "conv2","conv3","maxpool2",
            "inception3a","inception3b","maxpool3",
            "inception4a","inception4b","inception4c",
            "inception4d","inception4e","maxpool4",
            "inception5a","inception5b"
        ]
        for name in need:
            if not hasattr(teacher, name):
                raise RuntimeError(f"Teacher missing layer: {name}")

        self.backbone = nn.Sequential(
            teacher.conv1, teacher.maxpool1,
            teacher.conv2, teacher.conv3, teacher.maxpool2,
            teacher.inception3a, teacher.inception3b, teacher.maxpool3,
            teacher.inception4a, teacher.inception4b, teacher.inception4c,
            teacher.inception4d, teacher.inception4e, teacher.maxpool4,
            teacher.inception5a, teacher.inception5b
        )
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.to(device).eval()
