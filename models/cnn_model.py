import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeAndExcitationBlock(nn.Module):
    """
    Khối chú ý kênh (Channel Attention / SE-Block):
    Tự động học trọng số cho từng kênh đặc trưng, giúp khuếch đại các đặc trưng
    cấu trúc mô não/khối u và giảm nhiễu nền ảnh MRI.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        squeeze = self.avg_pool(x).view(b, c)
        scale = self.fc(squeeze).view(b, c, 1, 1)
        return x * scale


class ResidualSEBlock(nn.Module):
    """
    Khối tích chập dư (Residual Block) tích hợp SE-Block:
    - Hai lớp Conv2d 3x3 + BatchNorm2d
    - Kết nối tắt (Skip Connection) giúp gradient truyền ổn định khi train từ đầu
    - SE-Block tái hiệu chuẩn tầm quan trọng của từng kênh đặc trưng
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeAndExcitationBlock(out_channels, reduction=8)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class BrainTumorCNN(nn.Module):
    """
    Kiến trúc CNN phân loại ảnh MRI não (Có u / Không u) thiết kế thuần PyTorch từ đầu:
    - Tối ưu nhẹ cho huấn luyện từ đầu (không cần Pretrained) và chạy mượt trên CPU.
    - Giữ độ phân giải không gian 14x14 ở khối Conv cuối (với đầu vào 224x224)
      để bản đồ nhiệt Grad-CAM khoanh vùng khối u sắc nét.
    - Sử dụng Global Average Pooling thay cho Flatten lớn để hạn chế overfitting.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        # Stem: (B, 1, 224, 224) -> (B, 32, 112, 112)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # 4 tầng đặc trưng: giảm kích thước không gian xuống 14x14 (224 / 16 = 14)
        self.stage1 = ResidualSEBlock(32, 32, stride=1)    # (B, 32, 112, 112)
        self.stage2 = ResidualSEBlock(32, 64, stride=2)    # (B, 64, 56, 56)
        self.stage3 = ResidualSEBlock(64, 128, stride=2)   # (B, 128, 28, 28)
        self.stage4 = ResidualSEBlock(128, 256, stride=2)  # (B, 256, 14, 14) -> Target cho Grad-CAM

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)


class PlainCNN(nn.Module):
    """
    Mô hình CNN cơ sở (Baseline chưa cải tiến) dùng cho thí nghiệm Ablation Study:
    Cùng số tầng và số kênh (32 -> 64 -> 128 -> 256) như BrainTumorCNN,
    nhưng KHÔNG có Residual Skip Connection và KHÔNG có SE-Block.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()

        def conv_block(in_c: int, out_c: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = conv_block(32, 32, stride=1)
        self.stage2 = conv_block(32, 64, stride=2)
        self.stage3 = conv_block(64, 128, stride=2)
        self.stage4 = conv_block(128, 256, stride=2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return self.classifier(self.global_pool(x).flatten(1))
