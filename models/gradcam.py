import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """
    Cài đặt Grad-CAM thuần PyTorch sử dụng Forward Hook & Full Backward Hook.
    Trực quan hóa vùng ảnh MRI mà mô hình tập trung khi đưa ra dự đoán Có u / Không u.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._forward_handle = target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output: torch.Tensor):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output: tuple[torch.Tensor, ...]):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._forward_handle.remove()
        self._backward_handle.remove()

    def generate(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> tuple[np.ndarray, int, float]:
        """
        Trả về:
        - cam_resized: mảng 2D giá trị [0, 1] cùng kích thước HxW với input_tensor
        - pred_class: nhãn dự đoán (0 hoặc 1)
        - confidence: xác suất softmax của lớp dự đoán
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)
        pred_class = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_class].item())

        class_idx = pred_class if target_class is None else target_class
        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Không thu được activations/gradients từ target_layer.")

        # Global Average Pooling trên gradient theo chiều không gian (H, W)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        _, _, h, w = input_tensor.shape
        cam_resized = cv2.resize(cam_np.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized, pred_class, confidence


def overlay_gradcam(
    gray_image: np.ndarray, cam: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    """
    Chồng bản đồ nhiệt Grad-CAM lên ảnh MRI gốc (trả về ảnh RGB uint8).
    """
    if gray_image.ndim == 2:
        base_rgb = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = gray_image.copy()

    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
