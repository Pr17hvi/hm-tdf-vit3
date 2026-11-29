# @inproceedings{HM-TDF,  
#   title:{Hard Sample Mining-Based Tongue Diagnosis Framework for Fatty Liver Disease Severity Classification Using Kolmogorov-Arnold Network},  
#   link:{https://github.com/MLDMXM2017/HM-TDF}  
# }  

import numpy as np
import torch
import torch.nn as nn
import sys
import os

script_path = os.path.abspath(__file__)
model_path = os.path.dirname(script_path)
sys.path.insert(0, model_path)

from KANLinear import KANLinear as KAN_Linear

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("Warning: timm not installed. Install with: pip install timm")


class MffKan(nn.Module): 
    def __init__(self, num_labels, num_features, drop_rate):
        super().__init__()

        self.num_features = num_features
        self.kan_linears = nn.ModuleList()
        self.use_tinyvit = False

        # =========================
        # Image Encoder
        # =========================
        if TIMM_AVAILABLE:
            try:
                self.IE = timm.create_model('tiny_vit_5m_224', pretrained=True, num_classes=0)

                # Dynamically infer output dimension (FIXED)
                with torch.no_grad():
                    dummy = torch.randn(1, 3, 224, 224)
                    out = self.IE(dummy)
                    self.ie_dim = out.shape[1]

                self.use_tinyvit = True
                print(f"[INFO] Using TinyViT as Image Encoder ({self.ie_dim}-dim output)")

            except Exception as e:
                print(f"Warning: TinyViT failed ({str(e)}). Falling back to ResNet18.")
                try:
                    self.IE = timm.create_model('resnet18', pretrained=True, num_classes=0)
                    self.ie_dim = 512
                    print("[INFO] Using ResNet18 as Image Encoder (512-dim output)")
                except Exception as e2:
                    print(f"Warning: ResNet18 failed ({str(e2)}). Using simple CNN fallback.")
                    self.IE = nn.Sequential(
                        nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                        nn.BatchNorm2d(64),
                        nn.ReLU(inplace=True),
                        nn.AdaptiveAvgPool2d((1, 1)),
                        nn.Flatten()
                    )
                    self.ie_dim = 64
                    print("[INFO] Using simple CNN fallback (64-dim output)")
        else:
            print("Warning: timm not available, using simple CNN fallback")
            self.IE = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten()
            )
            self.ie_dim = 64
            print("[INFO] Using simple CNN fallback (64-dim output)")

        # =========================
        # Projection Layer (REQUIRED by main.py)
        # =========================
        self.ie_proj = nn.Linear(self.ie_dim, 512)

        # =========================
        # Indicator Encoder (KAN)
        # =========================
        self.de_dim = 128

        # NOTE: B-spline bases are zero outside the grid range.  The inputs
        # here are z-scored clinical indicators, so a [-1, 1] grid silently
        # disabled the spline path for a sizeable fraction of samples.  Use a
        # wider initial range and let ``update_kan_grids`` adapt it to the
        # actual data distribution during training.
        self.DE = nn.Sequential(
            KAN_Linear(num_features, 32,
                       grid_size=8, spline_order=3,
                       scale_noise=0.01, scale_base=1, scale_spline=1,
                       base_activation=nn.SiLU,
                       grid_eps=0.02, grid_range=[-4.0, 4.0]),
            nn.BatchNorm1d(32),
            nn.Dropout(drop_rate),
            KAN_Linear(32, 128,
                       grid_size=8, spline_order=3,
                       scale_noise=0.01, scale_base=1, scale_spline=1,
                       base_activation=nn.SiLU,
                       grid_eps=0.02, grid_range=[-4.0, 4.0])
        )

        # =========================
        # Classifier (CNN-based)
        # =========================
        self.fused_dim = 512 + self.de_dim  # 640

        self.classifier = nn.Sequential(
            nn.Unflatten(1, (1, self.fused_dim)),
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(64),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, num_labels)
        )

        # =========================
        # Collect KAN layers
        # =========================
        for module in self.DE.modules():
            if isinstance(module, KAN_Linear):
                self.kan_linears.append(module)

    def forward(self, X, f_p, debug=False):
        # Image features
        f_i = self.IE(X)

        if debug:
            print(f"[DEBUG] After IE: {f_i.shape}")

        # Projection
        f_i = self.ie_proj(f_i)

        if debug:
            print(f"[DEBUG] After ie_proj: {f_i.shape}")

        # Indicator features
        f_p = self.DE(f_p)

        if debug:
            print(f"[DEBUG] After DE: {f_p.shape}")

        # Concatenate
        f_f = torch.cat((f_i, f_p), dim=1)

        if debug:
            print(f"[DEBUG] After concat: {f_f.shape}")

        # Classifier
        logits = self.classifier(f_f)

        if debug:
            print(f"[DEBUG] Output: {logits.shape}")

        return logits

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.kan_linears
        )

    def update_kan_grids(self, f_p, max_samples=1024):
        """Adapt the KAN spline grids to the indicator-feature distribution.

        The B-spline bases of ``KANLinear`` are zero outside the grid range,
        so a fixed range can silently disable the spline path for samples with
        large (e.g. z-scored) feature values.  ``KANLinear.update_grid``
        re-fits the grid to the observed data while preserving the current
        function, which keeps the spline path active for the full
        distribution.

        Args:
            f_p: Indicator features of shape (N, num_features).
            max_samples: Maximum number of samples used to estimate the grid.
        """
        if len(self.kan_linears) == 0 or f_p.size(0) == 0:
            return

        device = next(self.parameters()).device
        f_p = f_p.detach().to(device)

        if f_p.size(0) > max_samples:
            idx = torch.randperm(f_p.size(0), device=device)[:max_samples]
            f_p = f_p[idx]

        was_training = self.training
        self.eval()

        # Capture the input of every KAN layer (the second layer receives the
        # BatchNorm + Dropout output, not the raw indicators).
        captured = {}
        hooks = []
        try:
            for i, layer in enumerate(self.kan_linears):
                def _capture(module, inputs, idx=i):
                    captured[idx] = inputs[0].detach()
                hooks.append(layer.register_forward_pre_hook(_capture))

            with torch.no_grad():
                self.DE(f_p)
        finally:
            for hook in hooks:
                hook.remove()
            if was_training:
                self.train()

        for i, layer in enumerate(self.kan_linears):
            if i in captured:
                try:
                    layer.update_grid(captured[i])
                except Exception as exc:  # never let grid adaptation kill training
                    print(f"[WARN] KAN grid update failed for layer {i}: {exc}")

    def unfreeze_ie_layers(self, unfreeze_ratio=0.5):
        if not TIMM_AVAILABLE:
            print("[WARNING] Cannot unfreeze layers (timm not available)")
            return

        ie_params = list(self.IE.named_parameters())
        total_layers = len(ie_params)
        unfreeze_count = max(1, int(total_layers * unfreeze_ratio))

        for i, (name, param) in enumerate(ie_params):
            if i >= (total_layers - unfreeze_count):
                param.requires_grad = True
            else:
                param.requires_grad = False

        encoder_name = "TinyViT" if self.use_tinyvit else "Fallback Encoder"
        print(f"[INFO] Unfroze {unfreeze_count}/{total_layers} {encoder_name} layers")


# =========================
# Factory function
# =========================
def get_net(num_features, num_labels, drop_rate):
    return MffKan(num_labels, num_features, drop_rate)