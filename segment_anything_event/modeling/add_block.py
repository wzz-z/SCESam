import torch
import pywt
import pywt.data
import numpy as np
import torch.nn as nn
import torch.utils.checkpoint as cp
from functools import partial
from mmcv.ops import MultiScaleDeformableAttention as MSDeformAttn
import math
import torch.nn.functional as F

def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device))
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points

def deform_inputs(x):
    bs, c, h, w = x.shape
    spatial_shapes = torch.as_tensor([(h // 8, w // 8),
                                      (h // 16, w // 16),
                                      (h // 32, w // 32)],
                                     dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 16, w // 16)], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]

    # spatial_shapes = torch.as_tensor([(h // 16, w // 16)], dtype=torch.long, device=x.device)
    
    spatial_shapes = torch.as_tensor([
        (math.ceil(h/8), math.ceil(w/8)),
        (math.ceil(h/16), math.ceil(w/16)),
        (math.ceil(h/32), math.ceil(w/32))
    ], dtype=torch.long, device=x.device)
    level_start_index = torch.cat((spatial_shapes.new_zeros(
        (1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    reference_points = get_reference_points([(h // 8, w // 8),
                                             (h // 16, w // 16),
                                             (h // 32, w // 32)], x.device)
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]

    return deform_inputs1, deform_inputs2

class FourierTransformModule(nn.Module):
    def __init__(self, inner_ratio=1/8):
        super(FourierTransformModule, self).__init__()
        self.inner_ratio = inner_ratio

    def forward(self, x):
        
        B, C, H, W = x.shape
        x_fft = torch.fft.fft2(x)
        x_fft_shifted = torch.fft.fftshift(x_fft, dim=(-2, -1))

        y = torch.arange(H, device=x.device) - H / 2
        x_ = torch.arange(W, device=x.device) - W / 2
        grid_y, grid_x = torch.meshgrid(y, x_)

        dist = torch.sqrt(grid_x**2 + grid_y**2)
        inner_r = min(H, W) * self.inner_ratio

        low_mask = (dist <= inner_r).float()     # [H, W]
        high_mask = 1.0 - low_mask               

        low_mask = low_mask.unsqueeze(0).unsqueeze(0)
        high_mask = high_mask.unsqueeze(0).unsqueeze(0)

        # Split
        low_fft = x_fft_shifted * low_mask
        high_fft = x_fft_shifted * high_mask

        # iFFT
        low_freq = torch.fft.ifft2(torch.fft.ifftshift(low_fft, dim=(-2, -1))).real
        high_freq = torch.fft.ifft2(torch.fft.ifftshift(high_fft, dim=(-2, -1))).real

        return low_freq, high_freq

    

class DWConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size,
                            padding=padding, groups=in_channels, bias=False)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))
    
class GRULite(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.Wx = nn.Linear(input_size, hidden_size)
        self.Wh = nn.Linear(hidden_size, hidden_size)
        self.update = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x):

        B, T, C = x.size()
        h = torch.zeros(B, self.Wh.out_features, device=x.device)
        outputs = []

        for t in range(T):
            u = torch.sigmoid(self.update(torch.cat([x[:, t], h], dim=-1)))
            h_tilde = torch.tanh(self.Wx(x[:, t]) + self.Wh(h))
            h = (1 - u) * h + u * h_tilde
            outputs.append(h.unsqueeze(1))

        return torch.cat(outputs, dim=1), h

class P_Model(nn.Module):
    def __init__(self,
                 input_channels=1,
                 hidden_size=64,
                 kernel_size=3,
                 a_range=(0.5, 1.5),
                 b_range=(-0.5, 0.5),
                 weight_decay_A=0.01,
                 weight_decay_B=0.01,
                 smooth_weight=0.01):

        super().__init__()

        self.a_min, self.a_max = a_range
        self.b_min, self.b_max = b_range
        self.weight_decay_A = weight_decay_A
        self.weight_decay_B = weight_decay_B
        self.smooth_weight = smooth_weight
        self.hidden_size = hidden_size

        self.conv1 = DWConv(input_channels, 16, kernel_size, padding=kernel_size // 2)
        self.conv2 = DWConv(16, 32, kernel_size, padding=kernel_size // 2)
        self.temporal_encoder = GRULite(input_size=32, hidden_size=hidden_size)
        self.residual_projection = nn.Conv2d(32, hidden_size, kernel_size=1, bias=False)
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.map_head = nn.Conv2d(hidden_size, 6, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _apply_constraints(self, A, B):
        A = torch.sigmoid(A) * (self.a_max - self.a_min) + self.a_min
        B = torch.tanh(B) * ((self.b_max - self.b_min) / 2) + ((self.b_max + self.b_min) / 2)
        return A, B

    def regularization_loss(self):
        reg_loss = 0.0
        if hasattr(self, 'current_A') and hasattr(self, 'current_B'):
            A, B = self.current_A, self.current_B

            reg_loss += self.weight_decay_A * torch.mean((A - 1.0) ** 2)
            reg_loss += self.weight_decay_B * torch.mean(B ** 2)

            if A.shape[1] > 1 and self.smooth_weight > 0:
                A_diff = torch.diff(A, dim=1)
                B_diff = torch.diff(B, dim=1)
                reg_loss += self.smooth_weight * (torch.mean(A_diff ** 2) +
                                                  torch.mean(B_diff ** 2))

        return reg_loss

    def forward(self, x):
        """
        x: [B, T, 1, H, W]
        return: output [B, 3, H, W], A [B, 3, H, W], B [B, 3, H, W]
        """
        B, T, C, H, W = x.shape
        if T != 3:
            raise ValueError(f"P_Model expects T=3 temporal bins, got T={T}.")

        x_reshaped = x.reshape(B * T, C, H, W)
        feat = self.conv1(x_reshaped)
        feat = self.conv2(feat)
        feat = feat.reshape(B, T, 32, H, W)

        recurrent_input = feat.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, 32)
        _, hidden = self.temporal_encoder(recurrent_input)
        hidden = self.hidden_norm(hidden)
        hidden = hidden.reshape(B, H, W, self.hidden_size).permute(0, 3, 1, 2)

        residual = self.residual_projection(feat.mean(dim=1))
        maps_raw = self.map_head(hidden + residual)
        A_raw = maps_raw[:, :3]
        B_raw = maps_raw[:, 3:]

        A, B = self._apply_constraints(A_raw, B_raw)
        self.current_A = A.detach()
        self.current_B = B.detach()

        event_input = x.squeeze(2)
        output = A * event_input + B

        return output, A, B
      
    
class SpatialPriorModule(nn.Module):
    def __init__(self, inplanes=64, embed_dim=384, with_cp=False):
        super().__init__()
        self.with_cp = with_cp

        self.stem = nn.Sequential(*[
            nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
            nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inplanes),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        ])
        self.conv2 = nn.Sequential(*[
            nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2 * inplanes),
            nn.ReLU(inplace=True)
        ])
        self.conv3 = nn.Sequential(*[
            nn.Conv2d(2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * inplanes),
            nn.ReLU(inplace=True)
        ])
        self.conv4 = nn.Sequential(*[
            nn.Conv2d(4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * inplanes),
            nn.ReLU(inplace=True)
        ])
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):

        def _inner_forward(x):
            c1 = self.stem(x)
            c2 = self.conv2(c1)
            c3 = self.conv3(c2)
            c4 = self.conv4(c3)
            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)

            bs, dim, _, _ = c1.shape
            # c1 = c1.view(bs, dim, -1).transpose(1, 2)  # 4s
            c2 = c2.view(bs, dim, -1).transpose(1, 2)  # 8s
            c3 = c3.view(bs, dim, -1).transpose(1, 2)  # 16s
            c4 = c4.view(bs, dim, -1).transpose(1, 2)  # 32s

            return c1, c2, c3, c4

        if self.with_cp and x.requires_grad:
            outs = cp.checkpoint(_inner_forward, x)
        else:
            outs = _inner_forward(x)
        return outs
    
    
    
class Injector(nn.Module):
    def __init__(self, dim, num_heads=6, n_points=4, n_levels=1, deform_ratio=1.0,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), init_values=0., with_cp=False, n_storage_tokens=0):
        super().__init__()
        self.with_cp = with_cp
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(embed_dims=dim, num_levels=n_levels, num_heads=num_heads,
                                 num_points=n_points,batch_first=True)
        self.gamma = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        self.n_storage_tokens = n_storage_tokens
    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index):
    
        def _inner_forward(query, feat):

            attn = self.attn(query=self.query_norm(query), reference_points=reference_points,
                             value=self.feat_norm(feat), spatial_shapes=spatial_shapes,
                             level_start_index=level_start_index)
            return query + self.gamma * attn

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)

        return query
