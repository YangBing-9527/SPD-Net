import torch
from torch.nn import functional as F


class PatchManager:
    def __init__(self, patch_size=256, stride=None):
        self.patch_size = patch_size
        self.padding = patch_size // 4
        self.stride = stride if stride is not None else patch_size - 2 * self.padding
        self.patch_edge_cut = self.padding // 2

    def extract_patches(self, image):
        _, H, W = image.shape
        padded_image = F.pad(image, (self.padding,) * 4, mode="constant", value=0)
        padded_H, padded_W = H + 2 * self.padding, W + 2 * self.padding

        h_steps = (padded_H - self.patch_size + self.stride * 2 - 1) // self.stride
        w_steps = (padded_W - self.patch_size + self.stride * 2 - 1) // self.stride

        patches = []
        indices = []

        for i in range(h_steps):
            for j in range(w_steps):
                h_start = i * self.stride
                w_start = j * self.stride

                if h_start + self.patch_size > padded_H:
                    h_start = padded_H - self.patch_size
                if w_start + self.patch_size > padded_W:
                    w_start = padded_W - self.patch_size

                patch = padded_image[
                    :,
                    h_start : h_start + self.patch_size,
                    w_start : w_start + self.patch_size,
                ]
                patches.append(patch)
                indices.append((h_start, w_start))

        return torch.stack(patches), indices

    def restore_image(self, patches, indices, original_size, scale=1):
        H, W = original_size
        padded_H, padded_W = int((H + 2 * self.padding) * scale), int(
            (W + 2 * self.padding) * scale
        )
        C = patches.shape[1]

        restored = torch.zeros((C, padded_H, padded_W))
        count = torch.zeros((padded_H, padded_W))

        scaled_patch_size = int(self.patch_size * scale)
        scaled_edge_cut = int(self.patch_edge_cut * scale)
        valid_h = scaled_patch_size - 2 * scaled_edge_cut
        valid_w = scaled_patch_size - 2 * scaled_edge_cut

        for patch, (h_start, w_start) in zip(patches, indices):
            h_start = int(h_start * scale)
            w_start = int(w_start * scale)

            valid_patch = patch[
                :, scaled_edge_cut:-scaled_edge_cut, scaled_edge_cut:-scaled_edge_cut
            ]

            h_valid_start = h_start + scaled_edge_cut
            w_valid_start = w_start + scaled_edge_cut
            h_valid_end = h_valid_start + valid_h
            w_valid_end = w_valid_start + valid_w

            restored[
                :, h_valid_start:h_valid_end, w_valid_start:w_valid_end
            ] += valid_patch
            count[h_valid_start:h_valid_end, w_valid_start:w_valid_end] += 1

        count = count.unsqueeze(0).expand_as(restored)
        restored = restored / count

        restored = restored[
            :,
            int(self.padding * scale) : int(-self.padding * scale),
            int(self.padding * scale) : int(-self.padding * scale),
        ]

        return restored


class MS_SSIM(torch.nn.Module):
    def __init__(self, channel=1, weights=None):
        super(MS_SSIM, self).__init__()
        self.channel = channel

        if weights is None:
            self.weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
        else:
            self.weights = torch.tensor(weights)

        self.K1 = 0.01
        self.K2 = 0.03
        self.C1 = self.K1**2
        self.C2 = self.K2**2

        self.kernel_size = 11
        self.sigma = 1.5
        self.gaussian_kernel = self._create_gaussian_kernel()

    def _create_gaussian_kernel(self):
        coords = torch.arange(self.kernel_size, dtype=torch.float32)
        coords -= self.kernel_size // 2

        g = torch.exp(-(coords**2) / (2 * self.sigma**2))
        g /= g.sum()

        kernel = g[:, None] * g[None, :]
        kernel = kernel.expand(self.channel, 1, self.kernel_size, self.kernel_size)

        return kernel

    def _ssim(self, X, Y):
        if self.gaussian_kernel.device != X.device:
            self.gaussian_kernel = self.gaussian_kernel.to(X.device)

        mu_X = F.conv2d(
            X, self.gaussian_kernel, padding=self.kernel_size // 2, groups=self.channel
        )
        mu_Y = F.conv2d(
            Y, self.gaussian_kernel, padding=self.kernel_size // 2, groups=self.channel
        )

        mu_X_sq = mu_X**2
        mu_Y_sq = mu_Y**2
        mu_XY = mu_X * mu_Y

        sigma_X_sq = (
            F.conv2d(
                X**2,
                self.gaussian_kernel,
                padding=self.kernel_size // 2,
                groups=self.channel,
            )
            - mu_X_sq
        )
        sigma_Y_sq = (
            F.conv2d(
                Y**2,
                self.gaussian_kernel,
                padding=self.kernel_size // 2,
                groups=self.channel,
            )
            - mu_Y_sq
        )
        sigma_XY = (
            F.conv2d(
                X * Y,
                self.gaussian_kernel,
                padding=self.kernel_size // 2,
                groups=self.channel,
            )
            - mu_XY
        )

        numerator = (2 * mu_XY + self.C1) * (2 * sigma_XY + self.C2)
        denominator = (mu_X_sq + mu_Y_sq + self.C1) * (
            sigma_X_sq + sigma_Y_sq + self.C2
        )

        ssim_map = numerator / (denominator + 1e-8)

        return ssim_map.mean()

    def _ms_ssim(self, X, Y):
        if self.weights.device != X.device:
            self.weights = self.weights.to(X.device)

        levels = len(self.weights)
        mcs = []

        for i in range(levels):
            if i > 0:
                X = F.avg_pool2d(X, kernel_size=2, stride=2)
                Y = F.avg_pool2d(Y, kernel_size=2, stride=2)

            if X.size(-1) < self.kernel_size or X.size(-2) < self.kernel_size:
                break

            ssim_val = self._ssim(X, Y)

            if i == levels - 1:
                mcs.append(ssim_val)
            else:
                mcs.append(ssim_val)

        ms_ssim = 1.0
        for i, mc in enumerate(mcs):
            if i < len(self.weights):
                ms_ssim *= mc ** self.weights[i]

        return ms_ssim

    def forward(self, X, Y):
        X = torch.clamp(X, 0, 1)
        Y = torch.clamp(Y, 0, 1)

        ms_ssim_val = self._ms_ssim(X, Y)

        return 1.0 - ms_ssim_val


class TV_Loss(torch.nn.Module):
    def __init__(self):
        super(TV_Loss, self).__init__()

    def forward(self, x, weight=None):
        if weight is None:
            h_tv = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
            w_tv = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
        else:
            h_tv = torch.mean(
                torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]) * weight[:, :, :-1, :]
            )
            w_tv = torch.mean(
                torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]) * weight[:, :, :, :-1]
            )
        loss = h_tv + w_tv
        return loss
