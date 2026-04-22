import os
import torch
import random
import numpy as np

from .Vim.vision_mamba import Vim


def seed_torch(seed=2023):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


seed_torch()


class PS_Conv(torch.nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.sr_conv = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, in_ch * 4, kernel_size=3, stride=1, padding=1),
            torch.nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.sr_conv(x)


class VimBlock(torch.nn.Module):
    def __init__(self, dim, dt_rank=32, d_state=32, depth=2, dropout=0.1):
        super().__init__()
        self.vim1 = Vim(
            dim=dim,
            dt_rank=dt_rank,
            dim_inner=dim,
            d_state=d_state,
            patch_size=1,
            channels=dim,
            dropout=dropout,
            depth=depth,
        )
        self.vim2 = Vim(
            dim=dim,
            dt_rank=dt_rank,
            dim_inner=dim,
            d_state=d_state,
            patch_size=1,
            channels=dim,
            dropout=dropout,
            depth=depth,
        )

    def forward(self, x):
        x1 = self.vim1(x)
        x2 = self.vim2(x)
        out = x1 * x2
        return out


class SPD_Net(torch.nn.Module):
    def __init__(self, in_ch=4, ps=False):
        super().__init__()
        self.base_ch = 16
        self.dt_rank = 32
        self.d_state = 32
        self.depth = 2
        self.dropout = 0.1
        self.vim_block_num = 2

        self.conv_in = torch.nn.Conv2d(
            in_ch, self.base_ch, kernel_size=3, stride=1, padding=1
        )

        if ps:
            self.ps_blocks = PS_Conv(self.base_ch)
        else:
            self.ps_blocks = torch.nn.Identity()

        self.vim_blocks = torch.nn.ModuleList(
            [
                VimBlock(
                    self.base_ch, self.dt_rank, self.d_state, self.depth, self.dropout
                )
                for _ in range(self.vim_block_num)
            ]
        )

        self.conv_out = torch.nn.Sequential(
            torch.nn.Conv2d(
                self.base_ch, self.base_ch, kernel_size=3, stride=1, padding=1
            ),
            torch.nn.SiLU(inplace=True),
            torch.nn.Conv2d(self.base_ch, 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        x = self.conv_in(x)
        x = self.ps_blocks(x)

        for block in self.vim_blocks:
            x = block(x)

        x = self.conv_out(x)
        return x
