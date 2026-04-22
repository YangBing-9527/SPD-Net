import torch
import random
from tqdm import tqdm
from copy import deepcopy
import torchvision.utils as tvu
from torch.nn import functional as F
from torch.utils.data import DataLoader

from config import Runner_Config
from tools import MS_SSIM, TV_Loss
from model.SPD import SPD_Net

torch.backends.cudnn.benchmark = True


class Spatially_Correlated_Degradation:
    def __init__(self, mlcv):
        self.mlcv = mlcv

    def get_mean_kernel(self, kernel_size, channels, device):
        kernel = torch.full(
            (kernel_size, kernel_size),
            1.0 / (kernel_size * kernel_size),
            dtype=torch.float32,
        )
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(channels, 1, 1, 1).to(device)
        return kernel

    def degradation(self, patch):
        c = patch.shape[1]
        kernel_size = random.choice([3, 5, 7])
        gaussian_noise = torch.randn_like(patch)

        padding = kernel_size // 2
        kernel = self.get_mean_kernel(kernel_size, c, patch.device)
        cor_noise = F.conv2d(gaussian_noise, kernel, padding=padding, groups=c)
        local_mean = F.conv2d(patch, kernel, padding=padding, groups=c)
        noise_std = cor_noise.std(dim=(2, 3), keepdim=True) + 1e-6
        normalized_noise = cor_noise / noise_std

        noise_factor = local_mean * self.mlcv
        simulated_noise = normalized_noise * noise_factor
        simulated_patch = local_mean + simulated_noise

        simulated_patch = torch.clamp(simulated_patch, 0, 1)
        return simulated_patch


class Runner:
    def __init__(self, config):
        self.config = config
        self.datasets_config = config.data.config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proj_dir = config.exp.save_path
        self.model_save_dir = self.proj_dir / "model"
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        self.infer_save_dir = self.proj_dir / "infer"
        self.infer_save_dir.mkdir(parents=True, exist_ok=True)
        self.L1_loss = torch.nn.L1Loss()

    def train_Teacher(self, subset="train"):
        model_save_dir = self.model_save_dir / "Teacher"
        model_save_dir.mkdir(parents=True, exist_ok=True)

        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset = self.config.data.dataset(dataset_config, subset=subset)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=1,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )

        model = SPD_Net(in_ch=1, ps=False).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.optim.lr,
            weight_decay=self.config.optim.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.exp.teacher_iters
        )

        train_loss = 0
        minLoss = float("inf")
        ms_ssim_loss = MS_SSIM(channel=1).to(self.device)
        tv_loss = TV_Loss().to(self.device)

        data_iterator = iter(dataloader)
        SCD = Spatially_Correlated_Degradation(dataset.noise_factor)
        model.train()

        for iteration in tqdm(range(1, self.config.exp.teacher_iters + 1)):

            try:
                patches, *_ = next(data_iterator)
            except StopIteration:
                data_iterator = iter(dataloader)
                patches, *_ = next(data_iterator)

            patches = patches.to(self.device)
            for i in range(patches.shape[1]):  # patches: [b, n_patches, 1, H, W]
                patch = patches[:, i, :, :, :]  # shape: [b, 1, H, W]
                input = SCD.degradation(patch)

                optimizer.zero_grad()
                output = model(input)
                l1_loss = self.L1_loss(output, patch)
                ms_ssim_loss_value = ms_ssim_loss(output, patch)
                loss = l1_loss + ms_ssim_loss_value + tv_loss(output)
                train_loss += loss.item()
                loss.backward()
                optimizer.step()

            scheduler.step()

            if iteration % self.config.exp.val_freq == 0:
                train_loss = 0

                model.eval()
                val_loss = self.validate_Teacher(model)
                if val_loss < minLoss:
                    minLoss = val_loss
                    model_state = model.state_dict()
                    torch.save(model_state, model_save_dir / "minLoss.pth")

                model.train()
        model_state = model.state_dict()
        torch.save(model_state, model_save_dir / "final.pth")

    def validate_Teacher(self, model):
        model.eval()
        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset = self.config.data.dataset(dataset_config, subset="val")
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
            persistent_workers=True,
        )
        losses = 0.0
        total_samples = 0
        SCD = Spatially_Correlated_Degradation(dataset.noise_factor)

        for patches, indices, image_name, image_size in dataloader:
            image_name = image_name[0]
            patches = torch.squeeze(patches, 0).to(self.device)  # [sample_num, 1, H, W]

            if self.config.exp.split_size:
                patches_batches = torch.split(
                    patches, self.config.exp.split_size, dim=0
                )
            else:
                patches_batches = [patches]

            for patch in patches_batches:
                noised_input = SCD.degradation(patch)
                with torch.no_grad():
                    noised_output = model(noised_input)  # shape: [b, 1, H, W]
                l1_loss = self.L1_loss(noised_output, patch)
                loss = l1_loss
                losses += loss.item()
                total_samples += 1

        model.train()
        return losses / (max(1, total_samples))

    def infer_Teacher(self, subset="test"):
        # 设置保存目录
        dataset_idx = str(self.config.exp.dataset_idx)
        save_dir = self.infer_save_dir / "Teacher" / dataset_idx / subset
        save_dir.mkdir(parents=True, exist_ok=True)

        # 加载模型
        model = SPD_Net(in_ch=1, ps=False).to(self.device)
        model_path = self.model_save_dir / "Teacher" / "minLoss.pth"
        model.load_state_dict(torch.load(model_path, weights_only=True), strict=True)
        model.eval()

        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset = self.config.data.dataset(dataset_config, subset=subset)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
        )

        for patches, indices, image_name, image_size in tqdm(dataloader):
            image_name = image_name[0]
            patches = torch.squeeze(patches, 0).to(self.device)  # [sample_num, 1, H, W]

            outputs_list = []

            if self.config.exp.split_size:
                patches_batches = torch.split(
                    patches, self.config.exp.split_size, dim=0
                )
            else:
                patches_batches = [patches]
            for patch in patches_batches:
                patch = patch.to(self.device)  # shape: [b, in_ch, H, W]
                with torch.no_grad():
                    output = model(patch)

                output = output.detach().cpu()
                outputs_list.append(output)

            outputs = torch.cat(outputs_list, dim=0)  # [samples_per_slice, 1, H, W]

            image_size = [image_size[0].item(), image_size[1].item()]
            indices = indices.squeeze(0)
            patches = patches.detach().cpu()  # shape: [samples_per_slice, 1, H, W]
            output_restored = dataset.patch_manager.restore_image(
                outputs, indices, image_size
            )
            tvu.save_image(output_restored, save_dir / image_name, normalize=True)

        print(f"推理完成，结果保存至 {save_dir}")

    def train_Student(self, subset="train"):
        model_save_dir = self.model_save_dir / "Student"
        model_save_dir.mkdir(parents=True, exist_ok=True)

        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset = self.config.data.dataset(dataset_config, subset=subset)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=1,
            pin_memory=True,
            persistent_workers=True,
            drop_last=True,
        )

        model = SPD_Net(in_ch=4, ps=True).to(self.device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.config.optim.lr,
            weight_decay=self.config.optim.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.exp.student_iters
        )

        teacher = SPD_Net(in_ch=1, ps=False).to(self.device)
        teacher_state = torch.load(
            self.model_save_dir / "Teacher" / "minLoss.pth",
            map_location="cpu",
            weights_only=True,
        )
        teacher.load_state_dict(teacher_state, strict=True)
        teacher.eval()

        minLoss = float("inf")
        data_iterator = iter(dataloader)
        model.train()

        for iteration in tqdm(range(1, self.config.exp.student_iters + 1)):

            try:
                patches, *_ = next(data_iterator)
            except StopIteration:
                data_iterator = iter(dataloader)
                patches, *_ = next(data_iterator)

            patches = patches.to(self.device)
            for i in range(patches.shape[1]):  # patches: [b, n_patches, 2, H, W]
                patch = patches[:, i, :, :, :]  # shape: [b, 2, H, W]

                with torch.no_grad():
                    output_teacher = teacher(patch)

                optimizer.zero_grad()
                small_patch = F.pixel_unshuffle(patch, downscale_factor=2)
                output_student = model(small_patch)

                loss = self.L1_loss(output_student, output_teacher)
                loss.backward()
                optimizer.step()

            scheduler.step()

            if iteration % self.config.exp.val_freq == 0:
                val_loss = self.validate_Student(model, teacher)
                if val_loss < minLoss:
                    minLoss = val_loss
                    model_state = model.state_dict()
                    torch.save(model_state, model_save_dir / "minLoss.pth")

        model_state = model.state_dict()
        torch.save(model_state, model_save_dir / "final.pth")

    def validate_Student(self, model, teacher=None):
        model.eval()

        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset = self.config.data.dataset(dataset_config, subset="val")
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
            persistent_workers=True,
        )

        losses = 0.0
        total_samples = 0

        for patches, *_ in dataloader:
            patches = patches.squeeze(0)
            if self.config.exp.split_size:
                patches_batches = torch.split(
                    patches, self.config.exp.split_size, dim=0
                )
            else:
                patches_batches = [patches]

            for patch in patches_batches:
                patch = patch.to(self.device)
                small_patch = F.pixel_unshuffle(patch, downscale_factor=2)

                with torch.no_grad():
                    output_teacher = teacher(patch)
                    output_student = model(small_patch)

                l1_loss = self.L1_loss(output_student, output_teacher)
                losses += l1_loss.item()
                total_samples += 1

        val_loss = losses / max(1, total_samples)
        model.train()

        return val_loss

    def infer_Student(self, subset="test"):
        dir_name = str(self.config.exp.dataset_idx)
        save_dir = self.infer_save_dir / "Student" / dir_name / subset
        save_dir.mkdir(parents=True, exist_ok=True)

        model = SPD_Net(in_ch=4, ps=True).to(self.device)
        state = torch.load(
            self.model_save_dir / "Student" / "minLoss.pth",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state, strict=True)
        model.eval()

        dataset_config = self.datasets_config.get_config(self.config.exp.dataset_idx)
        dataset_config_ = deepcopy(dataset_config)
        patch_size = dataset_config_.patch_size // 2
        dataset_config_.patch_size = patch_size
        dataset = self.config.data.dataset(dataset_config_, subset=subset)
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
        )

        for patches, indices, image_name, image_size in tqdm(dataloader):
            image_name = image_name[0]
            patches = patches.squeeze(0).to(self.device)
            patches = patches.repeat(1, 4, 1, 1)

            outputs_list = []

            if self.config.exp.split_size:
                patches_batches = torch.split(
                    patches, self.config.exp.split_size, dim=0
                )
            else:
                patches_batches = [patches]

            for patch in patches_batches:
                with torch.no_grad():
                    output_2x = model(patch)

                output = F.interpolate(
                    output_2x,
                    scale_factor=0.5,
                    mode="bicubic",
                    align_corners=True,
                )

                output = output.detach().cpu()
                outputs_list.append(output)
            output = torch.cat(outputs_list, dim=0)
            patches = patches.detach().cpu()

            image_size = [image_size[0].item(), image_size[1].item()]
            indices = indices.squeeze(0)
            output_restored = dataset.patch_manager.restore_image(
                output, indices, image_size
            )

            tvu.save_image(output_restored, save_dir / image_name, normalize=True)

        print(f"推理完成，结果保存至 {save_dir}")


if __name__ == "__main__":
    config = Runner_Config()
    runner = Runner(config)

    for func in config.exp.script_func:
        if hasattr(runner, func):
            getattr(runner, func)(config.exp.script_func[func])
        else:
            raise ValueError(f"Invalid script function: {func}")
