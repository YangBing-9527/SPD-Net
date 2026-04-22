import torch
import random
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from tools import PatchManager


class Dataset(torch.utils.data.IterableDataset):
    def __init__(self, config, subset) -> None:
        super().__init__()
        self.subset = subset
        self.imagePath = sorted(list(config.dataset_path.joinpath(subset).glob("*")))
        if self.subset in ["train", "val", "test"]:
            sample_list = config.get("list", None)[str(subset)]
            self.imagePath = [self.imagePath[i] for i in sample_list]
        elif self.subset == "all":
            self.imagePath = []
            for subdir in ["train", "val", "test"]:
                self.imagePath.extend(
                    sorted(list((config.dataset_path / subdir).glob("*")))
                )
        else:
            raise ValueError(f"Unknown subset: {self.subset}")

        self.patch_size = config.patch_size
        self.patch_manager = PatchManager(patch_size=self.patch_size)
        self.samples_per_slice = config.samples_per_slice
        self.noise_factor = self._calculate_mlcv()

    def _calculate_mlcv(self, kernel_size=5):
        mlcv_values = []
        for idx, img_path in enumerate(self.imagePath):
            image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            image = cv2.normalize(image, None, 0, 1, cv2.NORM_MINMAX)
            mlcv = self._calculate_mlcv_single_image(image, kernel_size=kernel_size)
            mlcv_values.append(mlcv)
        avg_mlcv = np.mean(mlcv_values)
        return avg_mlcv

    def _calculate_mlcv_single_image(self, image_np, kernel_size=5):
        local_mean = cv2.blur(image_np, (kernel_size, kernel_size))
        local_sq_mean = cv2.blur(image_np**2, (kernel_size, kernel_size))
        local_std = np.sqrt(local_sq_mean - local_mean**2 + 1e-8)
        local_cv = local_std / (local_mean + 1e-6)
        mlcv = np.mean(local_cv)
        return mlcv

    def __iter__(self):
        for img_path in self.imagePath:
            image = Image.open(img_path).convert("L")
            image = transforms.ToTensor()(image)

            if image.shape[1] < self.patch_size or image.shape[2] < self.patch_size:
                pad_h = max(0, self.patch_size - image.shape[1])
                pad_w = max(0, self.patch_size - image.shape[2])
                pad_h1 = pad_h // 2
                pad_h2 = pad_h - pad_h1
                pad_w1 = pad_w // 2
                pad_w2 = pad_w - pad_w1
                image = torch.nn.functional.pad(
                    image, (pad_w1, pad_w2, pad_h1, pad_h2), mode="constant", value=0
                )

            if self.subset == "train":
                patches = []
                indices = []
                for _ in range(self.samples_per_slice):
                    h_start = random.randint(0, image.shape[1] - self.patch_size)
                    w_start = random.randint(0, image.shape[2] - self.patch_size)
                    patch = image[
                        :,
                        h_start : h_start + self.patch_size,
                        w_start : w_start + self.patch_size,
                    ]
                    indice = (h_start, w_start)
                    patches.append(patch)
                    indices.append(indice)
                patches = torch.stack(patches)
            else:
                patches, indices = self.patch_manager.extract_patches(image)

            indices = torch.tensor(indices)
            yield patches, indices, img_path.name, image.shape[1:]

    def __len__(self):
        return len(self.imagePath)
