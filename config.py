import os
from addict import Dict
from pathlib import Path
from dataset import Dataset


class Dataset_Config:
    def __init__(self) -> None:
        super().__init__()
        self.common_config = Dict()
        self.common_config.patch_size = 128
        self.common_config.samples_per_slice = 20

        self.OCT_3mm = Dict()
        self.OCT_3mm.dataset_name = "OCT_3mm"
        self.OCT_3mm.dataset_path = Path("dataset/OCTA500/OCT_3mm")
        self.OCT_3mm.list = {
            "train": list(range(0, 1)),
            "val": list(range(0, 1)),
            "test": list(range(0, 1)),
        }

        self.OCT_6mm = Dict()
        self.OCT_6mm.dataset_name = "OCT_6mm"
        self.OCT_6mm.dataset_path = Path("dataset/OCTA500/OCT_6mm")
        self.OCT_6mm.list = {
            "train": list(range(0, 1)),
            "val": list(range(0, 1)),
            "test": list(range(0, 1)),
        }

        self.OCTID = Dict()
        self.OCTID.dataset_name = "OCTID"
        self.OCTID.dataset_path = Path("dataset/OCTID")
        self.OCTID.list = {
            "train": list(range(0, 1)),
            "val": list(range(0, 1)),
            "test": list(range(0, 1)),
        }

        self.mapping = {
            1: self.OCT_3mm,
            2: self.OCT_6mm,
            3: self.OCTID,
        }

    def get_config(self, dataset_idx):
        d = self.common_config
        d.update(self.mapping[dataset_idx])
        return d


class Runner_Config:
    def __init__(self) -> None:
        super().__init__()
        self.data = Dict()
        self.data.dataset = Dataset
        self.data.config = Dataset_Config()
        self.optim = Dict()
        self.optim.lr = 5e-4
        self.optim.weight_decay = 1e-4
        self.exp = Dict()
        self.exp.script = "exps/scripts/SPD.py"
        # For Runner to determine which function to call, e.g., "train_Teacher" for "train_Teacher" function in Runner
        self.exp.script_func = {  # func: subset
            "train_Teacher": "train",
            "infer_Teacher": "test",
            "train_Student": "train",
            "infer_Student": "test",
        }
        # dataset_idx: 1 for OCT_3mm, 2 for OCT_6mm, 3 for OCTID
        self.exp.dataset_idx = 3
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

        self.exp.save_path = Path("output", str(self.exp.dataset_idx))
        self.exp.split_size = 16  # processing patches in batches to save memory, set to None to process all patches at once
        self.exp.teacher_iters = 100
        self.exp.student_iters = 100
        self.exp.val_freq = 10
