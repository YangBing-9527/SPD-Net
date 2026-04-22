# SPD-Net

A PyTorch-based OCT image project for patch-level training and full-image inference. This repo includes dataset loading, patch extraction/restoration, and a two-stage Teacher/Student training & inference pipeline.

## Installation

Python 3.10+ is recommended.

1) Install PyTorch

This project depends on `torch/torchvision`. Installation commands differ by CUDA version. It’s recommended to install PyTorch first using the official PyTorch selector (or conda), then install the remaining dependencies.

2) Install remaining dependencies

```bash
pip install -r requirements.txt
```

If you are installing on a headless server and `opencv-python` fails due to missing system libraries (e.g., `libGL.so`), you can replace `opencv-python` with `opencv-python-headless`.

## Data Preparation

The default data root is `dataset/` under the repository root. The expected layout is:

```text
dataset/
	OCTA500/
		OCT_3mm/
			train/ val/ test/
		OCT_6mm/
			train/ val/ test/
	OCTID/
		train/ val/ test/
```

Put single-channel grayscale images under `train/val/test` (the code loads as grayscale and normalizes into [0,1]). File extensions are not restricted (`glob("*")`).

## Usage (Training / Inference)

The entry script is `runner.py`:

```bash
python runner.py
```

By default it runs the following 4 steps in order (following `config.py` -> `script_func`):

1. `train_Teacher("train")`
2. `infer_Teacher("test")`
3. `train_Student("train")`
4. `infer_Student("test")`

### Run only one step

Edit `Runner_Config.exp.script_func` in `config.py` and keep only what you need. For example, to train Teacher only:

```python
self.exp.script_func = {
		"train_Teacher": "train",
}
```

### Common configuration

Adjust these in `config.py` under `Runner_Config` / `Dataset_Config`:

- `exp.dataset_idx`: dataset selection (`1=OCT_3mm`, `2=OCT_6mm`, `3=OCTID`)
- `common_config.patch_size`: patch size (default: 128)
- `common_config.samples_per_slice`: number of randomly sampled patches per image during training (default: 20)
- `exp.split_size`: process patches in smaller batches during inference/validation to save VRAM; set `None` to process all patches at once
- `exp.teacher_iters` / `exp.student_iters`: number of iterations
- `exp.val_freq`: validation frequency
- `optim.lr` / `optim.weight_decay`: optimizer hyperparameters

## Outputs

Output root: `output/{dataset_idx}/` (e.g., `output/3/`).

- Model checkpoints:
	- `output/{dataset_idx}/model/Teacher/minLoss.pth`, `final.pth`
	- `output/{dataset_idx}/model/Student/minLoss.pth`, `final.pth`
- Inference results (saved by subset):
	- Teacher: `output/{dataset_idx}/infer/Teacher/{dataset_idx}/{subset}/`
	- Student: `output/{dataset_idx}/infer/Student/{dataset_idx}/{subset}/`

## Notes / Common Pitfalls

- **GPU selection (important)**:
	- The current code sets the GPU in `config.py` via `os.environ["CUDA_VISIBLE_DEVICES"] = "0"`.
	- However, `runner.py` imports `torch` at the top, and CUDA may be initialized before the env var is set, which can make device masking ineffective.
	- The most reliable way is to set it in the shell before launching:

		```bash
		CUDA_VISIBLE_DEVICES=0 python runner.py
		```

- **The first run can be slow**: `Dataset` computes a noise factor by reading all images with OpenCV during initialization (`_calculate_mlcv`), which can take time on large datasets.

## Code Structure

- `runner.py`: training/validation/inference pipeline (Teacher/Student)
- `dataset.py`: dataset loading + patch sampling/extraction
- `tools.py`: patch manager (extract/restore), MS-SSIM and TV loss
- `model/SPD.py`: `SPD_Net` architecture (includes the Vim module implementation)
