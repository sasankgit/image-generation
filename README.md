# AI Image Generator (DCGAN)

This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) using PyTorch to train on a custom dataset of photos and generate similar images.

## Setup

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Add your photos**:
    Place your images (JPG, PNG, WebP, etc.) in a folder named `photos/` in the project root. For best results, use at least 100 images.

## Usage

### Train and Generate
To train the model and then generate images:
```bash
python gan_trainer.py --mode both
```

### Train Only
```bash
python gan_trainer.py --mode train
```

### Generate Only
If you already have a trained model (`gan_output/generator_final.pt`):
```bash
python gan_trainer.py --mode generate --num_generate 16
```

## Configuration
You can edit the `CONFIG` dictionary at the top of `gan_trainer.py` to change:
- `image_size`: Resolution (default 64x64)
- `batch_size`: Number of images per training step
- `num_epochs`: Number of training iterations
- `device`: Automatic detection of CUDA (GPU) or CPU

## Output
Results are saved in the `gan_output/` directory:
- `samples/`: Progress images saved during training.
- `checkpoints/`: Model checkpoints.
- `individual/`: Separately saved generated images.
- `training_loss.png`: A plot of the Generator and Discriminator loss.
