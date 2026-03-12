# gan_trainer.py
# Deep Convolutional GAN - Train on your photos and generate similar images
# Requirements: pip install torch torchvision pillow matplotlib tqdm gdown

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np


# ─────────────────────────────────────────────
# ENVIRONMENT DETECTION
# ─────────────────────────────────────────────
def is_colab():
    try:
        import google.colab
        return True
    except ImportError:
        return False


def setup_colab_drive():
    """Download photos from shared Google Drive folder into Colab local storage."""
    # Folder ID extracted from your shared Drive URL:
    # https://drive.google.com/drive/folders/18Qmu8bY2F9fPX5QX4cvm0sXm-lP_Ong7
    DRIVE_FOLDER_ID = "18Qmu8bY2F9fPX5QX4cvm0sXm-lP_Ong7"

    import subprocess
    subprocess.run(["pip", "install", "-q", "gdown"], check=True)
    import gdown

    photos_path = "/content/photos"
    if os.path.exists(photos_path) and len(os.listdir(photos_path)) > 0:
        print(f"Photos already present at {photos_path} ({len(os.listdir(photos_path))} files found)")
    else:
        print("Downloading photos from Google Drive (this only happens once)...")
        gdown.download_folder(
            id=DRIVE_FOLDER_ID,
            output=photos_path,
            quiet=False,
            use_cookies=False
        )
        print(f"✓ Photos downloaded to {photos_path}")

    return photos_path


# ─────────────────────────────────────────────
# DETECT ENVIRONMENT & SET PATHS
# ─────────────────────────────────────────────
IN_COLAB = is_colab()

if IN_COLAB:
    DATA_DIR   = setup_colab_drive()
    OUTPUT_DIR = "/content/gan_output"   # Fast local Colab disk (survives the session)
else:
    DATA_DIR   = "./photos"              # Local machine: put your photos here
    OUTPUT_DIR = "./gan_output"

print(f"\n{'='*45}")
print(f"  Environment : {'Google Colab' if IN_COLAB else 'Local Machine'}")
print(f"  Data dir    : {DATA_DIR}")
print(f"  Output dir  : {OUTPUT_DIR}")
print(f"{'='*45}\n")


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CONFIG = {
    "data_dir":       DATA_DIR,
    "output_dir":     OUTPUT_DIR,
    "image_size":     64,        # Resolution. Use 128 for better quality (slower)
    "batch_size":     8,         # Lower to 4 if you get memory errors
    "num_epochs":     500,       # More = better quality. Try 1000–2000 for great results
    "latent_dim":     100,       # Noise vector size (don't change unless you know why)
    "lr":             0.0002,    # Learning rate
    "beta1":          0.5,       # Adam optimizer beta1
    "save_interval":  50,        # Save sample images every N epochs
    "num_workers":    0 if IN_COLAB else 2,   # Colab is more stable with 0
    "device":         "cuda" if torch.cuda.is_available() else "cpu",
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)
os.makedirs(f"{CONFIG['output_dir']}/samples", exist_ok=True)
os.makedirs(f"{CONFIG['output_dir']}/checkpoints", exist_ok=True)

print(f"Using device: {CONFIG['device']}")
if CONFIG["device"] == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class PhotoDataset(Dataset):
    def __init__(self, data_dir, image_size):
        self.data_dir = data_dir
        self.image_paths = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ]
        print(f"Found {len(self.image_paths)} images in '{data_dir}'")
        assert len(self.image_paths) > 0, f"No images found in {data_dir}"

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # Normalize to [-1, 1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


# ─────────────────────────────────────────────
# GENERATOR
# ─────────────────────────────────────────────
class Generator(nn.Module):
    def __init__(self, latent_dim, image_size):
        super().__init__()
        ngf = 64
        num_blocks = int(np.log2(image_size)) - 3  # e.g. 64px → 3 blocks

        layers = [
            nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]

        current_channels = ngf * 8
        for _ in range(num_blocks):
            next_channels = current_channels // 2
            layers += [
                nn.ConvTranspose2d(current_channels, next_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(next_channels),
                nn.ReLU(True),
            ]
            current_channels = next_channels

        layers += [
            nn.ConvTranspose2d(current_channels, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


# ─────────────────────────────────────────────
# DISCRIMINATOR
# ─────────────────────────────────────────────
class Discriminator(nn.Module):
    def __init__(self, image_size):
        super().__init__()
        ndf = 64
        num_blocks = int(np.log2(image_size)) - 3

        layers = [
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        current_channels = ndf
        for _ in range(num_blocks):
            next_channels = min(current_channels * 2, ndf * 8)
            layers += [
                nn.Conv2d(current_channels, next_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(next_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            current_channels = next_channels

        layers += [
            nn.Conv2d(current_channels, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, img):
        return self.net(img).view(-1)


# ─────────────────────────────────────────────
# WEIGHT INITIALIZATION
# ─────────────────────────────────────────────
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def train():
    device = torch.device(CONFIG["device"])

    dataset = PhotoDataset(CONFIG["data_dir"], CONFIG["image_size"])
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        drop_last=True
    )

    G = Generator(CONFIG["latent_dim"], CONFIG["image_size"]).to(device)
    D = Discriminator(CONFIG["image_size"]).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    print(f"\nGenerator parameters:     {sum(p.numel() for p in G.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters()):,}\n")

    criterion = nn.BCELoss()
    opt_G = optim.Adam(G.parameters(), lr=CONFIG["lr"], betas=(CONFIG["beta1"], 0.999))
    opt_D = optim.Adam(D.parameters(), lr=CONFIG["lr"], betas=(CONFIG["beta1"], 0.999))

    fixed_noise = torch.randn(16, CONFIG["latent_dim"], 1, 1, device=device)
    G_losses, D_losses = [], []

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        epoch_g_loss, epoch_d_loss = 0, 0

        for real_imgs in tqdm(dataloader, desc=f"Epoch {epoch}/{CONFIG['num_epochs']}", leave=False):
            real_imgs = real_imgs.to(device)
            b = real_imgs.size(0)

            real_labels = torch.ones(b, device=device)
            fake_labels = torch.zeros(b, device=device)

            # ── Train Discriminator ──
            D.zero_grad()
            loss_real = criterion(D(real_imgs), real_labels)
            noise = torch.randn(b, CONFIG["latent_dim"], 1, 1, device=device)
            fake_imgs = G(noise)
            loss_fake = criterion(D(fake_imgs.detach()), fake_labels)
            loss_D = loss_real + loss_fake
            loss_D.backward()
            opt_D.step()

            # ── Train Generator ──
            G.zero_grad()
            loss_G = criterion(D(fake_imgs), real_labels)
            loss_G.backward()
            opt_G.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()

        avg_g = epoch_g_loss / len(dataloader)
        avg_d = epoch_d_loss / len(dataloader)
        G_losses.append(avg_g)
        D_losses.append(avg_d)
        print(f"Epoch [{epoch:4d}/{CONFIG['num_epochs']}]  Loss_D: {avg_d:.4f}  Loss_G: {avg_g:.4f}")

        if epoch % CONFIG["save_interval"] == 0 or epoch == 1:
            G.eval()
            with torch.no_grad():
                samples = G(fixed_noise)
            G.train()
            save_image(
                samples,
                f"{CONFIG['output_dir']}/samples/epoch_{epoch:04d}.png",
                normalize=True, nrow=4
            )
            print(f"  ✓ Saved samples → samples/epoch_{epoch:04d}.png")

            torch.save({
                "epoch": epoch,
                "G_state": G.state_dict(),
                "D_state": D.state_dict(),
                "opt_G": opt_G.state_dict(),
                "opt_D": opt_D.state_dict(),
            }, f"{CONFIG['output_dir']}/checkpoints/ckpt_epoch_{epoch:04d}.pt")

    # Loss plot
    plt.figure(figsize=(10, 5))
    plt.plot(G_losses, label="Generator Loss")
    plt.plot(D_losses, label="Discriminator Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("GAN Training Losses"); plt.legend()
    plt.savefig(f"{CONFIG['output_dir']}/training_loss.png")
    plt.close()

    torch.save(G.state_dict(), f"{CONFIG['output_dir']}/generator_final.pt")
    torch.save(D.state_dict(), f"{CONFIG['output_dir']}/discriminator_final.pt")
    print("\n✓ Training complete! Final models and loss plot saved.")

    return G


# ─────────────────────────────────────────────
# GENERATE IMAGES FROM TRAINED MODEL
# ─────────────────────────────────────────────
def generate(num_images=16, checkpoint_path=None):
    """
    Generate new images using a trained generator.

    Usage:
        generate(num_images=16)                          # uses generator_final.pt
        generate(num_images=32, checkpoint_path="...")   # uses a specific checkpoint
    """
    device = torch.device(CONFIG["device"])
    G = Generator(CONFIG["latent_dim"], CONFIG["image_size"]).to(device)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device)
        G.load_state_dict(ckpt["G_state"])
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        G.load_state_dict(torch.load(
            f"{CONFIG['output_dir']}/generator_final.pt", map_location=device
        ))
        print("Loaded final generator weights.")

    G.eval()
    with torch.no_grad():
        noise = torch.randn(num_images, CONFIG["latent_dim"], 1, 1, device=device)
        generated = G(noise)

    out_path = f"{CONFIG['output_dir']}/generated_{num_images}images.png"
    save_image(generated, out_path, normalize=True, nrow=int(num_images ** 0.5))
    print(f"✓ Generated {num_images} images → {out_path}")

    individual_dir = f"{CONFIG['output_dir']}/individual"
    os.makedirs(individual_dir, exist_ok=True)
    for i, img in enumerate(generated):
        save_image(img, f"{individual_dir}/gen_{i+1:03d}.png", normalize=True)
    print(f"✓ Individual images saved → {individual_dir}/")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a GAN on your photos")
    parser.add_argument("--mode", choices=["train", "generate", "both"], default="both",
                        help="train | generate | both (default: both)")
    parser.add_argument("--num_generate", type=int, default=16,
                        help="Number of images to generate (default: 16)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a specific checkpoint for generation")
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        train()

    if args.mode in ("generate", "both"):
        generate(num_images=args.num_generate, checkpoint_path=args.checkpoint)