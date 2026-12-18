import glob
import os

from PIL import Image
from torch.utils.data import Dataset

IMG_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


class AgriFieldDataset(Dataset):

    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.samples = self._load_image_paths()
        print(f"Found {len(self.samples)} images in {root}")
        if not self.samples:
            raise RuntimeError(f"No images found under {self.root}")

    def _load_image_paths(self):
        files = []
        for ext in IMG_EXTENSIONS:
            files.extend(
                glob.glob(os.path.join(self.root, "**", ext), recursive=True)
            )
        return sorted(files)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image = Image.open(self.samples[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, ()
