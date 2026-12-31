from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.datasets import CIFAR10


SIZES = {"cifar10": 32, "nuswide": 64}
ASSETS = Path(__file__).with_name("assets")


class ImageTransform:
    def __init__(self, dataset, training=False, *, bgr=True):
        self.size = size = SIZES[dataset]
        self.mean = np.fromfile(ASSETS / f"{dataset}_mean.f32", dtype="<f4").reshape(3, size, size)
        self.training = training
        self.bgr = bgr

    def __call__(self, image):
        image = image.convert("RGB")
        if image.size != (self.size, self.size):
            image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        # OpenCV image manifests were BGR; the CIFAR binary converter kept
        # the original RGB plane order. Both paths use pixel values on 0–255.
        pixels = np.asarray(image, dtype=np.float32)
        if self.bgr:
            pixels = pixels[:, :, ::-1]
        pixels = pixels.transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(pixels - self.mean))
        return x.flip(-1) if self.training and torch.rand(()).item() < 0.5 else x


class ImageList(Dataset):
    def __init__(self, root, manifest, dataset, training=False):
        self.root = Path(root)
        self.transform = ImageTransform(dataset, training)
        self.paths, targets = [], []
        width = 1 if dataset == "cifar10" else 21
        for line_no, line in enumerate(Path(manifest).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.rsplit(maxsplit=width)
            try:
                if len(fields) != width + 1:
                    raise ValueError
                values = list(map(int, fields[1:]))
                if width == 1 and not 0 <= values[0] < 10:
                    raise ValueError
                if width > 1 and any(value not in (0, 1) for value in values):
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"{manifest}:{line_no}: expected a path and {width} valid labels") from error
            self.paths.append(fields[0])
            targets.append(values[0] if width == 1 else values)
        if not targets:
            raise ValueError(f"empty image list: {manifest}")
        self.targets = torch.tensor(targets)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            return self.transform(image), self.targets[index]


def load_dataset(dataset, root, manifest=None, *, split="test", training=False, download=False):
    if manifest:
        return ImageList(root, manifest, dataset, training)
    if dataset == "nuswide":
        raise ValueError("NUS-WIDE needs an image list (--list or --train-list)")
    return CIFAR10(root, train=split == "train", download=download,
                   transform=ImageTransform(dataset, training, bgr=False))


class BalancedBatchSampler(Sampler):
    """Sample distinct classes, then distinct examples from each selected class."""

    def __init__(self, labels, batch_size, classes, seed):
        self.groups = {}
        for index, label in enumerate(labels):
            self.groups.setdefault(int(label), []).append(index)
        if not 2 <= classes <= len(self.groups) or batch_size % classes:
            raise ValueError("balance classes must divide batch size and be between 2 and the class count")
        self.classes = classes
        self.per_class = batch_size // classes
        if self.per_class < 2 or any(len(g) < self.per_class for g in self.groups.values()):
            raise ValueError("balanced batches need at least two available images per sampled class")
        self.batches = len(labels) // batch_size
        self.rng = random.Random(seed)

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            chosen = self.rng.sample(list(self.groups), self.classes)
            yield [idx for cls in chosen for idx in self.rng.sample(self.groups[cls], self.per_class)]
