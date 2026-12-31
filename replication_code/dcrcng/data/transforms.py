from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def training_transform(image_size: int = 224, *, crop_scale_min: float = 0.6,
                       horizontal_flip_p: float = 0.0, color_jitter: float = 0.3,
                       random_erasing_p: float = 0.0) -> transforms.Compose:
    if not 0 < crop_scale_min <= 1 or not 0 <= horizontal_flip_p <= 1:
        raise ValueError("invalid crop/flip augmentation")
    if not 0 <= color_jitter <= 1 or not 0 <= random_erasing_p <= 1:
        raise ValueError("invalid color/erasing augmentation")
    operations: list[object] = [
        transforms.RandomResizedCrop(image_size, scale=(crop_scale_min, 1.0)),
        transforms.RandomHorizontalFlip(horizontal_flip_p),
        transforms.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if random_erasing_p:
        operations.append(transforms.RandomErasing(p=random_erasing_p, scale=(0.02, 0.20), ratio=(0.3, 3.3), value="random"))
    return transforms.Compose(operations)


def evaluation_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(image_size), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

