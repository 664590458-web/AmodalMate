"""Observable inputs matching OnlineRandomSynthesisDataset's image/mask encoding."""
from typing import Dict, Tuple

import numpy as np
from PIL import Image

EDIT_GRAY = 128


def binary_mask(mask: Image.Image) -> Image.Image:
    return Image.fromarray((np.asarray(mask.convert("L")) >= 128).astype(np.uint8) * 255)


def prepare_inpaint_inputs(
    target_cutout: Image.Image,
    target_mask: Image.Image,
    edit_mask: Image.Image,
) -> Dict[str, Image.Image]:
    """The caller supplies a white-background cutout in the final canvas coordinates.

    Preserve its antialiased RGB fringe, as the training loader does. Complete
    object RGB/full_mask are training-only supervision and are not manufactured.
    """
    if target_cutout.size != target_mask.size or target_mask.size != edit_mask.size:
        raise ValueError("Cutout, target mask and edit mask must share a canvas")
    edit = np.asarray(binary_mask(edit_mask)) > 0
    visible = (np.asarray(binary_mask(target_mask)) > 0) & ~edit
    visible_rgb = np.array(target_cutout.convert("RGB"))
    visible_rgb[edit] = 255
    edit_rgb = np.array(target_cutout.convert("RGB"))
    edit_rgb[edit] = EDIT_GRAY
    return {
        "visible_image": Image.fromarray(visible_rgb),
        "edit_image": Image.fromarray(edit_rgb),
        "edit_mask": Image.fromarray(edit.astype(np.uint8) * 255),
        "visible_object_mask": Image.fromarray(visible.astype(np.uint8) * 255),
    }


def resize_inpaint_inputs(
    image: Image.Image, mask: Image.Image, size: Tuple[int, int]
) -> Tuple[Image.Image, Image.Image]:
    """Resize geometry together, retaining binary masks and exact gray edit pixels."""
    if image.size != mask.size:
        raise ValueError("Image and edit mask must share a canvas")
    mask = binary_mask(mask)
    rgb = image.convert("RGB")
    resized_mask = mask.resize(size, Image.Resampling.NEAREST)
    edit = np.asarray(mask) > 0
    if not edit.any():
        return rgb.resize(size, Image.Resampling.LANCZOS), resized_mask
    if edit.all():
        return Image.new("RGB", size, (EDIT_GRAY,) * 3), resized_mask

    # Resample only known pixels. Normalizing the filtered RGB by the filtered
    # known-pixel weight prevents white/gray placeholders leaking outside mask.
    known = (~edit).astype(np.float32)
    values = np.asarray(rgb, dtype=np.float32)
    def resample(array, method=Image.Resampling.LANCZOS):
        return np.asarray(Image.fromarray(array).resize(size, method))

    weights = resample(known)
    numerator = np.stack([resample(values[:, :, c] * known) for c in range(3)], axis=2)
    # LANCZOS has negative lobes. Fall back to positive bilinear weights where
    # its support is too small for stable normalization (usually deep in edit).
    unstable = weights <= 1e-5
    if unstable.any():
        linear_weights = resample(known, Image.Resampling.BILINEAR)
        linear_rgb = np.stack([resample(values[:, :, c] * known, Image.Resampling.BILINEAR) for c in range(3)], axis=2)
        weights = np.where(unstable, linear_weights, weights)
        numerator[unstable] = linear_rgb[unstable]
    fallback = np.asarray(rgb.resize(size, Image.Resampling.NEAREST), dtype=np.float32).copy()
    result = np.divide(numerator, weights[:, :, None], out=fallback, where=weights[:, :, None] > 1e-5)
    result = np.clip(np.rint(result), 0, 255).astype(np.uint8)
    result[np.asarray(resized_mask) > 0] = EDIT_GRAY
    return Image.fromarray(result), resized_mask
