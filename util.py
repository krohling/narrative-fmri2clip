from PIL import Image
import torch

def to_pil(img_obj):
    if img_obj is None:
        return None
    if isinstance(img_obj, Image.Image):
        return img_obj
    if isinstance(img_obj, torch.Tensor):
        # Expect (C,H,W) or (1,C,H,W) or (B,C,H,W)
        t = img_obj.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3:
            t = t.clamp(0, 1)
            arr = (t.numpy() * 255).astype("uint8")
            arr = arr.transpose(1, 2, 0)
            return Image.fromarray(arr)
    try:
        import numpy as _np
        arr = _np.array(img_obj)
        if arr.dtype != _np.uint8:
            arr = (_np.clip(arr, 0, 1) * 255).astype("uint8")
        if arr.ndim == 3:
            return Image.fromarray(arr)
    except Exception:
        pass
    return None