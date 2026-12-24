"""Slice-wise prediction of a whole volume."""
import numpy as np
import torch


@torch.no_grad()
def predict_volume(model, volume, axis, device, batch_size=16, logits=False):
    """Run the 2D model over every slice along axis and return the sigmoid probability volume (or the logits if logits=True)."""
    model.eval()
    slices = np.moveaxis(volume, axis, 0)
    out = np.empty(slices.shape, dtype=np.float32)
    for s in range(0, slices.shape[0], batch_size):
        x = torch.from_numpy(np.ascontiguousarray(slices[s:s + batch_size]))[:, None].to(device)
        y = model(x)[:, 0]
        out[s:s + batch_size] = (y if logits else torch.sigmoid(y)).cpu().numpy()
    return np.moveaxis(out, 0, axis)
