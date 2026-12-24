"""Slice-wise data augmentation. The same geometric transform is applied to the image and the mask."""

import numpy as np
from scipy import ndimage


def flip(img, msk, rng):
    if rng.random() < 0.5:                       # left-right flip
        img, msk = np.fliplr(img), np.fliplr(msk)
    return img, msk


def rotate(img, msk, rng, max_angle=15.0):
    a = rng.uniform(-max_angle, max_angle)
    return (ndimage.rotate(img, a, reshape=False, order=1, mode="constant", cval=0.0),
            ndimage.rotate(msk, a, reshape=False, order=0, mode="constant", cval=0.0))


def scale(img, msk, rng, lo=0.9, hi=1.1):
    s = rng.uniform(lo, hi)
    h, w = img.shape
    zi = ndimage.zoom(img, s, order=1)
    zm = ndimage.zoom(msk, s, order=0)
    zh, zw = zi.shape
    if s < 1.0:                                  # zoom out: pad back to size
        ph, pw = (h - zh) // 2, (w - zw) // 2
        pad = ((ph, h - zh - ph), (pw, w - zw - pw))
        return np.pad(zi, pad), np.pad(zm, pad)
    sh, sw = (zh - h) // 2, (zw - w) // 2         # zoom in: centre crop
    return zi[sh:sh + h, sw:sw + w], zm[sh:sh + h, sw:sw + w]


def brightness_contrast(img, msk, rng, b=0.1, c=(0.75, 1.25)):
    img = img + rng.uniform(-b, b)
    m = img.mean()
    img = rng.uniform(*c) * (img - m) + m
    return np.clip(img, 0.0, 1.0), msk


def gamma(img, msk, rng, g=(0.8, 1.2)):
    return np.clip(np.power(np.clip(img, 0.0, 1.0), rng.uniform(*g)), 0.0, 1.0), msk


def elastic(img, msk, rng, alpha=15.0, sigma=5.0):
    shape = img.shape
    dy = ndimage.gaussian_filter(rng.uniform(-1, 1, shape), sigma, mode="constant") * alpha
    dx = ndimage.gaussian_filter(rng.uniform(-1, 1, shape), sigma, mode="constant") * alpha
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    coords = [np.clip(y + dy, 0, shape[0] - 1), np.clip(x + dx, 0, shape[1] - 1)]
    return (ndimage.map_coordinates(img, coords, order=1, mode="constant", cval=0.0),
            ndimage.map_coordinates(msk, coords, order=0, mode="constant", cval=0.0))


def blur(img, msk, rng, max_sigma=0.2):
    s = rng.uniform(0.0, max_sigma)
    return (ndimage.gaussian_filter(img, s) if s > 0 else img), msk


def noise(img, msk, rng, sd=0.01):
    return np.clip(img + rng.normal(0.0, sd, img.shape), 0.0, 1.0), msk


METHODS = [flip, rotate, scale, brightness_contrast, gamma, elastic, blur, noise]


def augment(img, msk, rng, prob=0.7):
    if rng.random() >= prob:
        return img, msk
    n = int(rng.integers(1, 4))
    for i in rng.choice(len(METHODS), size=n, replace=False):
        img, msk = METHODS[i](img, msk, rng)
    return (np.ascontiguousarray(img, dtype=np.float32),
            np.ascontiguousarray(msk > 0.5, dtype=np.float32))
