"""Masked-pixel BTR and frame flattening."""

import numpy as np
import torch

from colabbtr.morphology import (
    _opening_frames,
    define_tip,
    differentiable_btr,
    height_scale,
    idilation,
    ierosion,
    cycling_pixel_masks,
    masked_pixel_btr,
    masked_pixel_loss,
    pixel_rmsd,
    random_pixel_masks,
)
from colabbtr.preprocess import flatten_frames


def _scene(nframe=12, size=40, seed=0):
    """Random blobs on a flat substrate, in nm."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    out = []
    for _ in range(nframe):
        z = np.zeros((size, size))
        for _ in range(6):
            cy, cx = rng.uniform(6, size - 6, 2)
            z = np.maximum(z, rng.uniform(3, 6) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rng.uniform(1.0, 2.0) ** 2)))
        out.append(z)
    return torch.tensor(np.stack(out))


def _tip():
    tip = torch.zeros(11, 11, dtype=torch.float64)
    return define_tip(tip, resolution_x=1.0, resolution_y=1.0, probeRadius=2.0, probeAngle=0.3)


def test_opening_frames_matches_single_frame_opening():
    surf = _scene(3)
    tip = _tip()
    tip[3, 7] += 0.5  # not point-symmetric
    ref = torch.stack([idilation(ierosion(s, tip), tip) for s in surf])
    assert torch.allclose(_opening_frames(surf, tip), ref)


def test_masks_have_one_pixel_per_block():
    masks = random_pixel_masks((40, 48), n_masks=5, spacing=8, generator=torch.Generator().manual_seed(1))
    assert masks.shape == (5, 40, 48)
    blocks = masks.view(5, 5, 8, 6, 8).sum(dim=(2, 4))
    assert torch.all(blocks == 1)


def test_cycling_masks_hide_every_pixel_exactly_once():
    masks = cycling_pixel_masks((40, 48), spacing=8)
    assert masks.shape == (64, 40, 48)
    assert torch.all(masks.sum(dim=0) == 1)
    blocks = masks.view(64, 5, 8, 6, 8).sum(dim=(2, 4))
    assert torch.all(blocks == 1)


def test_two_runs_on_the_same_images_give_the_same_tip():
    """The masks are cycled through in a fixed order, so nothing is left to chance."""
    images = _scene(4) + 0.2
    first, loss_first = masked_pixel_btr(images, (7, 7), nepoch=6, is_tqdm=False)
    second, loss_second = masked_pixel_btr(images, (7, 7), nepoch=6, is_tqdm=False)
    assert torch.equal(first, second)
    assert loss_first == loss_second


def test_the_run_stops_itself_before_the_epoch_limit():
    """The stopping rule ends the run and returns the tip from the loss minimum, which lies
    earlier than the last epoch."""
    tip = define_tip(torch.zeros(11, 11, dtype=torch.float64), 1.0, 1.0, 6.0, 0.3)
    clean = torch.stack([idilation(s, tip) for s in _scene(8)])
    noisy = clean + 1.0 * torch.randn(clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(5))
    est, loss = masked_pixel_btr(noisy, tip.shape, nepoch=600, check_every=10, smooth=5,
                                 patience=80, is_tqdm=False)
    assert len(loss) < 600, "the run should have stopped on its own"
    assert len(loss) >= 80
    last, _ = masked_pixel_btr(noisy, tip.shape, nepoch=len(loss), patience=0, is_tqdm=False)
    assert not torch.equal(est, last), "the returned tip is not the one from the last epoch"


def test_masked_pixels_do_not_cap_predictions_on_a_flat_image():
    # A flat image has zero range, but the asymmetric tip still permits a
    # height of 4 at the left edge and 2 in the interior when those pixels
    # are withheld. A fill based on the image range alone caps both at 1.
    image = torch.zeros((1, 5), dtype=torch.float64)
    tip = torch.tensor([[-4., 0., -2.]], dtype=image.dtype, requires_grad=True)
    masks = torch.tensor([[[True, False, False, True, False]]])
    loss = masked_pixel_loss(image, tip, masks)
    assert loss.item() == 1.0  # centered residuals +1 and -1
    loss.backward()
    assert torch.equal(tip.grad, torch.tensor([[-1., 0., 1.]], dtype=image.dtype))


def test_loss_is_smallest_near_the_true_tip_without_noise():
    tip = _tip()
    images = torch.stack([idilation(s, tip) for s in _scene(4)])
    masks = random_pixel_masks(images.shape[1:], 8, 8, torch.Generator().manual_seed(0))
    true = masked_pixel_loss(images[0], tip, masks).item()
    flat = masked_pixel_loss(images[0], torch.zeros_like(tip), masks).item()
    sharp = masked_pixel_loss(images[0], tip * 4.0, masks).item()
    assert true < flat and true < sharp


def test_masked_pixel_btr_beats_unregularized_btr_for_blunt_tip_and_strong_noise():
    """Blunt tip (radius 6 nm) and 1 nm noise: without regularization the original loss fits the
    noise with a tip that is too sharp; the masked-pixel loss does not. (For a much sharper tip
    on these smooth test scenes the original loss can be the more accurate one.)"""
    tip = define_tip(torch.zeros(11, 11, dtype=torch.float64), 1.0, 1.0, 6.0, 0.3)
    clean = torch.stack([idilation(s, tip) for s in _scene(12)])
    noisy = clean + 1.0 * torch.randn(clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(2))
    est_masked, loss = masked_pixel_btr(noisy, tip.shape, nepoch=30, is_tqdm=False)
    est_plain, _ = differentiable_btr(noisy, tip.shape, nepoch=30, weight_decay=0.0, is_tqdm=False)
    assert loss[-1] < loss[0]
    assert est_masked.max().item() == 0.0
    r_masked = pixel_rmsd(est_masked, tip, tip, cutoff=-6.0)
    r_plain = pixel_rmsd(est_plain, tip, tip, cutoff=-6.0)
    print(f"\nmasked {r_masked:.3f}  plain {r_plain:.3f}")
    assert r_masked < 0.7 * r_plain


def test_rectangular_tip_and_scan_mask_run():
    images = _scene(2) + 0.1
    est, _ = masked_pixel_btr(images, (5, 9), nepoch=2, scan_mask=2, is_tqdm=False)
    assert est.shape == (5, 9)


def test_flatten_frames_removes_tilt_and_line_offsets():
    rng = np.random.default_rng(3)
    surf = _scene(3).numpy()
    yy, xx = np.mgrid[0:40, 0:40]
    raw = surf + 0.03 * xx - 0.02 * yy + 5.0 + rng.normal(0, 0.15, (3, 40, 1)) + rng.normal(0, 0.1, surf.shape)
    flat, masks, info = flatten_frames(raw)
    assert abs(info[0]["ax"] - 0.03) < 0.01  # the slope along Y is shared with the line offsets
    assert np.sqrt(np.mean((flat - surf) ** 2)) < 0.2
    assert masks.mean() > 0.5


# ---- the step size is taken from the images, not fixed in nm ------------------------------


def test_height_scale_is_the_median_of_the_frame_maxima():
    images = _scene(nframe=5, size=20, seed=4)
    expected = float(np.median([float(z.max()) for z in images]))
    assert height_scale(images) == expected
    # a single frame given on its own, without a frame axis
    assert height_scale(images[0]) == float(images[0].max())


def test_the_same_experiment_in_another_unit_gives_the_same_tip():
    """Angstrom instead of nm: the images are ten times taller, and so is the tip returned.

    AdamW takes a step of the size given to it whatever the gradient is, so a step size given as
    a fraction of the height of the features makes the whole run scale with the images. It is not
    exact, because the centring has an absolute cutoff and AdamW an absolute epsilon, so the two
    tips are compared to within a few parts in a thousand of the depth of the tip.
    """
    images = _scene(nframe=8, size=32, seed=5)
    nm, _ = masked_pixel_btr(images, (9, 9), nepoch=60, patience=0, is_tqdm=False)
    angstrom, _ = masked_pixel_btr(images * 10.0, (9, 9), nepoch=60, patience=0, is_tqdm=False)
    assert float(nm.min()) < -0.5                       # the run did something
    assert torch.allclose(angstrom, nm * 10.0, atol=0.003 * abs(float(angstrom.min())))


def test_a_step_size_given_by_hand_is_still_used():
    images = _scene(nframe=6, size=24, seed=6)
    slow, _ = masked_pixel_btr(images, (7, 7), lr=1e-4, nepoch=10, patience=0, is_tqdm=False)
    fast, _ = masked_pixel_btr(images, (7, 7), lr=0.1, nepoch=10, patience=0, is_tqdm=False)
    assert abs(float(slow.min())) < abs(float(fast.min()))
