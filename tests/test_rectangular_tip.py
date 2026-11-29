"""Dilation and erosion by a tip that is not square.

A tip wider than it is tall is the natural description of a probe whose second peak sits to
one side, which is what a split tip looks like in an experimental image. The operations are
checked against a plain double loop written from the definition, so the test does not repeat
the implementation, and the opening is checked to still be an opening (it never raises the
image, and applying it twice changes nothing) for even sizes as well, where the centre of the
tip is off by half a pixel.
"""
import numpy as np
import pytest
import torch

from colabbtr.morphology import idilation, ierosion, masked_pixel_btr, define_tip

SIZES = [(3, 3), (1, 7), (7, 1), (5, 15), (15, 5), (4, 8), (8, 4), (2, 3), (3, 2), (14, 14)]


def naive_dilation(surface, tip):
    """(S (+) P)(x) = max_p S(x + p) + P(p), p measured from the centre of the tip."""
    H, W = surface.shape
    kH, kW = tip.shape
    cy, cx = (kH - 1) // 2, (kW - 1) // 2
    out = np.full((H, W), -np.inf)
    for y in range(H):
        for x in range(W):
            for py in range(kH):
                for px in range(kW):
                    sy, sx = y + py - cy, x + px - cx
                    if 0 <= sy < H and 0 <= sx < W:
                        out[y, x] = max(out[y, x], surface[sy, sx] + tip[py, px])
    return out


def naive_erosion(image, tip):
    """(I (-) P)(x) = min_p I(x - p) - P(p), the adjoint of the dilation above."""
    H, W = image.shape
    kH, kW = tip.shape
    cy, cx = (kH - 1) // 2, (kW - 1) // 2
    out = np.full((H, W), np.inf)
    for y in range(H):
        for x in range(W):
            for py in range(kH):
                for px in range(kW):
                    sy, sx = y - (py - cy), x - (px - cx)
                    if 0 <= sy < H and 0 <= sx < W:
                        out[y, x] = min(out[y, x], image[sy, sx] - tip[py, px])
    return out


@pytest.fixture
def case():
    g = torch.Generator().manual_seed(3)

    def make(size):
        surface = torch.rand(11, 13, generator=g, dtype=torch.float64) * 6.0
        tip = -torch.rand(*size, generator=g, dtype=torch.float64) * 4.0
        tip[(size[0] - 1) // 2, (size[1] - 1) // 2] = 0.0
        return surface, tip

    return make


@pytest.mark.parametrize("size", SIZES)
def test_dilation_matches_definition(case, size):
    surface, tip = case(size)
    got = idilation(surface, tip).numpy()
    want = naive_dilation(surface.numpy(), tip.numpy())
    assert np.allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("size", SIZES)
def test_erosion_matches_definition(case, size):
    surface, tip = case(size)
    got = ierosion(surface, tip).numpy()
    want = naive_erosion(surface.numpy(), tip.numpy())
    assert np.allclose(got, want, atol=1e-12)


@pytest.mark.parametrize("size", SIZES)
def test_opening_is_an_opening(case, size):
    """The opening never raises the image and applying it twice changes nothing."""
    image, tip = case(size)
    once = idilation(ierosion(image, tip), tip)
    twice = idilation(ierosion(once, tip), tip)
    assert torch.all(once <= image + 1e-12)
    assert torch.allclose(once, twice, atol=1e-12)


@pytest.mark.parametrize("size", SIZES)
def test_erosion_is_the_adjoint_of_dilation(case, size):
    """erosion(dilation(S)) is never below S: dilating then eroding only fills in."""
    surface, tip = case(size)
    back = ierosion(idilation(surface, tip), tip)
    assert torch.all(back >= surface - 1e-12)


@pytest.mark.parametrize("size", [(5, 15), (4, 8)])
def test_a_tip_that_is_not_contiguous_in_memory(case, size):
    """A tip read from a file written in Fortran order has to work as well."""
    surface, tip = case(size)
    strided = torch.tensor(np.asfortranarray(tip.numpy()))
    assert not strided.is_contiguous()
    assert torch.allclose(idilation(surface, strided), idilation(surface, tip))
    assert torch.allclose(ierosion(surface, strided), ierosion(surface, tip))


def test_masked_pixel_btr_recovers_a_wide_tip():
    """The whole estimation runs with a wide tip and finds the second peak to the right.

    The true tip is a cone with a second peak five pixels to the right of the apex, which
    needs an array wider than it is tall. Images of round bumps are drawn with it, and the
    estimate has to come back with two peaks rather than one broad one.
    """
    tip = define_tip(torch.zeros(9, 21, dtype=torch.float64), 1.0, 1.0, 2.0, 0.5)
    tip[4, 15] = tip[4, 10] - 0.3            # a second peak 5 pixels to the right
    tip = tip - tip.max()
    g = torch.Generator().manual_seed(11)
    bump = define_tip(torch.zeros(5, 5, dtype=torch.float64), 1.0, 1.0, 2.0, 0.6)
    surfaces = []
    for _ in range(20):
        s = torch.zeros(40, 40, dtype=torch.float64)
        for _ in range(6):
            iy, ix = torch.randint(6, 34, (2,), generator=g)
            s[iy, ix] = 4.0 + torch.rand(1, generator=g, dtype=torch.float64).item()
        surfaces.append(idilation(s, bump))
    images = torch.stack([idilation(s, tip) for s in surfaces])
    images = images + 0.05 * torch.randn(images.shape, generator=g, dtype=torch.float64)
    found, loss = masked_pixel_btr(images, (9, 21), spacing=4, is_tqdm=False)
    assert found.shape == (9, 21)
    assert len(loss) > 10
    profile = found.max(dim=0).values
    assert abs(int(profile.argmax()) - 10) <= 2      # the apex stays near the centre
    assert profile[12] < -1.0                        # a valley between the two peaks
    assert profile[13:17].max() > -1.0               # and the second peak beyond it
