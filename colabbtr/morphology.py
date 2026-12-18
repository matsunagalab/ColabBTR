import numpy as np
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch.optim as optim
from tqdm.auto import tqdm

def compute_xc_yc(tip):
    """
    Compute the center position of the tip
        Input: tip (tensor of size (tip_height, tip_width))
        Output: xc, yc (int)
    """
    tip_xsiz, tip_ysiz = tip.size()
    xc = round((tip_xsiz - 1) / 2)
    yc = round((tip_ysiz - 1) / 2)
    return xc, yc

# ref: https://github.com/lc82111/pytorch_morphological_dilation2d_erosion2d/blob/master/morphology.py
@torch.jit.script
def fixed_padding(inputs, kernel_size, dilation, pad_value: float = 0.0):
    kernel_size_effective = kernel_size + (kernel_size - 1) * (dilation - 1)
    pad_total = kernel_size_effective - 1
    pad_beg:int = int(pad_total // 2)
    pad_end:int = int(pad_total - pad_beg)
    padded_inputs = F.pad(inputs, (pad_beg, pad_end, pad_beg, pad_end), value=pad_value)
    return padded_inputs

# ref: https://github.com/lc82111/pytorch_morphological_dilation2d_erosion2d/blob/master/morphology.py
@torch.jit.script
def idilation(image, tip):
    """
    Compute the dilation of surface by tip
        Input: surface (tensor of size (surface_height, surface_width)
               tip (tensor of size (tip_height, tip_width); it need not be square
        Output: r (tensor of size (image_height, image_width)
                where image_heigh is equal to surface_height
                      image_width is equal to surface_width
    """
    H, W = image.shape
    kH, kW = tip.shape
    x = image.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    # The centre of the tip sits at ((kH - 1) // 2, (kW - 1) // 2), so that much padding goes
    # before the image and the rest after it. For a square tip this is what fixed_padding did.
    pad_top:int = int((kH - 1) // 2)
    pad_left:int = int((kW - 1) // 2)
    x = F.pad(x, (pad_left, kW - 1 - pad_left, pad_top, kH - 1 - pad_top), value=float('-inf'))
    x = F.unfold(x, (kH, kW), dilation=1, padding=0, stride=1)  # (B, Cin*kH*kW, L), where L is the numbers of patches
    x = x.unsqueeze(1) # (B, 1, Cin*kH*kW, L)
    L = x.size(-1)

    weight = tip.reshape(1, -1) # (Cout, Cin*kH*kW)
    weight = weight.unsqueeze(0).unsqueeze(-1)  # (1, Cout, Cin*kH*kW, 1)
    x = weight + x # (B, Cout, Cin*kH*kW, L)
    x, _ = torch.max(x, dim=2, keepdim=False) # (B, Cout, L)
    x = x.view(-1, 1, H, W)  # (B, Cout, H, W)
    return x.squeeze(0).squeeze(0)

# ref: https://github.com/lc82111/pytorch_morphological_dilation2d_erosion2d/blob/master/morphology.py
@torch.jit.script
def ierosion(surface, tip):
    """
    Compute the erosion of image by tip
        Input: image (tensor of size (image_height, image_width)
               tip (tensor of size (tip_height, tip_width); it need not be square
        Output: r (tensor of size (image_height, image_width)
    """
    kH, kW = tip.shape
    H, W = surface.shape
    x = surface.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    # Erosion is the adjoint of idilation: r(x) = min_p image(x - p) - tip(p).
    # The patch therefore runs in the opposite direction to idilation, i.e. the tip is
    # point-reflected (and the padding is mirrored, which matters for even kernel sizes).
    # Without the reflection, idilation(ierosion(image, tip), tip) is a true opening
    # only for point-symmetric tips.
    pad_top:int = int(kH - 1 - (kH - 1) // 2)
    pad_left:int = int(kW - 1 - (kW - 1) // 2)
    x = F.pad(x, (pad_left, kW - 1 - pad_left, pad_top, kH - 1 - pad_top), value=float('inf'))
    x = F.unfold(x, (kH, kW), dilation=1, padding=0, stride=1)  # (B, Cin*kH*kW, L), where L is the numbers of patches
    x = x.unsqueeze(1) # (B, 1, Cin*kH*kW, L)
    L = x.size(-1)

    weight = torch.flip(tip, [0, 1]).reshape(1, -1) # (Cout, Cin*kH*kW)
    weight = weight.unsqueeze(0).unsqueeze(-1)  # (1, Cout, Cin*kH*kW, 1)
    x = weight - x # (B, Cout, Cin*kH*kW, L)
    x, _ = torch.max(x, dim=2, keepdim=False) # (B, Cout, L)
    x = -1 * x
    x = x.view(-1, 1, H, W)  # (B, Cout, H, W)
    return x.squeeze(0).squeeze(0)

def idilation_old(surface, tip):
    """
    Compute the dilation of surface by tip
        Input: surface (tensor of size (surface_height, surface_width)
               tip (tensor of size (tip_height, tip_width)
        Output: r (tensor of size (image_height, image_width)
                where image_heigh is equal to surface_height
                      image_width is equal to surface_width
    """
    xc, yc = compute_xc_yc(tip)
    tip_xsiz, tip_ysiz = tip.size()

    r = torch.full_like(surface, -float('inf'))
    for px in range(-xc, tip_xsiz - xc):
        for py in range(-yc, tip_ysiz - yc):
            temp = torch.roll(surface, shifts=(-px, -py), dims=(0, 1))
            temp = temp + tip[xc + px, yc + py]
            r = torch.maximum(r, temp)
    return r

def ierosion_old(image, tip):
    """
    Compute the erosion of image by tip
        Input: image (tensor of size (image_height, image_width)
               tip (tensor of size (tip_height, tip_width)
        Output: r (tensor of size (image_height, image_width)
    """
    xc, yc = compute_xc_yc(tip)
    tip_xsiz, tip_ysiz = tip.size()

    r = torch.full_like(image, float('inf'))
    for px in range(-xc, tip_xsiz - xc):
        for py in range(-yc, tip_ysiz - yc):
            temp = torch.roll(image, shifts=(px, py), dims=(0, 1))
            temp = temp - tip[xc + px, yc + py]
            r = torch.minimum(r, temp)
    return r

def translate_tip_mean(P, cutoff=10**(-8)):
    """
    Translate the tip to the center of mass
        Input: P (tensor of size (tip_height, tip_width))
        Output: P_new (tensor of size (tip_height, tip_width)
    """
    tip_xsiz, tip_ysiz = P.size()
    xc, yc = compute_xc_yc(P)

    #p_max = torch.min(P)
    #P = P - p_max

    p_min = torch.min(P)
    weight = P - p_min

    id = weight < cutoff
    weight[id] = 0.0

    if torch.all(weight < 10**(-10)):
        weight.fill_(1.0)

    ix = torch.ones(tip_xsiz, tip_ysiz, dtype=P.dtype, device=P.device)
    iy = torch.ones(tip_xsiz, tip_ysiz, dtype=P.dtype, device=P.device)
    ix = torch.cumsum(ix, dim=0) - 1.0
    iy = torch.cumsum(iy, dim=1) - 1.0
    com_x = torch.sum(ix * weight / torch.sum(weight))
    com_y = torch.sum(iy * weight / torch.sum(weight))
    id_x = round(com_x.item())
    id_y = round(com_y.item())

    pxmin = max(- xc, - id_x)
    pymin = max(- yc, - id_y)
    pxmax = min(tip_xsiz - xc, tip_xsiz - id_x)
    pymax = min(tip_ysiz - yc, tip_ysiz - id_y)

    P_new = torch.full_like(P, p_min.item())
    P_new[(xc + pxmin):(xc + pxmax), (yc + pymin):(yc + pymax)] = P[(id_x + pxmin):(id_x + pxmax), (id_y + pymin):(id_y + pymax)]

    return P_new

def differentiable_btr(images, tip_size, nepoch=100, lr=0.1, weight_decay=0.0, is_tqdm=True):
    """
    Reconstruct tip shape from given AFM images by differentiable blind tip reconstruction (BTR)
        Input: images (tensor of size (nframe, image_height, image_width)
               tip_size (2d tuple)
               nepoch (int)
               lr (float) for AdamW
               weight_decay (float) for AdamW
        Output: tip_estimate (tensor of tip_size), loss_train (list)
    """
    # Initialize tip with zeros (match input dtype for MPS compatibility)
    device = images.device
    dtype = images.dtype
    tip = torch.zeros(tip_size, dtype=dtype, requires_grad=True, device=device)

    # Optimization settings
    optimizer = optim.AdamW([tip], lr=lr, weight_decay=weight_decay)

    loss_train = []
    for _ in tqdm(range(nepoch), disable=not is_tqdm):
        loss_tmp = 0.0
        for iframe in range(images.shape[0]):
            optimizer.zero_grad()
            image_reconstructed = idilation(ierosion(images[iframe, :, :], tip), tip)
            loss = torch.mean((image_reconstructed - images[iframe, :, :])**2)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                tip.data = torch.clamp(tip, max=0.0)
                tip.data = translate_tip_mean(tip)
            image_reconstructed = idilation(ierosion(images[iframe, :, :], tip), tip)
            loss = torch.mean((image_reconstructed - images[iframe, :, :])**2)
            loss_tmp += loss.item()
        #if epoch % 1 == 0:
        #    print(f"Epoch: {epoch}, Loss: {loss_tmp}")
        loss_train.append(loss_tmp)

    tip_estimate = tip.detach()
    return tip_estimate, loss_train

def _unfold_frames(x, kh, kw, top, left, pad_value):
    """Patches of a stack of frames (K, H, W) for a kh x kw tip -> (K, kh*kw, H*W)."""
    _, h, w = x.shape
    x = F.pad(x[:, None], (left, kw - 1 - left, top, kh - 1 - top), value=pad_value)
    return F.unfold(x, (kh, kw)), h, w


def _opening_frames(images, tip):
    """Opening of a stack of frames (K, H, W) by one tip. The tip may be rectangular."""
    kh, kw = tip.shape
    cols, h, w = _unfold_frames(images, kh, kw, kh - 1 - (kh - 1) // 2, kw - 1 - (kw - 1) // 2, float("inf"))
    eroded = (cols - torch.flip(tip, (0, 1)).reshape(1, -1, 1)).min(dim=1).values.view(-1, h, w)
    cols, h, w = _unfold_frames(eroded, kh, kw, (kh - 1) // 2, (kw - 1) // 2, float("-inf"))
    return (cols + tip.reshape(1, -1, 1)).max(dim=1).values.view(-1, h, w)


def random_pixel_masks(shape, n_masks=8, spacing=8, generator=None):
    """
    Masks for the masked-pixel loss: one pixel per spacing x spacing block, at a random position
        Input: shape (image_height, image_width)
               n_masks (int) number of masks
               spacing (int) block size in pixels
               generator (torch.Generator on the CPU)
        Output: masks (bool tensor of size (n_masks, image_height, image_width))
    """
    h, w = shape
    ys = torch.arange(0, h, spacing)
    xs = torch.arange(0, w, spacing)
    oy = torch.randint(0, spacing, (n_masks, len(ys), len(xs)), generator=generator)
    ox = torch.randint(0, spacing, (n_masks, len(ys), len(xs)), generator=generator)
    y = (ys[None, :, None] + oy).clamp(max=h - 1)
    x = (xs[None, None, :] + ox).clamp(max=w - 1)
    masks = torch.zeros(n_masks, h, w, dtype=torch.bool)
    masks[torch.arange(n_masks)[:, None, None].expand_as(y), y, x] = True
    return masks


def cycling_pixel_masks(shape, spacing=8):
    """
    All the ways of hiding one pixel per spacing x spacing block, in a fixed order

    There are spacing * spacing of them, and together they make every pixel of the image a
    hidden pixel exactly once. Cycling through them in order instead of drawing masks at
    random makes a reconstruction depend on its input alone.

        Input: shape (image_height, image_width)
               spacing (int) block size in pixels
        Output: masks (bool tensor of size (spacing * spacing, image_height, image_width))
    """
    h, w = shape
    masks = torch.zeros(spacing * spacing, h, w, dtype=torch.bool)
    for a in range(spacing):
        for b in range(spacing):
            masks[a * spacing + b, a::spacing, b::spacing] = True
    return masks


def masked_pixel_loss(image, tip, masks, scan_mask=0):
    """
    Masked-pixel loss of one AFM image for a given tip

    The pixels selected by each mask are hidden by setting them to a very high value, so that
    the erosion (a minimum) ignores them. The opening then returns, at a hidden pixel, the
    height that the tip-shaped envelope of the surrounding pixels reaches there. This is
    compared with the measured value at the hidden pixels only. Because the noise of a hidden
    pixel never enters its own prediction, a wide tip cannot fit the noise, and no
    regularization (weight decay) is needed. The mean difference is subtracted before
    squaring, since the opening of a noisy image lies systematically below the image.

        Input: image (tensor of size (image_height, image_width))
               tip (nonpositive tensor of size (tip_height, tip_width))
               masks (bool tensor of size (n_masks, image_height, image_width)).
                   Each tip footprint must retain at least one unmasked pixel.
               scan_mask (int) also hide this many pixels on each side of a masked pixel along
                   the fast-scan axis (the second axis). For noise correlated along the scan line.
        Output: loss (scalar tensor)
    """
    n_masks, h, w = masks.shape
    hidden = masks.clone()
    for s in range(1, scan_mask + 1):
        hidden[:, :, s:] |= masks[:, :, :-s]
        hidden[:, :, :-s] |= masks[:, :, s:]
    # Every unmasked erosion term is at most max(image) - min(tip).
    # Since tip <= 0, a masked term is at least high, even on a flat image.
    high = image.detach().max() - tip.detach().min() + 1.0
    x = image.detach().expand(n_masks, h, w).clone()
    x[hidden] = high
    d = (_opening_frames(x, tip) - image)[masks]
    d = d - d.mean()
    return torch.mean(d**2)


LR_PER_HEIGHT = 0.01
"""Step size of the optimizer, as a fraction of the height of the features in the images.

The step size of AdamW is an absolute height, so the same number means a different thing on
images in nm and on the same images in angstrom: a run on the same experiment in the other unit
is not the same run. The step size is therefore given as a fraction of `height_scale(images)`,
which makes it a number the images themselves fix. The value is the one the synthetic benchmark
was tuned at (0.1 on images whose features are about 9 nm tall).
"""


def height_scale(images):
    """How tall the features in a stack of images are, in the unit of the images.

    The images are taken to be flattened, so the substrate sits at zero and the highest pixel of
    a frame is the height of the tallest thing in it. The median over the frames is taken, so one
    bright scan line cannot set the scale. This is the same height the tip error is measured
    against (`pixel_rmsd` cuts the tip off at the median of the surface maxima).
    """
    flat = images.reshape(images.shape[0], -1) if images.dim() == 3 else images.reshape(1, -1)
    return float(flat.max(dim=1).values.median())


def masked_pixel_btr(images, tip_size, nepoch=1000, lr=None, scan_mask=0, spacing=8,
                     check_every=5, smooth=3, patience=30, is_tqdm=True):
    """
    Reconstruct tip shape from given AFM images by differentiable blind tip reconstruction (BTR)
    with the masked-pixel loss. Neither a regularization parameter nor a number of epochs has to
    be chosen: there is no regularization, and the run stops itself.

    The masks are not drawn at random. The spacing * spacing ways of hiding one pixel per block
    are cycled through in a fixed order, so the result is determined by the images alone and
    repeating a run gives exactly the same tip.

    When to stop: every `check_every` epochs the mean loss of those epochs is recorded, the
    record is smoothed over `smooth` of those checks, and the run ends once the smoothed loss has
    gone `patience` epochs without reaching a new minimum. The tip returned is the one from the
    middle of the smoothing window at that minimum, not the one from the last epoch, because the
    loss keeps falling slowly after the tip has stopped getting more accurate. The three numbers
    were chosen once on the whole synthetic benchmark (60 conditions, five kinds of noise), not
    per image: the run then ends after 230 epochs on average, and halving or doubling any of the
    three changes the mean error against the true tip by less than 0.1 nm.

        Input: images (tensor of size (nframe, image_height, image_width)
               tip_size (2d tuple); the tip may be rectangular
               nepoch (int) largest number of epochs, used if the run does not stop earlier
               lr (float) for AdamW, an absolute height. The default, None, takes it from the
                   images themselves, as LR_PER_HEIGHT * height_scale(images), so that the
                   same experiment in nm and in angstrom gives the same answer
               scan_mask (int) pixels hidden on each side along the fast-scan axis (second
                   image axis); 0 for noise that is independent between pixels
               spacing (int) one hidden pixel per spacing x spacing block. `spacing` of the
                   masks are used per step, so one cycle takes `spacing` steps
               check_every, smooth, patience (int) the stopping rule above, in epochs, except
                   `smooth`, which counts checks; patience=0 runs all `nepoch` epochs
               is_tqdm (bool)
        Output: tip_estimate (tensor of tip_size), loss_train (list, one entry per epoch run)
    """
    device = images.device
    dtype = images.dtype
    if lr is None:
        lr = LR_PER_HEIGHT * height_scale(images)
    tip = torch.zeros(tip_size, dtype=dtype, requires_grad=True, device=device)
    optimizer = optim.AdamW([tip], lr=lr, weight_decay=0.0)
    all_masks = cycling_pixel_masks(images.shape[1:], spacing).to(device)

    loss_train = []
    checks = []             # mean loss over each block of check_every epochs
    recent = []             # the tip as it was at each of the last `smooth` checks
    best_tip, best_loss, best_epoch = None, float("inf"), 0
    step = 0
    for epoch in tqdm(range(1, nepoch + 1), disable=not is_tqdm):
        loss_tmp = 0.0
        for iframe in range(images.shape[0]):
            optimizer.zero_grad()
            first = (step % spacing) * spacing
            step += 1
            masks = all_masks[first:first + spacing]
            loss = masked_pixel_loss(images[iframe, :, :], tip, masks, scan_mask)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                tip.data = torch.clamp(tip, max=0.0)
                tip.data = translate_tip_mean(tip)
            loss_tmp += loss.item()
        loss_train.append(loss_tmp)

        if patience > 0 and epoch % check_every == 0:
            checks.append(float(np.mean(loss_train[-check_every:])))
            recent = (recent + [tip.detach().clone()])[-smooth:]
            if len(recent) == smooth:
                smoothed = float(np.mean(checks[-smooth:]))
                if smoothed < best_loss:
                    best_tip, best_loss, best_epoch = recent[(smooth - 1) // 2], smoothed, epoch
                elif epoch - best_epoch >= patience:
                    break

    tip_estimate = best_tip if best_tip is not None else tip.detach()
    # A tip and the same tip moved up or down describe the same experiment: only the image eroded
    # with it moves, by the same amount. The apex is put at zero so that erosion keeps the height
    # of the substrate where it was.
    tip_estimate = tip_estimate - tip_estimate.max()
    return tip_estimate, loss_train

def _select_lambda_1se(lambdas, loss_mean, loss_std):
    """
    Apply the one-standard-error rule with linear interpolation.
    Selects the largest lambda whose mean CV loss is within one standard error
    of the minimum, refined by linear interpolation between adjacent grid points.

        Input:
            lambdas (array-like) — lambda values (sorted ascending)
            loss_mean (array-like) — mean CV loss for each lambda
            loss_std (array-like) — standard error of the mean CV loss for each lambda
        Output:
            lambda_opt (float)
    """
    lambdas = np.asarray(lambdas, dtype=float)
    loss_mean = np.asarray(loss_mean, dtype=float)
    loss_std = np.asarray(loss_std, dtype=float)
    n = len(lambdas)

    if n == 1:
        return float(lambdas[0])

    imin = int(np.argmin(loss_mean))
    threshold = loss_mean[imin] + loss_std[imin]

    candidates = np.where(loss_mean <= threshold)[0]
    imin_1se = int(np.max(candidates))

    # Edge case: 1SE index is the last lambda — no interpolation possible
    if imin_1se >= n - 1:
        return float(lambdas[-1])

    # Linear interpolation between imin_1se and imin_1se+1
    denom = loss_mean[imin_1se + 1] - loss_mean[imin_1se]
    if abs(denom) < 1e-30:
        return float(lambdas[imin_1se])

    frac = (threshold - loss_mean[imin_1se]) / denom
    return float(lambdas[imin_1se] + (lambdas[imin_1se + 1] - lambdas[imin_1se]) * frac)

def cross_validate_lambda(images, tip_size, lambda_min=1e-4, lambda_max=0.1, lambda_num=5,
                          n_folds=5, nepoch=100, lr=0.1, is_tqdm=True):
    """
    Find the optimal regularization parameter (weight_decay) for differentiable BTR
    using k-fold cross-validation with the one-standard-error rule.

        Input:
            images (tensor of size (nframe, image_height, image_width))
            tip_size (2d tuple) — tip dimensions (tip_height, tip_width)
            lambda_min (float) — minimum lambda
            lambda_max (float) — maximum lambda
            lambda_num (int) — number of lambda values (log-spaced)
            n_folds (int) — number of CV folds (default 5)
            nepoch (int) — training epochs per fold
            lr (float) — learning rate for AdamW
            is_tqdm (bool) — show progress bar for lambda loop
        Output:
            optimal_lambda (float) — selected lambda by one-standard-error rule
            cv_result (dict) — keys: lambdas, loss_mean, loss_std (standard deviation over
                the folds), loss_se (standard error of the mean: the standard deviation with
                n_folds - 1 in the denominator, divided by sqrt(n_folds)), lambda_min_idx,
                lambda_1se_idx. The one-standard-error rule uses loss_se.
    """
    n_samples = images.shape[0]
    if n_samples < n_folds:
        raise ValueError(f"Need at least {n_folds} images for {n_folds}-fold CV, got {n_samples}")
    if lambda_num < 1:
        raise ValueError("lambda_num must be >= 1")
    if lambda_min <= 0 or lambda_max <= 0:
        raise ValueError("lambda_min and lambda_max must be positive")
    if lambda_min >= lambda_max:
        raise ValueError("lambda_min must be less than lambda_max")

    lambdas = np.logspace(np.log10(lambda_min), np.log10(lambda_max), lambda_num)
    fold_size = n_samples // n_folds

    loss_means = []
    loss_stds = []
    loss_ses = []
    for lam in tqdm(lambdas, desc='Evaluating lambdas', disable=not is_tqdm):
        cv_losses = []
        for fold in range(n_folds):
            val_start = fold * fold_size
            val_end = (fold + 1) * fold_size if fold < n_folds - 1 else n_samples

            train_indices = list(range(0, val_start)) + list(range(val_end, n_samples))
            train_data = images[train_indices]
            val_data = images[val_start:val_end]

            tip, _ = differentiable_btr(train_data, tip_size,
                                        nepoch=nepoch, lr=lr, weight_decay=lam, is_tqdm=False)

            with torch.no_grad():
                val_loss = 0.0
                for i in range(val_data.shape[0]):
                    image = val_data[i, :, :]
                    image_reconstructed = idilation(ierosion(image, tip), tip)
                    val_loss += torch.mean((image_reconstructed - image) ** 2).item()
            cv_losses.append(val_loss)

        loss_means.append(float(np.mean(cv_losses)))
        loss_stds.append(float(np.std(cv_losses)))
        loss_ses.append(float(np.std(cv_losses, ddof=1) / np.sqrt(n_folds)) if n_folds > 1 else 0.0)

    loss_mean_arr = np.array(loss_means)
    loss_se_arr = np.array(loss_ses)

    imin = int(np.argmin(loss_mean_arr))
    threshold = loss_mean_arr[imin] + loss_se_arr[imin]
    candidates = np.where(loss_mean_arr <= threshold)[0]
    imin_1se = int(np.max(candidates))

    optimal_lambda = _select_lambda_1se(lambdas, loss_means, loss_ses)

    cv_result = {
        'lambdas': lambdas,
        'loss_mean': loss_means,
        'loss_std': loss_stds,
        'loss_se': loss_ses,
        'lambda_min_idx': imin,
        'lambda_1se_idx': imin_1se,
    }
    return optimal_lambda, cv_result

@torch.jit.script
def surfing(xyz, radius, config:dict[str, float], shift_z: bool = True):
    """
    Compute the maximum height (z-value) of molecular surface at grid points on AFM stage (where z=0)

    The surface is sampled at pixel centers only: a bead contributes to a pixel
    solely when that pixel's center falls inside its cross-section, and then the
    height recorded is the one at that center, not the bead apex. For beads
    smaller than half the pixel pitch this drops beads outright — use
    surfing_supersampled() / afmize_supersampled() when that matters.

        Input: xyz (tensor of size (*, N, 3))
                radius (tensor of size (N,))
                config (dict)
                shift_z (bool) — if True (default), shift z so that min(z) = 0.
                    Set to False for MD simulation data where molecules are already on the AFM stage.
        Output: z_stage (tensor of size (*, len(y_stage), len(x_stage))
    """
    xyz = xyz.clone()
    if shift_z:
        # Place molecule on the AFM stage: shift z so that min(z) = 0
        z_min = xyz[..., 2].min(dim=-1, keepdim=True)[0]  # (*, 1)
        xyz[..., 2] = xyz[..., 2] - z_min

    radius2 = radius**2
    x_stage = torch.arange(config["min_x"], config["max_x"], config["resolution_x"], dtype=xyz.dtype, device=xyz.device) + 0.5*config["resolution_x"] #(W,)
    y_stage = torch.arange(config["min_y"], config["max_y"], config["resolution_y"], dtype=xyz.dtype, device=xyz.device) + 0.5*config["resolution_y"] #(H,)

    dx = xyz[...,0,None] - x_stage #(*,N,W)
    dx2 = dx**2 #(*,N,W)
    dy = xyz[...,1,None] - y_stage #(*,N,H)
    dy2 = dy**2 #(*,N,H)
    r2 = dx2.unsqueeze(-2) + dy2[...,None] #(*,N,H,W)
    index_within_radius = r2 < radius2[...,None,None] #(*,N,H,W)
    diff = radius2[...,None,None] - r2
    diff = torch.where(index_within_radius, diff, 1) #(*,N,H,W)
    temp = torch.where(index_within_radius, xyz[...,2,None,None] + torch.sqrt(diff), -torch.inf) #(*,N,H,W)
    temp_max = temp.max(dim=-3)[0] #(*,H,W)
    z_stage = torch.where(index_within_radius.any(dim=-3), temp_max, torch.zeros_like(temp_max, dtype=xyz.dtype, device=xyz.device)) #(H,W)
    return z_stage.flip([-2])

def surfing_old(xyz, radius, config, shift_z=True):
    """
    Compute the maximum height (z-value) of molecular surface at grid points on AFM stage (where z=0)
        Input: xyz (tensor of size (N, 3))
                radius (tensor of size (N,))
                config (dict)
                shift_z (bool) — if True (default), shift z so that min(z) = 0.
                    Set to False for MD simulation data where molecules are already on the AFM stage.
        Output: z_stage (tensor of size (len(y_stage), len(x_stage))
    """
    device = xyz.device
    xyz = xyz.clone()
    if shift_z:
        # Place molecule on the AFM stage: shift z so that min(z) = 0
        xyz[:, 2] = xyz[:, 2] - xyz[:, 2].min()
    radius2 = radius**2
    x_stage = torch.arange(config["min_x"], config["max_x"], config["resolution_x"]) + 0.5*config["resolution_x"]
    y_stage = torch.arange(config["min_y"], config["max_y"], config["resolution_y"]) + 0.5*config["resolution_y"]
    #z_stage = torch.full((len(y_stage), len(x_stage)), xyz[:, 2].min())
    z_stage = torch.full((len(y_stage), len(x_stage)), 0.0, dtype=torch.float32, device=device)
    for i in range(len(x_stage)):
        x = x_stage[i]
        dx = xyz[:, 0] - x
        dx2 = dx**2
        for j in range(len(y_stage)):
            y = y_stage[j]
            dy = xyz[:, 1] - y
            dy2 = dy**2
            r2 = dx2 + dy2
            index_within_radius = r2 < radius2
            #print(r2[:3], radius[:3])
            if any(index_within_radius):
                z_stage[-j-1, i] = torch.max(xyz[index_within_radius, 2] + torch.sqrt(radius2[index_within_radius] - r2[index_within_radius]))
    return z_stage

def afmize(xyz, tip, radius, config):
    """
    Compute AFM image from xyz coordinates and atomic radii

    Discretizes the surface first and dilates afterwards, so any structure finer
    than the pixel pitch is lost before the tip is applied. Prefer
    afmize_supersampled(), which dilates on a fine grid and samples last; use this
    function when you specifically want the dilation restricted to the coarse
    grid, or when you only have a pre-sampled tip array.

        Input: xyz (tensor of size (N, 3))
                tip (tensor of size (tip_height, tip_width))
                radius (tensor of size (N,))
                config (dict)
        Output: image (tensor of size (len(y_stage), len(x_stage))
    """
    surface = surfing(xyz, radius, config)
    image = idilation(surface, tip)
    return image

# mapping atom name to radius in nanometer
Atom2Radius = {
    "H": 0.120,
    "HE": 0.140,
    "B": 0.192,
    "C": 0.170,
    "CA": 0.170,
    "CB": 0.170,
    "CG": 0.170,
    "CG1": 0.170,
    "CG2": 0.170,
    "CG3": 0.170,
    "CD": 0.170,
    "CD1": 0.170,
    "CD2": 0.170,
    "CD3": 0.170,
    "CZ": 0.170,
    "CZ1": 0.170,
    "CZ2": 0.170,
    "CZ3": 0.170,
    "CE": 0.170,
    "CE1": 0.170,
    "CE2": 0.170,
    "CE3": 0.170,
    "CH": 0.170,
    "CH1": 0.170,
    "CH2": 0.170,
    "CH3": 0.170,
    "N": 0.155,
    "NE": 0.155,
    "NZ": 0.155,
    "ND1": 0.155,
    "ND2": 0.155,
    "NE1": 0.155,
    "NE2": 0.155,
    "NH1": 0.155,
    "NH2": 0.155,
    "O": 0.152,
    "OH": 0.152,
    "OG": 0.152,
    "OE1": 0.152,
    "OE2": 0.152,
    "OG1": 0.152,
    "OG2": 0.152,
    "OD1": 0.152,
    "OD2": 0.152,
    "OXT": 0.152,
    "F": 0.147,
    "MG": 0.173,
    "AL": 0.184,
    "SI": 0.210,
    "P": 0.180,
    "S": 0.180,
    "SD": 0.180,
    "SG": 0.180,
    "CL": 0.175,
    "AR": 0.188,
    "K": 0.275,
    "CYS": 0.275,
    "PHE": 0.32,
    "LEU": 0.31,
    "TRP": 0.34,
    "VAL": 0.295,
    "ILE": 0.31,
    "MET": 0.31,
    "HIS": 0.305,
    "HSD": 0.305,
    "TYR": 0.325,
    "ALA": 0.25,
    "GLY": 0.225,
    "PRO": 0.28,
    "ASN": 0.285,
    "THR": 0.28,
    "SER": 0.26,
    "ARG": 0.33,
    "GLN": 0.30,
    "ASP": 0.28,
    "LYS": 0.32,
    "GLU": 0.295
}

def define_tip(tip, resolution_x, resolution_y, probeRadius, probeAngle):
    """
    Define the tip shape by the probe radius and half-cone angle
        Input: tip (tensor of size (tip_height, tip_width))
               resolution_x (float) — pixel size in nm
               resolution_y (float) — pixel size in nm
               probeRadius (float) — tip apex radius in nm
               probeAngle (float) — half-cone angle in radians
        Output: tip (tensor of size (tip_height, tip_width))
    """
    tip_xsiz, tip_ysiz = tip.shape
    xc, yc = compute_xc_yc(tip)
    for ix in range(tip_xsiz):
        for iy in range(tip_ysiz):
            x = resolution_x * abs(ix - xc)
            y = resolution_y * abs(iy - yc)
            d = math.sqrt(x**2 + y**2)
            if d <= probeRadius:
                z = math.sqrt(probeRadius**2 - d**2)
            else:
                theta = (0.5 * math.pi) - probeAngle
                z = -math.tan(theta) * (d - probeRadius)
            tip[ix, iy] = z
    tip -= tip.max()
    return tip

######################################################################################
# Supersampled (anti-aliased) AFM simulation
######################################################################################

def fine_config(config, factor: int):
    """
    Return a copy of config with the pixel pitch divided by factor
        Input: config (dict)
               factor (int) — must be odd, so that every coarse pixel center
                   coincides exactly with a fine pixel center
        Output: config (dict)
    """
    if factor < 1 or factor % 2 == 0:
        raise ValueError(f"factor must be a positive odd integer, got {factor}")
    fine = dict(config)
    fine["resolution_x"] = config["resolution_x"] / factor
    fine["resolution_y"] = config["resolution_y"] / factor
    return fine


def _coarse_shape(config):
    """Number of (rows, columns) on the coarse grid defined by config."""
    nx = len(torch.arange(config["min_x"], config["max_x"], config["resolution_x"]))
    ny = len(torch.arange(config["min_y"], config["max_y"], config["resolution_y"]))
    return ny, nx


def _check_fine_shape(z_fine, config, factor):
    """Verify the fine grid is exactly factor times the coarse grid."""
    ny, nx = _coarse_shape(config)
    if tuple(z_fine.shape[-2:]) != (ny * factor, nx * factor):
        raise ValueError(
            f"fine grid {tuple(z_fine.shape[-2:])} is not {factor}x the coarse grid "
            f"{(ny, nx)}; the domain is not evenly divisible at this factor"
        )
    return ny, nx


def _coarsen_max(z_fine, ny, nx, factor):
    """Maximum of each factor x factor block, i.e. per coarse pixel."""
    if factor == 1:
        return z_fine
    blocks = z_fine.reshape(z_fine.shape[:-2] + (ny, factor, nx, factor))
    return blocks.amax(dim=(-3, -1))


def crop_tip(tip, max_surface_height, min_surface_height=0.0):
    """
    Drop tip elements that can never attain the maximum in a dilation

    idilation computes max_q [surface(p+q) + tip(q)], padding out-of-range
    positions with -inf. The centre offset q=0 is the only one in range for every
    pixel, so the only guarantee available at every pixel is

        result(p) >= surface(p) + tip(centre) >= min(surface) + tip(centre)

    while any q contributes at most max(surface) + tip(q). Hence every q with

        tip(q) < min(surface) - max(surface) + tip(centre)

    is dominated and cannot win at any pixel. Removing those leaves the dilation
    unchanged but shrinks the kernel, which matters when the tip is built on a
    fine grid. The centre itself always survives the threshold.

    Note the bound is anchored on tip(centre), not max(tip): for a tip whose
    highest point is off centre the two differ, and using max(tip) would drop
    offsets that still win at pixels where the centre points off the edge.
    define_tip() puts the apex at the centre, so there the two coincide.

    min_surface_height defaults to 0 because surfing() returns exactly 0 on bare
    stage and cannot go below it once shift_z has placed the molecule on the
    stage. Pass the actual minimum for a surface that can go negative, such as
    MD data rendered with shift_z=False — otherwise the bound is too tight and
    elements that could still win would be dropped.

        Input: tip (tensor of size (tip_height, tip_width))
               max_surface_height (float) — maximum height of the surface
               min_surface_height (float) — minimum height of the surface
        Output: tip, cropped to (2r+1, 2r+1) around the centre, or unchanged when
                no centred crop fits — which happens for even-sized or
                non-square tips, where the kept elements are not symmetric
                about the centre
    """
    if min_surface_height > max_surface_height:
        raise ValueError(
            f"min_surface_height {min_surface_height} exceeds max_surface_height "
            f"{max_surface_height}; the bound is only valid for a real height range"
        )
    # centre as idilation sees it: fixed_padding puts pad_beg = (k - 1) // 2 in
    # front, so kernel index i is offset i - (k - 1) // 2. compute_xc_yc rounds
    # instead, which disagrees for even sizes and would shift every offset.
    cx = (tip.shape[0] - 1) // 2
    cy = (tip.shape[1] - 1) // 2
    threshold = (float(min_surface_height) - float(max_surface_height)
                 + float(tip[cx, cy]))
    idx = (tip >= threshold).nonzero()
    r = int(torch.maximum((idx[:, 0] - cx).abs().max(),
                          (idx[:, 1] - cy).abs().max()).item())
    if cx - r < 0 or cx + r >= tip.shape[0] or cy - r < 0 or cy + r >= tip.shape[1]:
        return tip  # a centred crop would cut off elements that can still win
    # idilation reshapes the kernel with .view(), which needs contiguous memory
    return tip[cx - r:cx + r + 1, cy - r:cy + r + 1].contiguous()


def surfing_supersampled(xyz, radius, config, factor=5, shift_z=True):
    """
    Maximum height of the molecular surface within each coarse pixel

    surfing() evaluates the analytic sphere height at pixel centers only. When a
    bead is smaller than half the pixel pitch (r < pitch/2 — true for every CA
    bead in Atom2Radius at 1 nm/pixel) a bead whose cross-section happens to
    contain no pixel center disappears from the array entirely, and a bead that is
    hit is recorded at the nearest pixel center instead of at its apex. This
    function measures the surface on a factor-times finer grid and reports the
    maximum within each coarse pixel, so the footprint and the apex survive.

        Input: xyz (tensor of size (*, N, 3))
               radius (tensor of size (N,))
               config (dict)
               factor (int) — odd supersampling factor
               shift_z (bool) — see surfing()
        Output: z_stage (tensor of size (*, H, W)) on the coarse grid
    """
    z_fine = surfing(xyz, radius, fine_config(config, factor), shift_z)
    ny, nx = _check_fine_shape(z_fine, config, factor)
    return _coarsen_max(z_fine, ny, nx, factor)


def afmize_supersampled(xyz, radius, config, probe_radius, probe_angle, tip_size,
                        factor=5, shift_z=True, crop=True, dtype=torch.float64):
    """
    Simulate an AFM image with the discretization performed LAST

    An AFM records the apex height at which the tip, positioned over a pixel,
    touches the *continuous* surface: image(p) = max_q [surface(p+q) + tip(q)]
    over continuous q. afmize() evaluates that maximum on the coarse pixel grid,
    so structure finer than the pitch is discarded before the tip ever sees it —
    and since idilation is a max filter over an already point-sampled array, no
    amount of dilation can bring a missing bead back. Here the surface and the tip
    are built on a factor-times finer grid, dilated there, and only then read at
    the coarse pixel centers (an odd factor makes those coincide with fine
    centers).

    factor is a cost/accuracy knob, not a converged limit. Measured on the three
    benchmark proteins at 1 nm/pixel against a factor=15 reference, RMS over the
    pixels the molecule touches falls from 0.63-0.96 nm at factor=1 to
    0.06-0.12 nm at factor=5 and 0.02-0.05 nm at factor=9, with worst-pixel
    errors of 2.4-3.6, 0.6-1.1 and 0.2-0.5 nm respectively. factor=5 removes the
    bulk of the artifact at ~0.75 s/frame for a 40x40 image; raise it when the
    residual matters more than the runtime. Those are measurements, not a
    guarantee: two odd factors generally sample different points, so a larger
    factor is not pointwise better than a smaller one unless one divides the
    other, in which case the offsets nest and the image rises monotonically.

    Single frame only, because idilation takes a 2-D image.

        Input: xyz (tensor of size (N, 3))
               radius (tensor of size (N,))
               config (dict)
               probe_radius (float) — tip apex radius in nm
               probe_angle (float) — half-cone angle in radians
               tip_size (int) — tip kernel size on the COARSE grid
               factor (int) — odd supersampling factor
               shift_z (bool) — see surfing()
               crop (bool) — apply crop_tip to the fine tip
               dtype — dtype used for the dilation
        Output: image (tensor of size (H, W)) in dtype,
                surface (tensor of size (H, W)) in xyz.dtype — the per-pixel
                    maximum surface height, as returned by surfing_supersampled
    """
    fine = fine_config(config, factor)
    z_fine = surfing(xyz, radius, fine, shift_z)
    ny, nx = _check_fine_shape(z_fine, config, factor)

    n_fine = tip_size * factor
    if n_fine % 2 == 0:
        n_fine += 1
    # built in the dilation dtype: define_tip assigns Python floats, so float64
    # keeps the analytic tip exact instead of rounding it to the surface dtype
    tip_fine = define_tip(
        torch.zeros(n_fine, n_fine, dtype=dtype, device=z_fine.device),
        fine["resolution_x"], fine["resolution_y"], probe_radius, probe_angle,
    )
    if crop:
        tip_fine = crop_tip(tip_fine, float(z_fine.max()), float(z_fine.min()))

    off = factor // 2
    image = idilation(z_fine.to(dtype), tip_fine)[off::factor, off::factor]
    return image, _coarsen_max(z_fine, ny, nx, factor)

######################################################################################
# PINN
######################################################################################

class TipShapeMLP(nn.Module):
    def __init__(self,n_size,n_hidden_layers,n_nodes):
        super().__init__()
        #n_input = 2*(n_size**2)
        #n_output = n_size**2
        n_input = 3
        n_output = 1

        self.l_in = nn.Sequential(
            nn.Linear(n_input,n_nodes),
            nn.ReLU()
        )

        layers=[]
        for i in range(0,n_hidden_layers):
            layers.extend(nn.Sequential(
            nn.Linear(n_nodes,n_nodes),
            nn.ReLU()
            ))
        self.l_hidden = nn.Sequential(*layers)

        self.l_out = nn.Linear(n_nodes,n_output)

        self.n_hidden = n_hidden_layers
        

    def forward(self, x, y, t):

        xyt = torch.stack((y,x,t), dim=1).to(x.device)
        xyt2 = self.l_in(xyt)
        xyt3 = self.l_hidden(xyt2)
        xyt4 = self.l_out(xyt3)
        tip = xyt4
        return -tip

def generate_tip_from_mlp(tip_mlp, kernel_size, t, xc, yc, device):
    """
    Generate a 2D tensor tip shape from TipShapeMLP
    
    Args:
    tip_mlp (TipShapeMLP): The MLP model for tip shape
    kernel_size (int): The size of the kernel (assumed to be square)
    device (torch.device, optional): The device to put the tensor on
    
    Returns:
    torch.Tensor: A 2D tensor representing the tip shape
    """
    if device is None:
        device = next(tip_mlp.parameters()).device

    x = torch.linspace(-kernel_size/2, kernel_size/2, kernel_size, device=device)
    y = torch.linspace(-kernel_size/2, kernel_size/2, kernel_size, device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    X = X + xc
    Y = Y + yc

    with torch.set_grad_enabled(tip_mlp.training):
        tip = tip_mlp(X.flatten(), Y.flatten(), t).view(kernel_size, kernel_size)

    return tip

def idilation_mlp(image, tip_mlp, kernel_size, t, xc, yc):
    """
    Compute the dilation of surface by tip represented as MLP
    
    Args:
    image (torch.Tensor): Input image of size (surface_height, surface_width)
    tip_mlp (TipShapeMLP): The MLP model for tip shape
    kernel_size (int): The size of the kernel for the tip

    Returns:
    torch.Tensor: Dilated image of size (image_height, image_width)
    """
    tip = generate_tip_from_mlp(tip_mlp, kernel_size, t, xc, yc, device=image.device)
    return idilation(image, tip)

def ierosion_mlp(surface, tip_mlp, kernel_size, t , xc, yc):
    """
    Compute the erosion of image by tip represented as MLP
    
    Args:
    surface (torch.Tensor): Input surface of size (surface_height, surface_width)
    tip_mlp (TipShapeMLP): The MLP model for tip shape
    kernel_size (int): The size of the kernel for the tip

    Returns:
    torch.Tensor: Eroded surface of size (surface_height, surface_width)
    """
    tip = generate_tip_from_mlp(tip_mlp, kernel_size, t, xc, yc, device=surface.device)
    return ierosion(surface, tip)

import torch
import torch.nn as nn

class BTRLoss(nn.Module):
    def __init__(self, tip_mlp, kernel_size, boundary_weight, weight_decay, height_constraint_weight, average_weight, centroid_weight, time_weight):
        super().__init__()
        self.tip_mlp = tip_mlp
        self.kernel_size = kernel_size
        self.boundary_weight = boundary_weight
        self.height_constraint_weight = height_constraint_weight
        self.weight_decay = weight_decay
        self.average_weight = average_weight
        self.centroid_weight = centroid_weight
        self.time_weight = time_weight
        
    def forward(self, images,n,xc,yc):
        batch_size = images.shape[0]
        total_loss = 0.0

        # Generate input
        x = torch.linspace(-self.kernel_size/2, self.kernel_size/2, self.kernel_size, device=images.device,requires_grad=True)
        y = torch.linspace(-self.kernel_size/2, self.kernel_size/2, self.kernel_size, device=images.device,requires_grad=True)
        
        X, Y = torch.meshgrid(x, y, indexing='ij')
        X = X + xc
        Y = Y + yc

        for i in range(batch_size):
            image = images[i]
            t_scalar = torch.tensor(n*batch_size+i, dtype=torch.float32, requires_grad=True).to(images.device)
            t = t_scalar.expand_as(X.flatten())
            tip_shape = self.tip_mlp(X.flatten(), Y.flatten(),t).view(self.kernel_size, self.kernel_size)
            # Erosion followed by dilation
            eroded = ierosion_mlp(image, self.tip_mlp, self.kernel_size, t,xc,yc)
            reconstructed = idilation_mlp(eroded, self.tip_mlp, self.kernel_size, t,xc,yc)

            # Reconstruction loss (MSE)
            recon_loss = torch.mean((reconstructed - image) ** 2)
            
                   
            # Calculate the differential of the tip
            dt = torch.autograd.grad(tip_shape.sum(), t, create_graph=True)[0]**2
            dx = torch.autograd.grad(tip_shape.sum(), X, create_graph=True)[0]**2
            dy = torch.autograd.grad(tip_shape.sum(), Y, create_graph=True)[0]**2
            ddx = torch.autograd.grad(dx.sum(), X, create_graph=True)[0]**2
            ddy = torch.autograd.grad(dy.sum(), Y, create_graph=True)[0]**2

            dt_loss = torch.sum(dt**2)
            dx_loss = torch.sum(dx**2)
            dy_loss = torch.sum(dy**2)
            dd_loss = torch.sum(ddx**2+ddy**2)


            # Boundary condition loss
            boundary_heights = self.tip_mlp(X.flatten(), Y.flatten() ,t)
            boundary_loss = torch.mean((boundary_heights + 100) ** 2)
            
            #boundary_heights_reshaped = boundary_heights.view(self.kernel_size, self.kernel_size)
            #edge_mask = torch.zeros_like(boundary_heights_reshaped, dtype=torch.bool)
            #edge_mask[0, :] = edge_mask[self.kernel_size-1, :] = edge_mask[:, 0] = edge_mask[:, self.kernel_size-1] = True
            #edge_values = boundary_heights_reshaped[edge_mask]
            #boundary_loss = torch.sum((edge_values + 100) ** 2)

            regularization_loss = torch.sum((boundary_heights)**2)
            centroid_loss = torch.dot(torch.abs(boundary_heights.flatten()), X.flatten())**2 + torch.dot(torch.abs(boundary_heights.flatten()), Y.flatten())**2
            average_loss = (torch.mean(boundary_heights))**2
        
            # Height constraint loss
            height_loss = torch.mean(torch.relu(tip_shape)**2)  + torch.mean(tip_shape.max()  ** 2) 

            # Combine losses
            total_loss += (
                recon_loss
                + self.boundary_weight * boundary_loss
                + self.height_constraint_weight * height_loss
                + self.weight_decay * regularization_loss
                + self.average_weight * average_loss
                + self.centroid_weight * centroid_loss
                + self.time_weight * dt_loss
            )

        return total_loss / batch_size
          
# Usage example
def Tip_mlp(
        dataloader,
        num_epochs,
        lr,
        kernel_size,
        boundary_weight,
        height_constraint_weight,
        weight_decay,
        average_weight,
        centroid_weight,
        n_hidden_layers,
        n_nodes,
        num_frame,
        time_weight,
        device
):
    # Initialize the TipShapeMLP model
    tip_mlp = TipShapeMLP(
        n_size=kernel_size,
        n_hidden_layers=n_hidden_layers,
        n_nodes=n_nodes
    ).to(device)

    # Initialize the BTRLoss criterion
    criterion = BTRLoss(
        tip_mlp,
        kernel_size=kernel_size,
        boundary_weight=boundary_weight,
        weight_decay=weight_decay,
        height_constraint_weight=height_constraint_weight,
        average_weight=average_weight,
        centroid_weight=centroid_weight,
        time_weight=time_weight
    ).to(device)

    # Initialize the optimizer
    optimizer = torch.optim.Adam(tip_mlp.parameters(), lr=lr)
   
    #Generate input
    x = torch.linspace(-kernel_size/2, kernel_size/2, kernel_size,device=device)
    y = torch.linspace(-kernel_size/2, kernel_size/2, kernel_size,device=device)
    X, Y = torch.meshgrid(x, y, indexing='ij')
    xc = torch.tensor(0.0).to(device) 
    yc = torch.tensor(0.0).to(device)
    t_scalar= torch.tensor(0.0, dtype=torch.float32).to(device)
    t = t_scalar.expand(kernel_size*kernel_size)

# Training loop
    loss_train = []
    for epoch in range(num_epochs):
            n = 0.0
            for batch in dataloader:
                optimizer.zero_grad()
                loss = criterion(batch,n,xc,yc)
                loss.backward()
                optimizer.step()
                n += 1.0
                with torch.no_grad():
                    if epoch%25==0 and loss.item()>100:
                        tip = generate_tip_from_mlp(tip_mlp, kernel_size=kernel_size,xc=xc, yc=yc,t=t ,device=device)
                        weight = tip - tip.min()  # 最小値を0にシフト 
                        xc = torch.dot(weight.flatten(), (X+xc).flatten())/torch.sum(weight.flatten())
                        yc = torch.dot(weight.flatten(), (Y+yc).flatten())/torch.sum(weight.flatten())
            loss_train.append(loss.item())
  
    
    tip = generate_tip_from_mlp(tip_mlp, kernel_size=kernel_size, t=t,xc=xc, yc=yc, device=device)
    tip_estimate = tip.detach()

    tip_animation = torch.empty(0,kernel_size, kernel_size).to(device)

    for frame in range(num_frame):
        t_scalar = torch.tensor(frame, dtype=torch.float32).to(device)
        t = t_scalar.expand(kernel_size*kernel_size)
        tip = generate_tip_from_mlp(tip_mlp, kernel_size=kernel_size, t=t,xc=xc, yc=yc, device=device)
        tip_animation = torch.cat([tip_animation, tip.unsqueeze(0)], dim=0)
    
    tip_animation = tip_animation.detach()

    return tip_estimate, loss_train, tip_animation ,xc , yc
######################################################################################
#molecular surface
######################################################################################
class SurfaceMLP(nn.Module):
    def __init__(self,n_hidden_layers,n_nodes):
        super().__init__()
        n_input = 3
        n_output = 1

        self.l_in = nn.Sequential(
            nn.Linear(n_input,n_nodes),
            nn.ReLU()
        )

        layers=[]
        for i in range(0,n_hidden_layers):
            layers.extend(nn.Sequential(
            nn.Linear(n_nodes,n_nodes),
            nn.ReLU()
            ))
        self.l_hidden = nn.Sequential(*layers)

        self.l_out = nn.Linear(n_nodes,n_output)

        self.n_hidden = n_hidden_layers
        

    def forward(self, x, y, t):

        xyt = torch.stack((x, y, t), dim=1).to(x.device)
        xyt2 = self.l_in(xyt)
        xyt3 = self.l_hidden(xyt2)
        xyt4 = self.l_out(xyt3)
        surface = xyt4
        return surface

def generate_surface_from_mlp(surface_mlp, x, y, t, device):
    
    if device is None:
        device = next(surface_mlp.parameters()).device

    X, Y = torch.meshgrid(x, y, indexing='ij')

    with torch.set_grad_enabled(surface_mlp.training):
        surface = surface_mlp(X.flatten(), Y.flatten(), t.flatten()).view(x.shape[0], y.shape[0])
    return surface


class SurfaceLoss(nn.Module):
    def __init__(self, surface_mlp,diffusion_weight):
        super().__init__()
        self.surface_mlp = surface_mlp
        self.diffusion_weight = diffusion_weight

    def forward(self, images,n):
        batch_size = images.shape[0]
        y_size  =  images.shape[1]
        x_size  =  images.shape[2]
        total_loss = 0.0

        # Generate surface_mlp input
        x = torch.linspace(-x_size/2, x_size/2, x_size, device=images.device,requires_grad=True)
        y = torch.linspace(-y_size/2, y_size/2, y_size, device=images.device,requires_grad=True)
        X, Y = torch.meshgrid(x, y, indexing='ij')

        t = torch.empty(0, x_size).to(device=images.device)
        for i in range(y_size):
            t = torch.cat([t, torch.linspace(i*x_size, (i+1)*x_size-1, x_size, device=images.device,requires_grad=True).unsqueeze(0)], dim=0)
        t = t/x_size*y_size

        t_recon = torch.zeros(y_size,x_size,requires_grad=True).to(images.device)

        for i in range(batch_size):
            image = images[i]
            T = i + t + n * batch_size
            T_recon = i + t_recon + n * batch_size

            surface = self.surface_mlp(X.flatten(), Y.flatten(), T.flatten())
            surface_recon = self.surface_mlp(X.flatten(), Y.flatten(), T_recon.flatten())

            dt = torch.autograd.grad(surface.sum(), T, create_graph=True)[0]
            dx = torch.autograd.grad(surface.sum(), X, create_graph=True)[0]
            dy = torch.autograd.grad(surface.sum(), Y, create_graph=True)[0]
            ddx = torch.autograd.grad(dx.sum(), X, create_graph=True)[0]
            ddy = torch.autograd.grad(dy.sum(), Y, create_graph=True)[0]

            dt_recon = torch.autograd.grad(surface_recon.sum(), T_recon, create_graph=True)[0]
            dx_recon = torch.autograd.grad(surface_recon.sum(), X, create_graph=True)[0]
            dy_recon = torch.autograd.grad(surface_recon.sum(), Y, create_graph=True)[0]
            ddx_recon = torch.autograd.grad(dx_recon.sum(), X, create_graph=True)[0]
            ddy_recon = torch.autograd.grad(dy_recon.sum(), Y, create_graph=True)[0]

            diffusion_loss = torch.mean( (dt_recon - self.diffusion_weight*(ddx_recon+ddy_recon))**2)
            boundary_loss =  torch.mean((image - surface_recon.view(y.shape[0], x.shape[0]))**2)

            # Combine losses
            total_loss += boundary_loss 
            #+ diffusion_loss

        return total_loss/batch_size

def surface_reconstruct(dataloader,n_hidden_layers,n_nodes,lr,num_epochs,num_frame,diffusion_weight,device):
    surface_mlp = SurfaceMLP(n_hidden_layers=n_hidden_layers,n_nodes=n_nodes).to(device)

    criterion = SurfaceLoss(surface_mlp,diffusion_weight).to(device)

    # Initialize the optimizer
    optimizer = torch.optim.Adam(surface_mlp.parameters(), lr=lr)

    # Training loop
    loss_train = []
    for epoch in range(num_epochs):
            n = 0.0
            for batch in dataloader:
                optimizer.zero_grad()
                loss = criterion(batch,n)
                loss.backward()
                optimizer.step()
                n += 1.0
            loss_train.append(loss.item())

    x_size = batch.shape[2]
    y_size  = batch.shape[1]
    x = torch.linspace(-x_size/2, x_size/2, x_size, device=device)
    y = torch.linspace(-y_size/2, y_size/2, y_size, device=device)

    surface_estimate = torch.empty(0, y_size, x_size).to(device)

    for frame in range(num_frame):
        t = torch.zeros(y_size,x_size,device=device) + frame 
        surface = generate_surface_from_mlp(surface_mlp, x, y, t, device)
        surface_estimate = torch.cat([surface_estimate, surface.unsqueeze(0)], dim=0)

    surface_estimate = surface_estimate.detach()

    return surface_estimate ,loss_train


def load_pdb_ca(filepath):
    """
    Load CA (alpha carbon) atoms from a PDB file.
    Returns coordinates and residue radii using Atom2Radius.
        Input: filepath (str) - path to PDB file
        Output: xyz (tensor of size (N, 3)) in nm,
                radii (tensor of size (N,))  in nm
    """
    coords = []
    radii = []
    with open(filepath) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            resname = line[17:20].strip()
            if resname in Atom2Radius:
                r = Atom2Radius[resname]
            else:
                r = 0.17  # default C radius
            coords.append([x / 10.0, y / 10.0, z / 10.0])  # Angstrom -> nm
            radii.append(r)
    xyz = torch.tensor(coords, dtype=torch.float32)
    radii = torch.tensor(radii, dtype=torch.float32)
    return xyz, radii


def add_noise(images, noise_type="gaussian", sigma=0.3, seed=None):
    """
    Add noise to AFM images.
        Input: images (tensor of size (nframe, H, W) or (H, W))
               noise_type ("gaussian" or "poisson")
               sigma (float) — noise level in nm (default 0.3)
               seed (int or None) — random seed for reproducibility
        Output: noisy_images (tensor, same shape as images)
    """
    gen = torch.Generator(device=images.device)
    if seed is not None:
        gen.manual_seed(seed)
    if noise_type == "gaussian":
        noise = torch.randn(images.shape, dtype=images.dtype, device=images.device, generator=gen) * sigma
        return images + noise
    elif noise_type == "poisson":
        shifted = torch.clamp(images, min=0.0) / sigma
        noisy = torch.poisson(shifted, generator=gen) * sigma
        return noisy + (images - torch.clamp(images, min=0.0))
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}. Use 'gaussian' or 'poisson'.")


def pixel_rmsd(tip1, tip2, ref, cutoff=-70.0, max_shift=5):
    """
    Compute pixel RMSD between two tip shapes with alignment.
    Tries all shifts in [-max_shift, max_shift] and returns the minimum RMSD.
    Only pixels where ref > cutoff are considered.
        Input: tip1, tip2, ref (tensors of same shape)
               cutoff (float) - threshold for ref mask
               max_shift (int) - maximum shift in pixels
        Output: rmsd (float)
    """
    rmsd_min = float('inf')
    for du in range(-max_shift, max_shift + 1):
        for dv in range(-max_shift, max_shift + 1):
            shifted = torch.roll(tip1, shifts=(du, dv), dims=(0, 1))
            mask = ref > cutoff
            if mask.sum() == 0:
                continue
            diff = (shifted[mask] - tip2[mask]) ** 2
            rmsd = torch.sqrt(diff.mean()).item()
            if rmsd < rmsd_min:
                rmsd_min = rmsd
    return rmsd_min
