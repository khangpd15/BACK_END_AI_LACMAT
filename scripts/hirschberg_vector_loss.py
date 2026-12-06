"""Training-only vector supervision. Existing inference remains argmax."""
import math


def spatial_expectation(logits, torch, temperature=1.0):
    """Return expected (x,y) heatmap coordinates, preserving gradients."""
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError('Expected N x 2 x H x W logits (pupil, reflex)')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    height, width = logits.shape[-2:]
    probabilities = (logits.flatten(2)/temperature).softmax(-1).reshape_as(logits)
    x = torch.arange(width, device=logits.device, dtype=logits.dtype)
    y = torch.arange(height, device=logits.device, dtype=logits.dtype)
    return torch.stack(((probabilities.sum(-2)*x).sum(-1),
                        (probabilities.sum(-1)*y).sum(-1)), dim=-1)


def masked_vector_loss(logits, target_vectors, mask, torch, scale=2.5, temperature=1.0):
    """Huber mean per coordinate on GT-visible pairs; hidden coordinates ignored.

    Both expected and GT vectors use canonical letterboxed heatmap pixels.
    Sigma normalization sets training units, not a physical/iris calibration.
    Zero GT vectors are valid supervision and are never filtered out.
    """
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError('Expected N x 2 x H x W logits')
    if target_vectors.shape != (logits.shape[0], 2) or mask.shape != (logits.shape[0], 2):
        raise ValueError('Expected N x 2 target vectors and visibility masks')
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite vector scale required')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    paired = (mask == 1).all(dim=1)
    if not bool(paired.any()):
        # Empty differentiable sum gives exact zero, including hidden NaN placeholders.
        return logits.reshape(-1)[:0].sum()
    centers = spatial_expectation(logits[paired], torch, temperature)
    predicted = centers[:, 1]-centers[:, 0]
    errors = (predicted-target_vectors[paired])/scale
    return torch.nn.functional.smooth_l1_loss(errors, torch.zeros_like(errors), beta=1.0)


def vector_target(row, eye, image, size, torch):
    """Map exact human centers through the existing crop and letterbox transforms."""
    from research.hirschberg_localization.eye_crops import crop_eye, to_crop
    from scripts.hirschberg_localizer import prepare
    points = [row['points'][eye+'_'+kind] for kind in ('pupil', 'reflex')]
    if not all(p['visibility'] == 'visible' for p in points):
        return torch.zeros(2, dtype=torch.float32)
    crop, transform = crop_eye(image, eye, row['orientation'])
    _, (sx, sy, _, _) = prepare(crop, size)
    pupil, reflex = [to_crop(p['xy'], transform) for p in points]
    # Shared letterbox offsets cancel; actual sx/sy retain rounded resize geometry.
    return torch.tensor([(reflex[0]-pupil[0])*sx, (reflex[1]-pupil[1])*sy], dtype=torch.float32)
