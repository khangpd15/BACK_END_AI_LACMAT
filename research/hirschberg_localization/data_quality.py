"""Research QC, not physiological limits or clinical label adjudication."""
import math
import cv2
import numpy as np

QC = dict(label_vector_limit=0.45, classifier_vector_limit=0.6,
          radius_asymmetry_limit=0.15, search_radius=0.4,
          gray_threshold=230, min_glint_area=1, max_glint_area_over_iris=0.04,
          max_pose_deg=15.0, version='audit_retrain_v1', clinical_validated=False)
SIDES = ('image_left', 'image_right')


def point(p):
    return isinstance(p, (list, tuple, np.ndarray)) and len(p) == 2 and all(
        isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x)) for x in p)


def polygon(p):
    if not isinstance(p, (list, tuple, np.ndarray)) or len(p) < 3 or not all(point(v) for v in p):
        return None
    a = np.asarray(p, np.float32)
    return a if abs(cv2.contourArea(a)) > 1 else None


def radius(eye):
    # Horizontal human iris endpoints, never a pupil radius or eyelid extent.
    if point(eye.get('iris_left')) and point(eye.get('iris_right')):
        r = math.dist(eye['iris_left'], eye['iris_right']) / 2
    else:
        r = eye.get('iris_radius_px')
    return float(r) if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0 else None


def audit_eye(eye, width, height, cfg=QC):
    flags, missing, measurements = [], [], {}
    p, g, c, r = eye.get('pupil'), eye.get('reflex'), eye.get('iris_center'), radius(eye)
    for name in ('pupil', 'reflex', 'iris_center'):
        value = eye.get(name)
        if not point(value):
            missing.append(name + '_missing_or_nonfinite')
        elif not (0 <= value[0] < width and 0 <= value[1] < height):
            flags.append(name + '_outside_image')
    box = eye.get('bbox')
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        missing.append('invalid_or_missing_eye_bbox')
    else:
        for name, value in (('pupil', p), ('reflex', g)):
            if point(value) and not (box[0] <= value[0] < box[2] and box[1] <= value[1] < box[3]):
                flags.append(name + '_outside_eye_bbox')
    for name in ('pupil', 'reflex'):
        if eye.get('visibility', {}).get(name) != 'visible':
            missing.append(name + '_not_confirmed_visible')
    if eye.get('iris_scale_valid') is not True:
        missing.append('iris_scale_not_confirmed')
    if eye.get('main_reflex_status') != 'identified':
        missing.append('primary_reflex_not_confirmed')
    if r is None:
        missing.append('iris_radius_missing')
    else:
        measurements['iris_radius_px'] = r
        if point(p) and point(g):
            v = (np.asarray(g) - np.asarray(p)) / r
            norm = float(np.linalg.norm(v))
            measurements.update(vector=v.tolist(), vector_norm=norm)
            if norm > cfg['label_vector_limit']:
                flags.append('reflex_pupil_above_0_45R_review')
            if norm > cfg['classifier_vector_limit']:
                flags.append('vector_above_0_6R_exclude_candidate_classifier')
        if point(c) and point(g) and math.dist(c, g) > r:
            flags.append('reflex_outside_estimated_iris_circle')
    contour = polygon(eye.get('eyelid_contour'))
    if contour is None:
        missing.append('eyelid_contour_unavailable')
    else:
        for name, value in (('pupil', p), ('reflex', g)):
            if point(value) and cv2.pointPolygonTest(contour, tuple(map(float, value)), False) <= 0:
                flags.append(name + '_outside_or_on_eyelid_boundary')
    return dict(flags=flags, missing=missing, measurements=measurements)


def restricted_reflex(image_bgr, pupil, iris_center, iris_radius, eyelid, cfg=QC):
    """Source-pixel glint candidates; abstain on ambiguity, no clamp-to-center fallback.

    Geometric masks are not a segmentation model. Brightness cannot establish
    which light source generated a glint. CLAHE is deliberately NOT used here.
    """
    h, w = image_bgr.shape[:2]
    result = {'status': 'INCONCLUSIVE', 'reflex': None, 'candidates': [], 'reason': None}
    mask = np.zeros((h, w), np.uint8)
    contour = polygon(eyelid)
    if not point(pupil) or not point(iris_center) or not isinstance(iris_radius, (float, int)) or not math.isfinite(iris_radius) or iris_radius <= 0 or contour is None:
        result['reason'] = 'missing_valid_geometry'; return result, mask
    cv2.fillPoly(mask, [np.round(contour).astype(np.int32)], 1)
    yy, xx = np.ogrid[:h, :w]
    mask &= (((xx-iris_center[0])**2+(yy-iris_center[1])**2 <= iris_radius**2) &
             ((xx-pupil[0])**2+(yy-pupil[1])**2 <= (cfg['search_radius']*iris_radius)**2)).astype(np.uint8)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    binary = ((gray > cfg['gray_threshold']) & (mask > 0)).astype(np.uint8)
    # No fixed 3x3 opening: it erases real one-pixel glints at low resolution.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        if area < cfg['min_glint_area'] or area > max(1, cfg['max_glint_area_over_iris']*math.pi*iris_radius**2) or max(bw,bh)/min(bw,bh) > 3:
            continue
        ys, xs = np.where(labels == i)
        weights = gray[ys, xs].astype(float)
        center = [float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights))]
        # A centroid in a concave mask may fall outside the visible aperture.
        if cv2.pointPolygonTest(contour, tuple(center), False) <= 0 or math.dist(center,pupil) > cfg['search_radius']*iris_radius or math.dist(center,iris_center) > iris_radius:
            continue
        result['candidates'].append(dict(xy=center, area=area, peak=int(weights.max())))
    result['candidates'].sort(key=lambda c: (-c['peak'], c['xy'][1], c['xy'][0]))
    if len(result['candidates']) != 1:
        result['reason'] = 'no_glint' if not result['candidates'] else 'multiple_glints_primary_source_unknown'
    else:
        result.update(status='PROPOSAL', reflex=result['candidates'][0]['xy'], reason='primary_source_requires_review')
    return result, mask * 255


def biometric(eyes, orientation, cfg=QC):
    """OD/OS in an unmirrored camera frame, five explicitly defined features."""
    if orientation not in ('mirrored', 'unmirrored'):
        raise ValueError('orientation_not_verified')
    values, widths, radii = {}, {}, []
    for side in SIDES:
        e = eyes[side]; r = radius(e)
        if r is None or not point(e.get('pupil')) or not point(e.get('reflex')):
            raise ValueError('invalid_biometry')
        v = (np.asarray(e['reflex']) - np.asarray(e['pupil'])) / r
        if np.linalg.norm(v) > cfg['classifier_vector_limit']:
            raise ValueError('invalid_reflex_vector')
        contour = polygon(e.get('eyelid_contour'))
        if contour is None: raise ValueError('missing_eyelid_contour')
        anatomical = 'od' if (side == 'image_left') == (orientation == 'unmirrored') else 'os'
        if orientation == 'mirrored': v[0] *= -1
        values[anatomical] = v
        widths[anatomical] = float(np.ptp(contour[:,0])) / (2*r)
        radii.append(r)
    if abs(radii[0]-radii[1])/max(radii) > cfg['radius_asymmetry_limit']:
        raise ValueError('iris_radius_asymmetry')
    if widths['os'] <= 0: raise ValueError('invalid_canthus_ratio')
    return np.array([*values['od'], *values['os'], widths['od']/widths['os']], np.float32)
