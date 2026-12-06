"""Pupil-to-main-reflex geometry in stored source pixels; no clinical conversion."""
import math
import statistics


def vector(pupil, reflex, eye, orientation, radius=None):
    if pupil is None or reflex is None:
        return None
    if not all(math.isfinite(float(v)) for xy in (pupil, reflex) for v in xy):
        raise ValueError('Nonfinite coordinate')
    dx, dy = reflex[0]-pupil[0], reflex[1]-pupil[1]
    distance = math.hypot(dx, dy)
    sign = 1 if eye == 'od' else -1
    if orientation == 'mirrored':
        sign *= -1
    nasal = dx*sign if orientation in ('unmirrored', 'mirrored') else None
    valid_radius = isinstance(radius, (int, float)) and math.isfinite(radius) and radius > 0
    return {'dx_px': dx, 'dy_px': dy, 'distance_px': distance,
            'nasal_dx_px': nasal, 'angle_rad': math.atan2(dy, dx) if distance > 1e-8 else None,
            'dx_over_iris_radius': dx/radius if valid_radius else None,
            'dy_over_iris_radius': dy/radius if valid_radius else None,
            'nasal_dx_over_iris_radius': nasal/radius if valid_radius and nasal is not None else None,
            'distance_over_iris_radius': distance/radius if valid_radius else None,
            'physical_mm': None, 'clinical_angle_degrees': None}


def radius_from_endpoints(a, b, width, height):
    if a is None or b is None:
        return None
    if not all(len(p) == 2 and all(math.isfinite(float(v)) for v in p)
               and 0 <= p[0] < width and 0 <= p[1] < height for p in (a, b)):
        raise ValueError('Iris endpoints outside stored source image')
    if a[0] >= b[0]:
        raise ValueError('Select image-left endpoint before image-right endpoint')
    return math.dist(a, b)/2


def summarize(values):
    return {'count': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'p90': sorted(values)[min(len(values)-1, math.ceil(.9*len(values))-1)] if values else None}


def compare(row, prediction, radii=None):
    results = []
    for eye in ('od', 'os'):
        keys = (eye+'_pupil', eye+'_reflex')
        if not all(row['points'][k]['visibility'] == 'visible' for k in keys):
            continue
        radius = (radii or row.get('iris_radius_px', {})).get(eye)
        truth = vector(*(row['points'][k]['xy'] for k in keys), eye, row['orientation'], radius)
        predicted = vector(*(prediction[k]['peak_xy'] for k in keys), eye, row['orientation'], radius)
        ex, ey = predicted['dx_px']-truth['dx_px'], predicted['dy_px']-truth['dy_px']
        error = math.hypot(ex, ey)
        results.append({'image': row['relative_path'], 'eye': eye, 'class_label': row['class_label'],
                        'source': row['relative_path'].split('/')[0], 'truth': truth, 'prediction': predicted,
                        'dx_error_px': ex, 'dy_error_px': ey, 'vector_error_px': error,
                        'distance_error_px': abs(predicted['distance_px']-truth['distance_px']),
                        'vector_error_over_iris_radius': error/radius if truth['dx_over_iris_radius'] is not None else None,
                        'predicted_pair_visible': all(prediction[k]['visibility']=='visible' and prediction[k]['in_image'] for k in keys)})
    return results


def geometry_summary(details):
    return {'measurable_reference_eyes': len(details), 'vector_error_px': summarize([d['vector_error_px'] for d in details]),
            'absolute_dx_error_px': summarize([abs(d['dx_error_px']) for d in details]),
            'absolute_dy_error_px': summarize([abs(d['dy_error_px']) for d in details]),
            'distance_error_px': summarize([d['distance_error_px'] for d in details]),
            'vector_error_over_iris_radius': summarize([d['vector_error_over_iris_radius'] for d in details if d['vector_error_over_iris_radius'] is not None]),
            'predicted_visible_pair_count': sum(d['predicted_pair_visible'] for d in details)}
