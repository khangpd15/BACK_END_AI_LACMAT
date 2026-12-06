"""Read-only crop/head/geometry audit of frozen predictions; no training or label edits."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, latest, image_path, check_record
from research.hirschberg_localization.eye_crops import crop_eye, to_crop, to_source, crop_conflicts
from research.hirschberg_localization.geometry import radius_from_endpoints, summarize
from scripts.hirschberg_localizer import prepare, inverse


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if value == '': row[key] = None
            elif value in ('True', 'False'): row[key] = value == 'True'
            elif value.startswith(('[', '{')): row[key] = json.loads(value)
            else:
                try: row[key] = float(value)
                except ValueError: pass
    return rows


def heat_xy(xy, transform, letterbox):
    if xy is None: return None
    x, y = to_crop(xy, transform)
    sx, sy, left, top = letterbox
    return [x*sx+left, y*sy+top]


def point_error(predicted, truth, visibility):
    return math.dist(predicted, truth) if visibility == 'visible' else None


def paired_errors(pupil, reflex, truth_pupil, truth_reflex):
    ep = [a-b for a, b in zip(pupil, truth_pupil)]
    er = [a-b for a, b in zip(reflex, truth_reflex)]
    error = [b-a for a, b in zip(ep, er)]
    p2, r2 = sum(x*x for x in ep), sum(x*x for x in er)
    dot = sum(a*b for a, b in zip(ep, er))
    v2 = sum(x*x for x in error)
    assert math.isclose(v2, p2+r2-2*dot, abs_tol=1e-8, rel_tol=1e-12)
    true_vector = [b-a for a, b in zip(truth_pupil, truth_reflex)]
    pred_vector = [b-a for a, b in zip(pupil, reflex)]
    correct = math.dist(pupil, truth_pupil)+math.dist(reflex, truth_reflex)
    swapped = math.dist(pupil, truth_reflex)+math.dist(reflex, truth_pupil)
    return dict(pupil_error_xy=ep, reflex_error_xy=er, vector_error=math.sqrt(v2),
                pupil_mse=p2, reflex_mse=r2, error_dot=dot, vector_mse=v2,
                zero_vector_nonzero_gt=math.hypot(*pred_vector)<1e-8 and math.hypot(*true_vector)>=1e-8,
                swapped_assignment_gain=correct-swapped)


def nearest_grid_reference(pupil, reflex, transform, letterbox):
    """Nearest integer peak per GT center; a diagnostic, not a universal error floor."""
    points = [to_source(inverse([round(x) for x in heat_xy(p, transform, letterbox)], letterbox), transform)
              for p in (pupil, reflex)]
    return paired_errors(*points, pupil, reflex)['vector_error']


def head_tag(pupil_error, reflex_error):
    # Descriptive attribution, not a clinical/QC cutoff or proof of causality.
    if pupil_error > 2*reflex_error: return 'pupil_larger'
    if reflex_error > 2*pupil_error: return 'reflex_larger'
    return 'mixed'


def aggregate(rows):
    paired = [r for r in rows if r['paired']]
    scaled = [r for r in paired if r['normalized_vector_error'] is not None]
    result = {'eyes': len(rows), 'paired': len(paired), 'scaled': len(scaled)}
    for key in ('pupil_error', 'reflex_error', 'vector_error', 'vector_error_heat_px', 'normalized_vector_error'):
        result[key] = summarize([r[key] for r in rows if r[key] is not None])
    result['zero_vector_nonzero_gt'] = sum(r.get('zero_vector_nonzero_gt', False) for r in paired)
    result['head_tags'] = {tag: sum(r.get('head_tag') == tag for r in paired) for tag in ('pupil_larger', 'reflex_larger', 'mixed')}
    result['predicted_outside_crop'] = sum(not r[k+'_in_crop'] for r in rows for k in ('pupil', 'reflex'))
    if paired:
        result['mse_decomposition'] = {key: statistics.mean(r[key] for r in paired) for key in ('pupil_mse', 'reflex_mse', 'error_dot', 'vector_mse')}
        total = sum(r['vector_error'] for r in paired)
        result['top5_error_sum_fraction'] = sum(sorted((r['vector_error'] for r in paired), reverse=True)[:5])/total if total else 0
    return result


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists(): parser.error('New workspace output required')
    base = resolve_workspace_path(ROOT/'research/hirschberg_localization')
    replication = base/'runs/sampling_replication_seeds7_2026_v1'
    original_audit = base/'audits/added25_vector_regression_v2'
    protected = json.loads((replication/'protected_before.json').read_text(encoding='utf-8'))
    assert all(sha(resolve_workspace_path(ROOT/p)) == digest for p, digest in protected.items())
    for folder in (replication, original_audit):
        for path in folder.rglob('*'):
            if path.is_file(): protected[path.relative_to(ROOT).as_posix()] = sha(path)
    # Cached baseline is tied to the original audit's frozen checkpoint hash.
    baseline = 'research/hirschberg_localization/runs/eye_crop_192_v1/best.pt'
    audit_before = json.loads((original_audit/'protected_before.json').read_text(encoding='utf-8'))
    assert sha(resolve_workspace_path(ROOT/baseline)) == audit_before[baseline] == protected[baseline]
    completion = json.loads((replication/'completion.json').read_text(encoding='utf-8'))
    assert completion['completed_steps_per_case'] == 1120 and not completion['protected_changes']
    snapshot = json.loads((replication/'development_snapshot.json').read_text(encoding='utf-8'))
    assert len(snapshot) == 157 and all(r['split'] in ('train', 'val') for r in snapshot)
    scales_path = resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    protocol = json.loads((replication/'protocol.json').read_text(encoding='utf-8'))
    assert sha(scales_path) == protocol['scales_sha256']
    scales = latest(scales_path)
    from PIL import Image, ImageDraw
    metadata = {}
    roundtrips = []
    for row in snapshot:
        assert not check_record(row)
        with Image.open(image_path(row['relative_path'])) as source: image = source.convert('RGB')
        assert not crop_conflicts(row, image)
        scale = scales.get(row['relative_path'])
        for eye in ('od', 'os'):
            crop, transform = crop_eye(image, eye, row['orientation'])
            transform = {**transform, 'bbox': list(transform['bbox'])}
            _, letterbox = prepare(crop, 192)
            sx, sy, left, top = letterbox
            radius = None
            if scale and scale.get('decision') == 'accepted' and scale.get('image_sha256') == row['image_sha256'] and scale['scale_valid'].get(eye):
                radius = radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'), scale['iris_endpoints'].get(eye+'_iris_right'), image.width, image.height)
            p, r = (row['points'][eye+'_'+kind] for kind in ('pupil', 'reflex'))
            paired = p['visibility'] == r['visibility'] == 'visible'
            ph, rh = (heat_xy(point['xy'], transform, letterbox) if point['visibility'] == 'visible' else None for point in (p, r))
            for point in (p, r):
                if point['visibility'] == 'visible':
                    roundtrips.append(math.dist(point['xy'], to_source(inverse(heat_xy(point['xy'], transform, letterbox), letterbox), transform)))
            meta = dict(image=row['relative_path'], subject_id=row['subject_id'], eye=eye, split=row['split'],
                        source_group='added25_train' if row.get('source_relative_path') else row['relative_path'].split('/')[0],
                        orientation=row['orientation'], image_sha256=row['image_sha256'], source_size=list(image.size),
                        transform=transform, letterbox=letterbox, content_fraction=crop.width*sx*crop.height*sy/(192*192),
                        source_px_per_heat_px=math.sqrt(1/(sx*sy)), iris_radius=radius,
                        iris_diameter_heat_px=2*radius*math.sqrt(sx*sy) if radius else None,
                        gt_pupil=p['xy'], gt_reflex=r['xy'], gt_pupil_visibility=p['visibility'], gt_reflex_visibility=r['visibility'],
                        gt_pupil_heat=ph, gt_reflex_heat=rh, paired=paired,
                        gt_separation_heat_px=math.dist(ph, rh) if paired else None,
                        nearest_grid_vector_error=nearest_grid_reference(p['xy'], r['xy'], transform, letterbox) if paired else None)
            if paired:
                meta['gaussian_overlap_reference'] = math.exp(-meta['gt_separation_heat_px']**2/(4*2.5**2))
                meta['gt_margin_heat_px'] = min(min(x-left, left+crop.width*sx-1-x, y-top, top+crop.height*sy-1-y) for x,y in (ph,rh))
            else: meta.update(gaussian_overlap_reference=None, gt_margin_heat_px=None)
            metadata[(row['relative_path'], eye)] = meta
    assert max(roundtrips) < 1e-8
    cached = read_csv(original_audit/'all_development_per_eye.csv')
    assert len(cached) == 314
    cache = {(r['image'], r['eye']): r for r in cached}
    assert set(cache) == set(metadata)
    for key, meta in metadata.items():
        old = cache[key]
        assert old['gt_pupil'] == meta['gt_pupil'] and old['gt_reflex'] == meta['gt_reflex']
        assert old['gt_pupil_visibility'] == meta['gt_pupil_visibility'] and old['gt_reflex_visibility'] == meta['gt_reflex_visibility']
        assert old['eye_crop'] == meta['transform'] and old['letterbox'] == list(meta['letterbox'])
        assert old['iris_radius'] == meta['iris_radius']
    records = []
    def add_record(meta, model, seed, role, p, r, pvis, rvis, soft_gap=None):
        record = {**meta, 'model': model, 'seed': seed, 'role': role, 'pupil': p, 'reflex': r,
                  'pupil_visibility': pvis, 'reflex_visibility': rvis,
                  'pupil_error': point_error(p, meta['gt_pupil'], meta['gt_pupil_visibility']),
                  'reflex_error': point_error(r, meta['gt_reflex'], meta['gt_reflex_visibility']),
                  'pupil_soft_argmax_gap': soft_gap}
        for kind, xy in (('pupil',p), ('reflex',r)):
            local = to_crop(xy, meta['transform'])
            width = meta['transform']['crop_width']
            height = meta['transform']['bbox'][3]-meta['transform']['bbox'][1]
            record[kind+'_in_crop'] = 0 <= local[0] < width and 0 <= local[1] < height
        if meta['paired']:
            record.update(paired_errors(p, r, meta['gt_pupil'], meta['gt_reflex']))
            sx, sy, *_ = meta['letterbox']
            ep, er = record['pupil_error_xy'], record['reflex_error_xy']
            record['vector_error_heat_px'] = math.hypot((er[0]-ep[0])*sx,(er[1]-ep[1])*sy)
            record['normalized_vector_error'] = record['vector_error']/meta['iris_radius'] if meta['iris_radius'] else None
            record['head_tag'] = head_tag(record['pupil_error'], record['reflex_error'])
        else:
            record.update({k: None for k in ('pupil_error_xy','reflex_error_xy','vector_error','pupil_mse','reflex_mse','error_dot','vector_mse','zero_vector_nonzero_gt','swapped_assignment_gain','vector_error_heat_px','normalized_vector_error','head_tag')})
        records.append(record)
        return record
    selected_meta = {k: m for k,m in metadata.items() if m['split']=='val' or m['source_group']=='added25_train'}
    assert len(selected_meta) == 96
    for key, meta in selected_meta.items():
        old = cache[key]
        add_record(meta, 'baseline', None, 'historical retained model', old['old_pupil'], old['old_reflex'], old['old_pupil_visibility'], old['old_reflex_visibility'])
    for name, split in (('per_eye_final.csv','val'), ('added_source_train_only.csv','train')):
        for row in read_csv(replication/'analysis'/name):
            meta = selected_meta[(row['image'], row['eye'])]
            assert meta['split'] == split and row['paired'] == meta['paired']
            assert row['gt_pupil'] == meta['gt_pupil'] and row['gt_reflex'] == meta['gt_reflex']
            seed = int(row['seed'])
            for alias, case in (('old','uniform'), ('new','cap10')):
                rec = add_record(meta, f'{case}_seed{seed}', seed, 'exploratory' if seed==42 else 'prespecified replication',
                                 row[alias+'_pupil'], row[alias+'_reflex'], row[alias+'_pupil_visibility'], row[alias+'_reflex_visibility'], row[alias+'_pupil_soft_argmax_gap'])
                if meta['paired']: assert abs(rec['vector_error']-row[alias+'_vector_error']) < 1e-8
    assert len(records) == 672
    models = sorted({r['model'] for r in records})
    summary = {split: {model: aggregate([r for r in records if r['split']==split and r['model']==model]) for model in models} for split in ('val','train')}
    assert abs(summary['val']['baseline']['vector_error']['mean']-4.027541280873932)<1e-8
    assert abs(summary['val']['baseline']['normalized_vector_error']['mean']-.15311126147135637)<1e-8
    metadata_groups = {}
    for group in sorted({(m['split'],m['source_group']) for m in metadata.values()}):
        items = [m for m in metadata.values() if (m['split'],m['source_group'])==group]
        metadata_groups['/'.join(group)] = {key: summarize([m[key] for m in items if m[key] is not None]) for key in
            ('content_fraction','source_px_per_heat_px','iris_diameter_heat_px','gt_separation_heat_px','gaussian_overlap_reference','gt_margin_heat_px','nearest_grid_vector_error')}
        metadata_groups['/'.join(group)].update(eyes=len(items), separation_under_1=sum(m['paired'] and m['gt_separation_heat_px']<1 for m in items),
            separation_under_sigma=sum(m['paired'] and m['gt_separation_heat_px']<2.5 for m in items))
    by_separation = {model: {label: aggregate([r for r in records if r['split']=='val' and r['model']==model and r['paired'] and (r['gt_separation_heat_px']<2.5)==small])
                            for label,small in (('under_sigma',True),('at_least_sigma',False))} for model in models}
    queue = []
    for key, meta in selected_meta.items():
        if not meta['paired']: continue
        items = [r for r in records if (r['image'],r['eye'])==key]
        replication_items = [r for r in items if r['seed'] in (7,2026)]
        rank_key = 'normalized_vector_error' if meta['iris_radius'] else 'vector_error_heat_px'
        queue.append({'image':key[0], 'eye':key[1], 'subject_id':meta['subject_id'], 'split':meta['split'],
                      'ranking_metric':rank_key, 'mean_replication_error':statistics.mean(r[rank_key] for r in replication_items),
                      'max_replication_error':max(r[rank_key] for r in replication_items),
                      'seed_variation_source_px':statistics.pstdev(r['vector_error'] for r in replication_items),
                      'pupil_larger_models':sum(r['head_tag']=='pupil_larger' for r in replication_items),
                      'zero_vector_models':sum(r['zero_vector_nonzero_gt'] for r in replication_items),
                      'action':'Review crop framing and pupil/reflex visual ambiguity; do not change GT automatically',
                      'diagnostic_scope':'train-only' if meta['split']=='train' else 'development validation'})
    selected = []
    for split, metric, limit in (('val','normalized_vector_error',8),('val','vector_error_heat_px',4),('train','vector_error_heat_px',4)):
        selected += sorted([q for q in queue if q['split']==split and q['ranking_metric']==metric], key=lambda q:q['mean_replication_error'], reverse=True)[:limit]
    assert len(selected) == 16
    out.mkdir(parents=True)
    (out/'overlays').mkdir()
    write_csv(out/'per_eye_models.csv', records)
    write_csv(out/'crop_metadata.csv', list(metadata.values()))
    write_csv(out/'review_queue.csv', sorted(queue, key=lambda q:(q['split'],q['ranking_metric'],-q['mean_replication_error'])))
    write_csv(out/'review_top16.csv', selected)
    for index, item in enumerate(selected,1):
        key = item['image'], item['eye']; meta = metadata[key]
        items = [r for r in records if (r['image'],r['eye'])==key]
        # Show the retained model and the worst new model; worst selection is diagnostic only.
        worst = max([r for r in items if r['seed'] in (7,2026)],key=lambda r:r['vector_error'])
        retained = next(r for r in items if r['model']=='baseline')
        with Image.open(image_path(item['image'])) as source:
            crop, transform = crop_eye(source.convert('RGB'),item['eye'],meta['orientation'])
        array, letterbox = prepare(crop,192)
        import numpy as np
        net_input = Image.fromarray(np.rint(array.transpose(1,2,0)*255).astype('uint8')).resize((384,384), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(net_input)
        for pred, color in ((meta,'yellow'),(retained,'cyan'),(worst,'red')):
            prefix = 'gt_' if pred is meta else ''
            xy = [heat_xy(pred[prefix+k],transform,letterbox) for k in ('pupil','reflex')]
            draw.line([tuple(2*v for v in point) for point in xy],fill=color,width=2)
            for kind, point in zip(('P','R'),xy):
                x,y = (2*v for v in point)
                draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
                draw.text((x+5,y+5),kind,fill=color,stroke_width=1,stroke_fill='black')
        crop.thumbnail((600,384))
        canvas = Image.new('RGB',(1000,470),'#15171c')
        canvas.paste(crop,(8,65));canvas.paste(net_input,(608,65))
        d = ImageDraw.Draw(canvas)
        d.text((8,8),f"{index:02d} {item['split']} {item['eye']} {Path(item['image']).name}",fill='white')
        d.text((8,26),f"Native canonical crop left | 192 input x2 right | GT yellow / retained cyan / {worst['model']} red",fill='white')
        d.text((8,44),f"Vector: retained {retained['vector_error']:.2f}px / worst {worst['vector_error']:.2f}px; P {worst['pupil_error']:.2f}px, R {worst['reflex_error']:.2f}px",fill='white')
        canvas.save(out/'overlays'/f"{index:02d}_{item['split']}_{item['eye']}.png")
        item['overlay'] = f"overlays/{index:02d}_{item['split']}_{item['eye']}.png"
    assert all(sha(resolve_workspace_path(ROOT/p))==digest for p,digest in protected.items())
    result = {'summary':summary,'crop_groups':metadata_groups,'by_separation':by_separation,'top16':selected,
              'checks':{'cached_gt_and_transforms_match':True,'cached_baseline_checkpoint_bound':True,
                        'max_coordinate_roundtrip_error':max(roundtrips),'crop_conflicts':0,'protected_count':len(protected),
                        'protected_changes':[],'test_evaluated':False,'trained':False,'classifier_modified':False},
              'source_code_sha256':{'scripts/audit_hirschberg_localization_errors.py':sha(Path(__file__))},
              'limitations':['Associations do not establish cause. 25 added images have no holdout or iris scale.',
                 'GT-guided visualization/statistics are diagnostics only; never use GT to crop inference.',
                 'Nearest-grid reference is not a universal vector error floor. Gaussian overlap assumes untruncated equal isotropic targets.',
                 'Visibility and INCONCLUSIVE need a separate, adequately sized evaluation; no clinical thresholds derived here.']}
    (out/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (out/'analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Phân tích crop / pupil / reflex sau đối chứng sampling','',
           'Phân tích read-only 672 dòng dự đoán: 7 model × (46 mắt validation + 50 mắt train nguồn mới). Chỉ dùng checkpoint cuối; baseline giữ nguyên. Không train, sửa GT hay dùng test.','',
           '## Validation: lỗi tâm và vector','',
           '| Model | Pupil px (44) | Reflex px (44) | Vector px (42) | / iris (29) | Pupil larger / paired | Zero vector sai |',
           '|---|---|---|---|---|---|---|']
    for model in models:
        s=summary['val'][model]
        lines.append('| '+' | '.join([model,*[f"{s[k]['mean']:.6f}" for k in ('pupil_error','reflex_error','vector_error','normalized_vector_error')],str(s['head_tags']['pupil_larger']),str(s['zero_vector_nonzero_gt'])])+' |')
    lines += ['', 'Pupil larger là quy ước mô tả: lỗi pupil > 2 × lỗi reflex, không phải cutoff clinical. MSE_vector = MSE_pupil + MSE_reflex − 2 × error dot; phân rã đầy đủ trong analysis.json.','',
              '## Crop và kích thước tín hiệu','',
              'Crop hiện tại chia đôi ảnh, không phải detector mắt. GT còn trong crop không chứng minh framing tốt; letterbox có thể dành phần lớn 192×192 cho nền hoặc padding.','',
              '| Nhóm | Mắt | Content fraction mean | Source px / heat px mean | Separation heat px median | Separation < 2.5 px | Iris diameter heat px median |',
              '|---|---|---|---|---|---|---|']
    for group,s in metadata_groups.items():
        val=lambda k,stat='mean':f"{s[k][stat]:.3f}" if s[k][stat] is not None else 'unknown'
        lines.append('| '+' | '.join([group,str(s['eyes']),val('content_fraction'),val('source_px_per_heat_px'),val('gt_separation_heat_px','median'),str(s['separation_under_sigma']),val('iris_diameter_heat_px','median')])+' |')
    lines += ['', 'Sigma GT hiện tại = 2.5 heatmap px. Gaussian overlap reference chỉ là chỉ báo độ gần hai target, không chứng minh model phải nhầm. Nearest-grid reference dùng làm diagnostic, không gọi là lower bound geometry.','',
              '## 25 ảnh mới: train-only','',
              '| Model | Pupil px | Reflex px | Vector px |','|---|---|---|---|']
    for model in models:
        s=summary['train'][model]
        lines.append('| '+' | '.join([model,*[f"{s[k]['mean']:.6f}" for k in ('pupil_error','reflex_error','vector_error')]])+' |')
    lines += ['', '25 ảnh mới đều dùng train và không có iris scale xác nhận. Không so normalized error cho nguồn mới hoặc tuyên bố generalization. Không suy nhãn bệnh.','',
              '## Queue review có thứ tự','',
              '16 mắt ưu tiên: 8 validation theo normalized error, 4 validation không scale theo heatmap error, 4 train nguồn mới theo heatmap error. Rank dùng mean của bốn nhánh seed 7/2026, không trộn pixel ảnh có resolution khác nhau. Seed 42 chỉ tham chiếu.','']
    for i,q in enumerate(selected,1):
        lines += [f"{i}. `{q['image']}` {q['eye']} — {q['diagnostic_scope']}, {q['ranking_metric']} mean={q['mean_replication_error']:.4f}.",f"   [Overlay]({q['overlay']})"]
    lines += ['', '## Hướng cải tiến có thể kiểm tra tiếp','',
              '- Review các mắt lỗi lớn: crop thiếu ngữ cảnh, tâm pupil khó thấy, reflex phụ, hoặc dự đoán trùng tâm. Không tự sửa annotation; giữ ca chưa chắc.','- Nếu cần crop sát hơn, dùng bbox do người review hoặc detector độc lập với bốn tâm GT. Ghi transform đầy đủ và đánh giá crop success trước khi train; không dùng tâm GT để tạo crop inference.','- Kiểm tra iris scale trên một tập con của nguồn mới trước khi so geometry chuẩn hóa; giữ unknown khi chưa chấm.','- Chưa thay model, architecture, loss, sigma hay thuật toán Hirschberg. Không tiếp tục tìm seed thuận lợi.','',
              f"{len(protected)} file bảo vệ không đổi. Crop conflicts=0 trong snapshot dùng train/val; roundtrip max={max(roundtrips):.3g}px. Cached GT, transform và metric baseline khớp. Các flag/rank chỉ hỗ trợ error analysis, không là chẩn đoán."]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'summary':summary,'crop_groups':metadata_groups,'checks':result['checks']},indent=2),flush=True)


if __name__ == '__main__': main()
