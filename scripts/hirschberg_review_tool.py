"""Human review tool. Never upgrades an imported proposal automatically."""
import argparse
import copy
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, LOG, POINTS, VISIBILITY, latest, sha, check_record, image_path


def manifest_inventory(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    result, metadata = [], {}
    for row in rows:
        relative = row['relative_path']
        source = image_path(relative)
        if relative in metadata or not row.get('subject_id'):
            raise ValueError('Duplicate image or missing subject ID in manifest')
        if sha(source) != row['sha256']:
            raise ValueError('Manifest image changed: ' + relative)
        metadata[relative] = row
        result.append((source, row.get('class_label') or None))
    return result, metadata


def view_to_source(x, y, sx, sy, bbox):
    return [x / sx + bbox[0], y / sy + bbox[1]]


def annotation_errors(row, pending=False):
    errors = check_record(row)
    if pending:
        errors = [e for e in errors if e != 'split missing']
        bbox = row.get('eye_roi_source_xyxy')
        if not row.get('bilateral_eye_roi_confirmed') or not bbox:
            errors.append('Confirm a region containing both eyes before accepting')
        elif any(p['visibility'] == 'visible' and p['xy'] is not None and
                 not (bbox[0] <= p['xy'][0] < bbox[2] and bbox[1] <= p['xy'][1] < bbox[3])
                 for p in row['points'].values()):
            errors.append('Visible centers must be inside the confirmed eye region')
        if row.get('capture_view') not in ('frontal', 'off_axis'):
            errors.append('Review capture view: frontal or off_axis')
        if bbox:
            from PIL import Image
            try:
                with Image.open(image_path(row['relative_path'])) as image:
                    if image.height > image.width and bbox == [0, 0, image.width, image.height]:
                        errors.append('Portrait image: select a smaller region around both eyes')
            except OSError as exc:
                errors.append(str(exc))
    return errors


def inventory():
    result = []
    pedseye = {'esotropia': 'esotropia_patient_before', 'exotropia': 'exotropia_patient_before',
               'normal': 'normal_patient_minifest_after'}
    for folder in ('harschberg_data_detect', 'dataset_by_pedseye_manifest'):
        for label in ('esotropia', 'exotropia', 'normal'):
            directory = resolve_workspace_path(ROOT / folder / (pedseye[label] if folder == 'dataset_by_pedseye_manifest' else label + '_harschberg'))
            if directory.exists():
                result.extend((p, label) for p in sorted(directory.iterdir()) if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, default=LOG)
    parser.add_argument('--manifest', type=Path, help='Separate additional-image annotation batch; no split or disease label inferred')
    parser.add_argument('--check', action='store_true', help='Check available images without opening GUI')
    parser.add_argument('--smoke-ui', action='store_true', help='Construct GUI without saving reviews, then close')
    args = parser.parse_args()
    metadata = {}
    if args.manifest:
        if args.log.resolve() == LOG.resolve():
            parser.error('Manifest batch requires a separate --log to protect original reviews')
        images, metadata = manifest_inventory(args.manifest)
    else:
        images = inventory()
    if args.check:
        print(json.dumps({'images': len(images), 'reviews': len(latest(args.log)), 'log': str(args.log),
                          'known_disease_labels': sum(bool(label) for _, label in images), 'pending_split': bool(args.manifest)}))
        return
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk
    if not images:
        parser.error('No accepted source images found')
    proposals = {}
    old = resolve_workspace_path(ROOT / 'data/processed/hirschberg_manual_annotations.csv')
    if old.exists():
        for row in csv.DictReader(old.open(encoding='utf-8-sig')):
            proposals[row['relative_path']] = {k: [float(row[k + '_x']), float(row[k + '_y'])] for k in POINTS}
    window = tk.Tk()
    if args.smoke_ui:
        window.withdraw()
    window.title('Hirschberg - pupil / primary reflex HUMAN REVIEW')
    window.geometry('1200x850')
    title = tk.StringVar()
    ttk.Label(window, textvariable=title).pack()
    canvas = tk.Canvas(window, width=1100, height=400, background='#202020')
    canvas.pack()
    zoom = tk.Canvas(window, width=300, height=120, background='#202020')
    zoom.pack()
    fields = ttk.Frame(window)
    fields.pack()
    variables = {}
    for column, (key, choices) in enumerate((('subject_id', None), ('annotator', None),
        ('split', ('train', 'val', 'test')), ('orientation', ('unknown', 'unmirrored', 'mirrored')))):
        ttk.Label(fields, text=key).grid(row=0, column=column)
        variables[key] = tk.StringVar(value='unknown' if key == 'orientation' else '')
        widget = ttk.Entry(fields, textvariable=variables[key]) if choices is None else ttk.Combobox(fields, textvariable=variables[key], values=choices, state='readonly')
        widget.grid(row=1, column=column)
        if args.manifest and key in ('subject_id', 'split'):
            widget.configure(state='readonly' if key == 'subject_id' else 'disabled')
    roi_mode = tk.BooleanVar(value=False)
    roi_confirmed = tk.BooleanVar(value=False)
    capture_view = tk.StringVar(value='unknown')
    if args.manifest:
        roi_controls = ttk.Frame(window)
        roi_controls.pack()
        ttk.Checkbutton(roi_controls, text='Select eye region: drag around BOTH eyes', variable=roi_mode).pack(side='left')
        ttk.Checkbutton(roi_controls, text='Region contains both eyes', variable=roi_confirmed).pack(side='left')
        ttk.Label(roi_controls, text='Capture view').pack(side='left')
        ttk.Combobox(roi_controls, textvariable=capture_view, values=('unknown', 'frontal', 'off_axis'), state='readonly', width=12).pack(side='left')
    controls = ttk.Frame(window)
    controls.pack()
    selected = tk.StringVar(value=POINTS[0])
    scale_keys = ('od_iris_left', 'od_iris_right', 'os_iris_left', 'os_iris_right')
    visibility = {}
    for column, key in enumerate(POINTS):
        ttk.Radiobutton(controls, text=key, variable=selected, value=key).grid(row=0, column=column)
        visibility[key] = tk.StringVar(value='visible')
        ttk.Combobox(controls, textvariable=visibility[key], values=VISIBILITY, state='readonly', width=14).grid(row=1, column=column)
    reflex = {}
    for column, eye in enumerate(('od', 'os')):
        reflex[eye] = tk.StringVar(value='not_identified')
        ttk.Label(controls, text=eye + ' main light reflex').grid(row=2, column=column * 2)
        ttk.Combobox(controls, textvariable=reflex[eye], values=('identified', 'ambiguous', 'not_identified'), state='readonly').grid(row=3, column=column * 2)
    for column, key in enumerate(scale_keys):
        ttk.Radiobutton(controls, text=key + ' (optional)', variable=selected, value=key).grid(row=4, column=column)
    ttk.Label(window, text='Click selected pupil/reflex in image. Mouse wheel zooms around pointer. Verify anatomical OD/OS and source light.').pack()
    notes = tk.StringVar()
    ttk.Entry(window, textvariable=notes, width=120).pack()
    state = {'index': 0, 'points': {}, 'proposal': {}, 'photo': None, 'zoom': None}

    def render():
        bbox = state['bbox']
        im = state['image'].crop(bbox)
        scale = min(1100 / im.width, 400 / im.height)
        size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        state['sx'], state['sy'] = size[0] / im.width, size[1] / im.height
        state['photo'] = ImageTk.PhotoImage(im.resize(size))
        canvas.delete('all')
        canvas.create_image(0, 0, anchor='nw', image=state['photo'])
        for key, xy in state['points'].items():
            if xy is not None and (key in scale_keys or visibility[key].get() == 'visible'):
                x, y = (xy[0]-bbox[0]) * state['sx'], (xy[1]-bbox[1]) * state['sy']
                canvas.create_oval(x-4, y-4, x+4, y+4, outline='cyan' if 'pupil' in key else 'yellow', width=2)
                canvas.create_text(x+6, y-8, text=key, fill='white', anchor='w')

    def load():
        path, label = images[state['index']]
        relative = path.relative_to(ROOT).as_posix()
        state.update(path=path, relative=relative, label=label, image=Image.open(path).convert('RGB'),
                     proposal=copy.deepcopy(proposals.get(relative, {})))
        state['bbox'] = [0, 0, state['image'].width, state['image'].height]
        roi_mode.set(False)
        roi_confirmed.set(False)
        capture_view.set('unknown')
        previous = latest(args.log).get(relative)
        state['points'] = {k: state['proposal'].get(k) for k in POINTS}
        state['points'].update({k: None for k in scale_keys})
        for key in POINTS:
            visibility[key].set('visible')
        variables['subject_id'].set('')
        variables['split'].set('')
        variables['orientation'].set('unknown')
        if args.manifest:
            variables['subject_id'].set(metadata[relative]['subject_id'])
        for value in reflex.values():
            value.set('not_identified')
        notes.set('')
        if previous:
            state['proposal'] = previous['proposal']
            state['points'] = {k: previous['points'][k]['xy'] for k in POINTS}
            state['points'].update({k: previous.get('iris_endpoints', {}).get(k) for k in scale_keys})
            for k in POINTS:
                visibility[k].set(previous['points'][k]['visibility'])
            for k in variables:
                variables[k].set(previous.get(k, ''))
            for eye in reflex:
                reflex[eye].set(previous['reflex_status'][eye])
            notes.set(previous.get('notes', ''))
            state['bbox'] = previous.get('eye_roi_source_xyxy') or state['bbox']
            roi_confirmed.set(previous.get('bilateral_eye_roi_confirmed', False))
            capture_view.set(previous.get('capture_view', 'unknown'))
        title.set(f"{state['index']+1}/{len(images)} | {relative} | {label or 'DISEASE UNKNOWN'} | proposals are UNVERIFIED")
        render()

    def click(event):
        x, y = view_to_source(event.x, event.y, state['sx'], state['sy'], state['bbox'])
        if args.manifest and roi_mode.get():
            state['roi_start'] = [x, y]
            return
        if 0 <= x < state['image'].width and 0 <= y < state['image'].height:
            state['points'][selected.get()] = [round(x, 3), round(y, 3)]
            if selected.get() in visibility:
                visibility[selected.get()].set('visible')
            render()

    def magnify(event):
        x, y = view_to_source(event.x, event.y, state['sx'], state['sy'], state['bbox'])
        crop = state['image'].crop((x-30, y-12, x+30, y+12)).resize((300, 120))
        state['zoom'] = ImageTk.PhotoImage(crop)
        zoom.delete('all')
        zoom.create_image(0, 0, anchor='nw', image=state['zoom'])

    def end_roi(event):
        if not args.manifest or not roi_mode.get() or 'roi_start' not in state:
            return
        a = state.pop('roi_start')
        b = view_to_source(event.x, event.y, state['sx'], state['sy'], state['bbox'])
        w, h = state['image'].size
        bbox = [max(0, round(min(a[0], b[0]))), max(0, round(min(a[1], b[1]))),
                min(w, round(max(a[0], b[0]))), min(h, round(max(a[1], b[1])))]
        if bbox[2]-bbox[0] >= 10 and bbox[3]-bbox[1] >= 10:
            state['bbox'] = bbox
            roi_mode.set(False)
            roi_confirmed.set(False)
            render()

    def reset_roi():
        state['bbox'] = [0, 0, state['image'].width, state['image'].height]
        roi_confirmed.set(False)
        render()

    def move(delta):
        state['index'] = (state['index'] + delta) % len(images)
        load()

    def save(decision):
        import math
        radii = {}
        for eye in ('od', 'os'):
            a, b = state['points'][eye+'_iris_left'], state['points'][eye+'_iris_right']
            radii[eye] = math.dist(a, b)/2 if a is not None and b is not None and math.dist(a, b) > 0 else None
        row = {'schema_version': 1, 'relative_path': state['relative'], 'class_label': state['label'],
               'image_sha256': sha(state['path']), 'coordinate_space': 'stored_source_pixels',
               'timestamp': datetime.now(timezone.utc).isoformat(), 'decision': decision,
               'proposal': state['proposal'], 'proposal_method': 'legacy_manual_unverified' if state['proposal'] else 'none',
               'points': {k: {'xy': state['points'][k] if visibility[k].get() == 'visible' else None,
                              'visibility': visibility[k].get()} for k in POINTS},
               'reflex_status': {k: v.get() for k, v in reflex.items()}, 'iris_radius_px': radii,
               'iris_endpoints': {k: state['points'][k] for k in scale_keys},
               'scale_method': 'human_horizontal_iris_endpoints',
               'notes': notes.get(), **{k: v.get().strip() for k, v in variables.items()}}
        row['annotation_source'] = 'human_corrected' if any(row['points'][k]['xy'] != state['proposal'].get(k) for k in POINTS) else 'human_verified'
        if args.manifest:
            row.update(split='', subject_id=metadata[state['relative']]['subject_id'],
                       subject_id_scope=metadata[state['relative']]['subject_id_scope'],
                       class_label_status='known' if state['label'] else 'unknown',
                       training_eligible=False, dataset_status='annotation_pending_split_and_qc',
                       eye_roi_source_xyxy=state['bbox'], bilateral_eye_roi_confirmed=roi_confirmed.get(),
                       capture_view=capture_view.get(), manifest_sha256=sha(args.manifest),
                       cross_dataset_identity_status=metadata[state['relative']]['cross_dataset_identity_status'])
        if decision == 'accepted':
            errors = annotation_errors(row, pending=bool(args.manifest))
            if errors:
                messagebox.showerror('Review incomplete', '\n'.join(errors))
                return
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        move(1)

    canvas.bind('<Button-1>', click)
    canvas.bind('<ButtonRelease-1>', end_roi)
    canvas.bind('<MouseWheel>', magnify)
    for value in visibility.values():
        value.trace_add('write', lambda *_: render() if 'image' in state else None)
    buttons = ttk.Frame(window)
    buttons.pack()
    if args.manifest:
        ttk.Button(buttons, text='Show full image / reset region', command=reset_roi).pack(side='left')
    for text, command in (('Previous', lambda: move(-1)), ('Accept / save review', lambda: save('accepted')),
                          ('Reject / save reason', lambda: save('rejected')), ('Skip', lambda: move(1)),
                          ('Clear selected', lambda: (state['points'].update({selected.get(): None}), render()))):
        ttk.Button(buttons, text=text, command=command).pack(side='left')
    load()
    if args.smoke_ui:
        window.update_idletasks()
        print(json.dumps({'gui_constructed': True, 'images': len(images), 'source': state['relative'], 'reviews_written': False}))
        window.destroy()
        return
    window.mainloop()


if __name__ == '__main__':
    main()
