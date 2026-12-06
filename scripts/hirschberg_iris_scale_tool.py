"""Review optional iris scale only; existing pupil/reflex centers remain read-only."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest, readiness, image_path, sha
from research.hirschberg_localization.geometry import radius_from_endpoints

KEYS = ('od_iris_left', 'od_iris_right', 'os_iris_left', 'os_iris_right')


def select_batch(rows, limit):
    pools = {label: sorted((r for r in rows if r['class_label']==label),
                           key=lambda r: (r['split']!='val', r['relative_path']))
             for label in ('esotropia', 'exotropia', 'normal')}
    selected = []
    while any(pools.values()) and (not limit or len(selected)<limit):
        for pool in pools.values():
            if pool and (not limit or len(selected)<limit):
                selected.append(pool.pop(0))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, default=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    parser.add_argument('--log', type=Path, default=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    parser.add_argument('--limit', type=int, default=30, help='0 = all train/validation images')
    parser.add_argument('--smoke-ui', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows, gate = readiness(args.reviews)
    if not gate['ready']:
        parser.error(json.dumps(gate))
    if args.limit < 0:
        parser.error('limit must be >= 0')
    reviewed = latest(args.log)
    # Previously viewed test remains out of development annotation batch.
    batch = select_batch([r for r in rows if r['split'] in ('train', 'val') and r['relative_path'] not in reviewed], args.limit)
    if args.check:
        print(json.dumps({'batch':len(batch), 'train':sum(r['split']=='train' for r in batch),
                          'val':sum(r['split']=='val' for r in batch), 'test':0, 'scale_images_reviewed':len(reviewed)}))
        return
    if not batch:
        print('No remaining images in requested batch')
        return
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk
    window = tk.Tk()
    window.title('Hirschberg - IRIS SCALE ONLY - original centers are read-only')
    window.geometry('1120x680')
    if args.smoke_ui:
        window.withdraw()
    caption = tk.StringVar()
    ttk.Label(window, textvariable=caption).pack()
    canvas = tk.Canvas(window, width=1080, height=400, background='#202020')
    canvas.pack()
    selected = tk.StringVar(value=KEYS[0])
    bar = ttk.Frame(window)
    bar.pack()
    for key in KEYS:
        ttk.Radiobutton(bar, text=key, variable=selected, value=key).pack(side='left')
    valid = {eye:tk.BooleanVar(value=False) for eye in ('od', 'os')}
    for eye in valid:
        ttk.Checkbutton(window, text=eye.upper()+' iris scale is clearly measurable (otherwise leave unchecked)', variable=valid[eye]).pack()
    ttk.Label(window, text='Left/right = image coordinates. Click horizontal iris edges, NOT pupil edges. Cyan/yellow centers cannot be edited.').pack()
    annotator = tk.StringVar()
    notes = tk.StringVar()
    ttk.Label(window, text='Annotator').pack()
    ttk.Entry(window, textvariable=annotator, width=40).pack()
    ttk.Entry(window, textvariable=notes, width=120).pack()
    status = tk.StringVar()
    ttk.Label(window, textvariable=status).pack()
    state = {'index':0, 'points':{k:None for k in KEYS}}

    def render():
        im = state['image']
        scale = min(1080/im.width, 400/im.height)
        w,h = max(1,round(im.width*scale)),max(1,round(im.height*scale))
        state['sx'],state['sy'] = w/im.width,h/im.height
        state['photo'] = ImageTk.PhotoImage(im.resize((w,h)))
        canvas.delete('all')
        canvas.create_image(0,0,anchor='nw',image=state['photo'])
        for key, point in state['row']['points'].items():
            if point['visibility']=='visible':
                x,y=point['xy'][0]*state['sx'],point['xy'][1]*state['sy']
                canvas.create_oval(x-3,y-3,x+3,y+3,outline='cyan' if 'pupil' in key else 'yellow')
        for key,xy in state['points'].items():
            if xy is not None:
                x,y=xy[0]*state['sx'],xy[1]*state['sy']
                canvas.create_line(x-5,y,x+5,y,fill='lime',width=2)
                canvas.create_line(x,y-5,x,y+5,fill='lime',width=2)
                canvas.create_text(x+6,y-10,text=key,fill='lime',anchor='w')

    def load():
        row=batch[state['index']]
        with Image.open(image_path(row['relative_path'])) as im:
            state['image']=im.convert('RGB')
        state.update(row=row,points={k:None for k in KEYS})
        for v in valid.values():
            v.set(False)
        notes.set('')
        status.set('No radius recorded yet')
        caption.set(f"{state['index']+1}/{len(batch)} | {row['split']} | {row['relative_path']} | orientation: {row['orientation']}")
        render()

    def click(event):
        x,y=event.x/state['sx'],event.y/state['sy']
        if 0<=x<state['image'].width and 0<=y<state['image'].height:
            state['points'][selected.get()]=[round(x,3),round(y,3)]
            render()
            try:
                radii={eye:radius_from_endpoints(state['points'][eye+'_iris_left'],state['points'][eye+'_iris_right'],state['image'].width,state['image'].height) for eye in valid}
                status.set('Source pixel radius: '+str(radii))
            except ValueError as exc:
                status.set(str(exc))

    def next_image():
        if state['index']+1==len(batch):
            messagebox.showinfo('Batch complete','Scale batch reviewed; original centers unchanged.')
            window.destroy()
        else:
            state['index']+=1
            load()

    def save():
        if not annotator.get().strip():
            messagebox.showerror('Missing reviewer','Enter annotator name/ID')
            return
        radii={}
        try:
            for eye in valid:
                radius=radius_from_endpoints(state['points'][eye+'_iris_left'],state['points'][eye+'_iris_right'],state['image'].width,state['image'].height) if valid[eye].get() else None
                if valid[eye].get() and radius is None:
                    raise ValueError(eye+': two endpoints required when scale is valid')
                radii[eye]=radius
        except ValueError as exc:
            messagebox.showerror('Invalid scale',str(exc))
            return
        row={'relative_path':state['row']['relative_path'], 'image_sha256':state['row']['image_sha256'],
             'reviews_sha256':sha(args.reviews), 'timestamp':datetime.now(timezone.utc).isoformat(),
             'annotator':annotator.get().strip(), 'decision':'accepted', 'iris_endpoints':state['points'],
             'scale_valid':{eye:v.get() for eye,v in valid.items()}, 'iris_radius_px':radii,
             'scale_method':'human_horizontal_iris_endpoints', 'coordinate_space':'stored_source_pixels',
             'notes':notes.get(), 'center_annotations_modified':False}
        args.log.parent.mkdir(parents=True,exist_ok=True)
        with args.log.open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(row,ensure_ascii=False)+'\n')
        next_image()

    buttons=ttk.Frame(window)
    buttons.pack()
    ttk.Button(buttons,text='Save scale / next',command=save).pack(side='left')
    ttk.Button(buttons,text='Skip (no save)',command=next_image).pack(side='left')
    ttk.Button(buttons,text='Clear selected',command=lambda:(state['points'].update({selected.get():None}),render())).pack(side='left')
    canvas.bind('<Button-1>',click)
    load()
    if args.smoke_ui:
        window.update_idletasks()
        print(json.dumps({'gui_constructed':True,'batch':len(batch),'source':state['row']['relative_path'],'reviews_written':False}))
        window.destroy()
        return
    window.mainloop()


if __name__ == '__main__':
    main()
