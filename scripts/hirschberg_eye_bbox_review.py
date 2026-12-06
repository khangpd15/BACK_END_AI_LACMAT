"""Independent human bbox/QC review of 16 priority eyes; GT and CNN peaks hidden."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path,check_record
from research.hirschberg_localization.eye_crops import crop_eye

SNAPSHOT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/sampling_replication_seeds7_2026_v1/development_snapshot.json')
QUEUE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/localization_error_review_v1/analysis.json')
LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_eye_bbox_reviews_pilot_v1.jsonl')
DECISIONS=('current_crop_ok','needs_adjustment','uncertain')


def latest_eyes(path):
    rows={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row=json.loads(line);rows[row['relative_path'],row['eye']]=row
    return rows


def view_bbox(start,end,sx,sy,width,height):
    if sx<=0 or sy<=0:raise ValueError('Positive display scales required')
    xs=sorted((start[0]/sx,end[0]/sx));ys=sorted((start[1]/sy,end[1]/sy))
    return [max(0,min(width,math.floor(xs[0]))),max(0,min(height,math.floor(ys[0]))),
            max(0,min(width,math.ceil(xs[1]))),max(0,min(height,math.ceil(ys[1])))]


def bbox_errors(bbox,width,height,eye,orientation):
    if bbox is None:return ['Draw a proposed eye bbox, or select uncertain']
    if not isinstance(bbox,(list,tuple)) or len(bbox)!=4 or any(type(x) is not int for x in bbox):
        return ['BBox must contain four integer source coordinates']
    x0,y0,x1,y1=bbox
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):return ['BBox outside image or empty']
    if x1-x0<8 or y1-y0<8:return ['BBox too small: include the visible eye and margin']
    if eye not in ('od','os') or orientation not in ('unmirrored','mirrored'):return ['Unverified eye/orientation']
    left=(eye=='od')==(orientation=='unmirrored')
    if ((x0+x1)/2 < width//2)!=left:return ['BBox center is in the other anatomical eye half']
    return []


def build_record(row,eye,bbox,decision,annotator,notes,width,height,old_bbox):
    if decision not in DECISIONS:raise ValueError('Choose current crop QC status')
    if not annotator.strip():raise ValueError('Enter reviewer name/ID')
    if bbox is not None or decision!='uncertain':
        errors=bbox_errors(bbox,width,height,eye,row['orientation'])
        if errors:raise ValueError('; '.join(errors))
    if decision=='uncertain' and not notes.strip():raise ValueError('Record why crop is uncertain')
    # Diagnostics recorded after the human rectangle is chosen, never used to move it.
    inclusion={}
    for kind in ('pupil','reflex'):
        point=row['points'][eye+'_'+kind]
        xy=point['xy']
        inclusion[kind]=(bbox[0]<=xy[0]<bbox[2] and bbox[1]<=xy[1]<bbox[3]) if bbox is not None and point['visibility']=='visible' else None
    return {'schema_version':1,'relative_path':row['relative_path'],'eye':eye,'subject_id':row['subject_id'],
            'split':row['split'],'orientation':row['orientation'],'image_sha256':row['image_sha256'],
            'source_size':[width,height],'coordinate_space':'stored_source_pixels','bbox_xyxy':bbox,
            'current_half_bbox_xyxy':list(old_bbox),'current_crop_qc':decision,'annotator':annotator.strip(),
            'notes':notes.strip(),'timestamp':datetime.now(timezone.utc).isoformat(),
            'bbox_method':'human_visible_eye_anatomy_no_gt_or_cnn_display','gt_centers_displayed':False,
            'cnn_predictions_displayed':False,'center_annotations_modified':False,'gt_centers_inside_bbox':inclusion,
            'training_crop_modified':False,'decision':'reviewed'}


def load_batch():
    rows=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    by_path={r['relative_path']:r for r in rows}
    priority=json.loads(QUEUE.read_text(encoding='utf-8'))['top16']
    assert len(priority)==16 and len({(q['image'],q['eye']) for q in priority})==16
    batch=[]
    for q in priority:
        row=by_path[q['image']]
        assert row['split'] in ('train','val') and row['subject_id']==q['subject_id']
        assert not check_record(row),row['relative_path']
        batch.append((row,q['eye']))
    reviewed=latest_eyes(LOG)
    for row,eye in batch:
        old=reviewed.get((row['relative_path'],eye))
        if old:
            assert old['image_sha256']==row['image_sha256'] and old['subject_id']==row['subject_id']
    return batch,[(row,eye) for row,eye in batch if (row['relative_path'],eye) not in reviewed]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--smoke-ui',action='store_true')
    args=parser.parse_args()
    batch,pending=load_batch()
    if args.check:
        print(json.dumps({'priority_eyes':len(batch),'images':len({r['relative_path'] for r,e in batch}),
                          'pending_eyes':len(pending),'train_eyes':sum(r['split']=='train' for r,e in batch),
                          'val_eyes':sum(r['split']=='val' for r,e in batch),'test':0,'gt_hidden':True,'log':str(LOG)}));return
    if not pending:print('All priority eyes reviewed');return
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import Image,ImageTk
    window=tk.Tk();window.title('Hirschberg - EYE BBOX QC - GT/CNN hidden')
    window.geometry('1160x740')
    if args.smoke_ui:window.withdraw()
    caption=tk.StringVar();status=tk.StringVar()
    ttk.Label(window,textvariable=caption).pack(pady=5)
    ttk.Label(window,text='Drag a rectangle around the selected visible EYE + a small margin, including both corners. Do not draw iris/pupil boundaries.').pack()
    ttk.Label(window,text='Blue dashed = current half crop. Green = your proposed eye bbox. GT centers and CNN predictions are hidden and cannot be changed.').pack()
    canvas=tk.Canvas(window,width=1120,height=410,bg='#171a20');canvas.pack(pady=5)
    decision=tk.StringVar(value='')
    bar=ttk.Frame(window);bar.pack()
    for key,label in (('current_crop_ok','Current half crop OK'),('needs_adjustment','Current half crop needs adjustment'),('uncertain','Uncertain / cannot define reliable eye bbox')):
        ttk.Radiobutton(bar,text=label,value=key,variable=decision).pack(side='left',padx=6)
    annotator=tk.StringVar();notes=tk.StringVar()
    ttk.Label(window,text='Reviewer name/ID').pack();ttk.Entry(window,textvariable=annotator,width=35).pack()
    ttk.Label(window,text='Notes (required for uncertain; e.g. cut eyelid, blur, distorted aspect ratio)').pack()
    ttk.Entry(window,textvariable=notes,width=140).pack()
    ttk.Label(window,textvariable=status).pack(pady=5)
    state={'index':0,'bbox':None,'start':None}
    def render():
        image=state['image'];factor=min(1120/image.width,410/image.height)
        w,h=max(1,round(image.width*factor)),max(1,round(image.height*factor))
        state['sx'],state['sy']=w/image.width,h/image.height
        state['photo']=ImageTk.PhotoImage(image.resize((w,h)))
        canvas.delete('all');canvas.create_image(0,0,anchor='nw',image=state['photo'])
        x0,y0,x1,y1=state['old_bbox'];sx,sy=state['sx'],state['sy']
        canvas.create_rectangle(x0*sx,y0*sy,x1*sx,y1*sy,outline='#4ea5ff',dash=(7,4),width=2)
        if state['bbox']:
            x0,y0,x1,y1=state['bbox']
            canvas.create_rectangle(x0*sx,y0*sy,x1*sx,y1*sy,outline='lime',width=2)
            status.set(f'Source bbox: {state["bbox"]}; {x1-x0} x {y1-y0} px')
        else:status.set('No proposed bbox. Drag to select; uncertain can be saved without a bbox.')
    def load():
        row,eye=pending[state['index']]
        with Image.open(image_path(row['relative_path'])) as im:state['image']=im.convert('RGB')
        _,transform=crop_eye(state['image'],eye,row['orientation'])
        state.update(row=row,eye=eye,bbox=None,start=None,old_bbox=transform['bbox'])
        decision.set('');notes.set('')
        caption.set(f'{state["index"]+1}/{len(pending)} EYES | {eye.upper()} | {row["split"]} | {Path(row["relative_path"]).name} | {row["orientation"]}')
        render()
    def start(event):state['start']=(event.x,event.y)
    def drag(event):
        if state['start'] is not None:
            state['bbox']=view_bbox(state['start'],(event.x,event.y),state['sx'],state['sy'],state['image'].width,state['image'].height)
            render()
    canvas.bind('<Button-1>',start);canvas.bind('<B1-Motion>',drag);canvas.bind('<ButtonRelease-1>',lambda event:(drag(event),state.update(start=None)))
    def advance():
        if state['index']+1==len(pending):
            messagebox.showinfo('Completed','Priority bbox/QC batch saved. Training crops and centers remain unchanged.');window.destroy()
        else:state['index']+=1;load()
    def save():
        try:
            if sha(image_path(state['row']['relative_path']))!=state['row']['image_sha256']:raise ValueError('Source image changed')
            record=build_record(state['row'],state['eye'],state['bbox'],decision.get(),annotator.get(),notes.get(),state['image'].width,state['image'].height,state['old_bbox'])
            record.update(snapshot_sha256=sha(SNAPSHOT),queue_sha256=sha(QUEUE))
        except ValueError as exc:messagebox.showerror('Review incomplete',str(exc));return
        LOG.parent.mkdir(parents=True,exist_ok=True)
        with LOG.open('a',encoding='utf-8') as handle:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        advance()
    buttons=ttk.Frame(window);buttons.pack()
    ttk.Button(buttons,text='Save QC / next eye',command=save).pack(side='left',padx=5)
    ttk.Button(buttons,text='Skip without saving',command=advance).pack(side='left',padx=5)
    ttk.Button(buttons,text='Clear proposed bbox',command=lambda:(state.update(bbox=None),render())).pack(side='left',padx=5)
    def preview():
        try:
            errors=bbox_errors(state['bbox'],state['image'].width,state['image'].height,state['eye'],state['row']['orientation'])
            if errors:raise ValueError('; '.join(errors))
        except ValueError as exc:messagebox.showerror('Preview',str(exc));return
        top=tk.Toplevel(window);top.title('Proposed eye crop - original pixels, no GT')
        crop=state['image'].crop(state['bbox']);crop.thumbnail((800,450))
        photo=ImageTk.PhotoImage(crop);label=ttk.Label(top,image=photo);label.image=photo;label.pack()
    ttk.Button(buttons,text='Preview proposed crop',command=preview).pack(side='left',padx=5)
    load()
    if args.smoke_ui:
        window.update_idletasks();print(json.dumps({'gui_constructed':True,'pending_eyes':len(pending),'gt_hidden':True,'records_written':False}));window.destroy();return
    window.mainloop()


if __name__=='__main__':main()
