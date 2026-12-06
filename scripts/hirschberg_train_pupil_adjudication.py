"""Human train-only bbox/pupil proposals, GT/CNN hidden; no automatic application."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from scripts.report_hirschberg_train_pupil_qc import DEST
from scripts.hirschberg_eye_bbox_review import bbox_errors

QUEUE=DEST/'adjudication_queue.json'
LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_train_pupil_adjudication_v1.jsonl')


def proposal_record(row,crop_action,bbox,pupil_action,xy,reviewer,notes,queue_hash):
    if not reviewer.strip() or not notes.strip():raise ValueError('Enter reviewer and reason for decision')
    width,height=row['source_size']
    if row['needs_crop_adjudication']:
        if crop_action not in ('new_bbox','keep_current','uncertain'):raise ValueError('Choose crop decision')
        if crop_action=='new_bbox':
            errors=bbox_errors(bbox,width,height,row['eye'],row['orientation'])
            if errors:raise ValueError('; '.join(errors))
        else:bbox=None
    else:
        if crop_action!='not_requested':raise ValueError('Crop not requested')
        bbox=None
    if row['needs_pupil_adjudication']:
        if pupil_action not in ('visible','occluded','not_visible','keep_existing'):raise ValueError('Choose pupil decision')
        if pupil_action=='visible':
            if not isinstance(xy,(tuple,list)) or len(xy)!=2:raise ValueError('Click pupil center')
            x0,y0,x1,y1=row['crop_transform']['bbox']
            if not all(isinstance(v,(int,float)) for v in xy) or not (x0<=xy[0]<x1 and y0<=xy[1]<y1):raise ValueError('Point must be inside selected anatomical half')
        else:xy=None
    else:
        if pupil_action!='not_requested':raise ValueError('Pupil not requested')
        xy=None
    return {'relative_path':row['image'],'subject_id':row['subject_id'],'eye':row['eye'],'split':'train','image_sha256':row['image_sha256'],
            'source_size':row['source_size'],'coordinate_space':'stored_source_pixels','orientation':row['orientation'],
            'queue_sha256':queue_hash,'reviewer':reviewer.strip(),'notes':notes.strip(),'timestamp':datetime.now(timezone.utc).isoformat(),
            'crop_action':crop_action,'proposed_bbox_xyxy':bbox,'pupil_action':pupil_action,'proposed_pupil_xy':xy,
            'GT_displayed':False,'CNN_displayed':False,'previous_annotation_exposure_possible':True,
            'decision':'proposal_only','annotations_modified':False,'training_crop_modified':False,'applied_to_training':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--smoke-ui',action='store_true');a=p.parse_args()
    queue=json.loads(QUEUE.read_text(encoding='utf-8'));qhash=sha(QUEUE);assert all(r['split']=='train' for r in queue)
    reviewed={}
    if LOG.exists():
        for line in LOG.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line);assert r['queue_sha256']==qhash;reviewed[r['relative_path'],r['eye']]=r
    pending=[r for r in queue if (r['image'],r['eye']) not in reviewed]
    if a.check:print(json.dumps({'queue_eyes':len(queue),'pending':len(pending),'crop_requested':sum(r['needs_crop_adjudication'] for r in queue),
                                'pupil_requested':sum(r['needs_pupil_adjudication'] for r in queue),'log':str(LOG),'applied':False}));return
    if not pending:print('All proposals recorded; not applied to train');return
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import Image,ImageTk
    w=tk.Tk();w.title('Hirschberg TRAIN adjudication - 19 eyes - GT hidden');w.geometry('1140x770')
    if a.smoke_ui:w.withdraw()
    caption=tk.StringVar();instructions=tk.StringVar();status=tk.StringVar();reviewer=tk.StringVar();notes=tk.StringVar();choice=tk.StringVar()
    ttk.Label(w,textvariable=caption).pack(pady=6);ttk.Label(w,textvariable=instructions).pack()
    canvas=tk.Canvas(w,width=1100,height=440,bg='#171a20');canvas.pack(pady=5)
    bar=ttk.Frame(w);bar.pack();ttk.Label(w,textvariable=status).pack()
    fields=ttk.Frame(w);fields.pack(pady=6);ttk.Label(fields,text='Reviewer:').pack(side='left');ttk.Entry(fields,textvariable=reviewer,width=20).pack(side='left')
    ttk.Label(fields,text=' Notes/reason (required):').pack(side='left');ttk.Entry(fields,textvariable=notes,width=90).pack(side='left')
    ttk.Label(w,text='Original pupil/reflex and CNN hidden. Do NOT click iris center. Visibility flags avoid forced guesses. Saved proposals do not change training.').pack()
    state={'index':0,'bbox':None,'xy':None,'start':None}
    def render():
        row=state['row'];x0,y0,x1,y1=row['crop_transform']['bbox'];crop=state['image'].crop((x0,y0,x1,y1))
        factor=min(1100/crop.width,440/crop.height);cw,ch=max(1,round(crop.width*factor)),max(1,round(crop.height*factor))
        state.update(sx=cw/crop.width,sy=ch/crop.height,x0=x0,y0=y0)
        state['photo']=ImageTk.PhotoImage(crop.resize((cw,ch)));canvas.delete('all');canvas.create_image(0,0,anchor='nw',image=state['photo'])
        sx,sy=state['sx'],state['sy']
        if state['bbox']:
            l,t,r,b=state['bbox'];canvas.create_rectangle((l-x0)*sx,(t-y0)*sy,(r-x0)*sx,(b-y0)*sy,outline='cyan',width=2)
        if state['xy']:
            x,y=state['xy'];x=(x-x0)*sx;y=(y-y0)*sy;canvas.create_line(x-6,y,x+6,y,fill='lime',width=2);canvas.create_line(x,y-6,x,y+6,fill='lime',width=2)
        status.set(f'Source bbox: {state["bbox"]} | Proposed pupil: {state["xy"]}')
    def stage(name):
        state['stage']=name;choice.set('')
        for child in bar.winfo_children():child.destroy()
        options=('new_bbox','keep_current','uncertain') if name=='crop' else ('visible','occluded','not_visible','keep_existing')
        for opt in options:ttk.Radiobutton(bar,text=opt,value=opt,variable=choice).pack(side='left',padx=8)
        instructions.set('CROP: drag bbox around visible eye + margin. Keep source orientation; do not rotate.' if name=='crop' else 'PUPIL: choose visible and click the center of the PUPIL. Use occluded/not_visible if center cannot be located.')
        r=state['row'];caption.set(f'{state["index"]+1}/{len(pending)} | {r["eye"].upper()} | {Path(r["image"]).name} | {name.upper()} | source orientation')
        render()
    def load():
        r=pending[state['index']];assert sha(image_path(r['image']))==r['image_sha256']
        with Image.open(image_path(r['image'])) as im:state['image']=im.convert('RGB')
        state.update(row=r,bbox=None,xy=None,start=None,crop_action='not_requested',pupil_action='not_requested');notes.set('')
        stage('crop' if r['needs_crop_adjudication'] else 'pupil')
    def coordinate(event):return [state['x0']+event.x/state['sx'],state['y0']+event.y/state['sy']]
    def click(event):
        if state['stage']=='crop':state['start']=coordinate(event);choice.set('new_bbox')
        else:state['xy']=coordinate(event);choice.set('visible');render()
    def drag(event):
        if state['stage']=='crop' and state['start'] is not None:
            a=state['start'];b=coordinate(event);state['bbox']=[math.floor(min(a[0],b[0])),math.floor(min(a[1],b[1])),math.ceil(max(a[0],b[0])),math.ceil(max(a[1],b[1]))];render()
    import math
    canvas.bind('<Button-1>',click);canvas.bind('<B1-Motion>',drag);canvas.bind('<ButtonRelease-1>',lambda event:(drag(event),state.update(start=None)))
    def advance():
        if state['index']+1==len(pending):messagebox.showinfo('Done','Proposals saved separately. Labels/crops unchanged.');w.destroy()
        else:state['index']+=1;load()
    def save():
        try:
            r=state['row']
            if state['stage']=='crop':
                selected=choice.get()
                if selected not in ('new_bbox','keep_current','uncertain'):raise ValueError('Choose crop decision')
                if selected=='new_bbox':
                    errors=bbox_errors(state['bbox'],*r['source_size'],r['eye'],r['orientation'])
                    if errors:raise ValueError('; '.join(errors))
                state['crop_action']=selected
                if r['needs_pupil_adjudication']:stage('pupil');return
            else:state['pupil_action']=choice.get()
            record=proposal_record(r,state['crop_action'],state['bbox'],state['pupil_action'],state['xy'],reviewer.get(),notes.get(),qhash)
            assert sha(QUEUE)==qhash and sha(image_path(r['image']))==r['image_sha256']
            with LOG.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            advance()
        except ValueError as e:messagebox.showerror('Incomplete proposal',str(e))
    ttk.Button(w,text='Save stage / next',command=save).pack(pady=7);ttk.Button(w,text='Skip without saving',command=advance).pack()
    load()
    if a.smoke_ui:w.update_idletasks();print(json.dumps({'gui_constructed':True,'pending':len(pending),'records_written':False}));w.destroy();return
    w.mainloop()


if __name__=='__main__':main()
