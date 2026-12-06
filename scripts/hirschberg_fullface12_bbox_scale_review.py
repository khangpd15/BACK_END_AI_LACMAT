"""Two-stage proposal-assisted bbox and iris validity review; centers immutable."""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from research.hirschberg_localization.geometry import radius_from_endpoints
from scripts.hirschberg_eye_bbox_review import latest_eyes,bbox_errors,view_bbox

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/fullface12_annotation_qc_v1')
SPEC=BASE/'bbox_scale_batch_spec.json'
LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_fullface12_bbox_scale_reviews_v1.jsonl')


def record(row,eye,bbox,bbox_status,endpoints,scale_status,annotator,notes,width,height,candidate):
    if not annotator.strip():raise ValueError('Enter reviewer name/ID')
    if bbox_status not in ('accepted_proposal','adjusted','uncertain'):raise ValueError('Choose bbox decision')
    if bbox_status!='uncertain' or bbox is not None:
        errors=bbox_errors(bbox,width,height,eye,row['orientation'])
        if errors:raise ValueError('; '.join(errors))
    if bbox_status=='accepted_proposal' and bbox!=candidate:raise ValueError('Changed bbox must use adjusted status')
    if scale_status not in ('valid','invalid','uncertain'):raise ValueError('Choose iris scale decision')
    if (bbox_status=='uncertain' or scale_status=='uncertain') and not notes.strip():raise ValueError('Explain uncertain review in notes')
    radius=radius_from_endpoints(*endpoints,width,height) if scale_status=='valid' else None
    if scale_status=='valid' and radius is None:raise ValueError('Two visible iris endpoints required')
    return {'schema_version':1,'relative_path':row['relative_path'],'eye':eye,'subject_id':row['subject_id'],
            'image_sha256':row['image_sha256'],'orientation':row['orientation'],'split':row['split'],
            'source_size':[width,height],'coordinate_space':'stored_source_pixels','decision':'reviewed',
            'bbox_xyxy':copy.deepcopy(bbox),'proposal_bbox_xyxy':candidate,'bbox_status':bbox_status,
            'bbox_method':'human_review_of_independent_facemesh_proposal','centers_displayed_in_this_tool':False,
            'reviewer_previously_annotated_centers':True,'iris_endpoints_displayed_during_bbox_stage':False,
            'iris_endpoints':copy.deepcopy(endpoints),'original_iris_endpoints':[row['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right')],
            'scale_status':scale_status,'scale_valid':scale_status=='valid','iris_radius_px':radius,
            'annotator':annotator.strip(),'notes':notes.strip(),'timestamp':datetime.now(timezone.utc).isoformat(),
            'center_annotations_modified':False,'training_crop_modified':False}


def batch():
    spec=json.loads(SPEC.read_text())
    for p,h in spec['protected_inputs'].items():
        if sha(resolve_workspace_path(ROOT/p))!=h:raise ValueError('Frozen input changed: '+p)
    rows=[json.loads(l) for l in (BASE/'review_snapshot.jsonl').read_text().splitlines()]
    assert len(rows)==12 and len({r['subject_id'] for r in rows})==12
    proposals=json.loads((BASE/'per_eye_diagnostics.json').read_text())
    by_eye={(p['image'],p['eye']):p['proposal_bbox'] for p in proposals}
    all_items=[(r,e,by_eye[r['relative_path'],e]) for r in rows for e in ('od','os')]
    reviewed=latest_eyes(LOG)
    for r,e,_ in all_items:
        assert r['split']=='' and sha(image_path(r['relative_path']))==r['image_sha256']
        if (r['relative_path'],e) in reviewed:
            old=reviewed[r['relative_path'],e]
            assert old['image_sha256']==r['image_sha256'] and old['batch_spec_sha256']==sha(SPEC)
    return all_items,[item for item in all_items if (item[0]['relative_path'],item[1]) not in reviewed]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');parser.add_argument('--smoke-ui',action='store_true')
    args=parser.parse_args();items,pending=batch()
    if args.check:print(json.dumps({'images':12,'eyes':24,'pending':len(pending),'split_assigned':False,'centers_read_only':True,'log':str(LOG)}));return
    if not pending:print('All eyes reviewed');return
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import Image,ImageTk
    window=tk.Tk();window.title('Hirschberg FULLFACE12 - BBOX then IRIS VALIDITY');window.geometry('1160x730')
    if args.smoke_ui:window.withdraw()
    caption=tk.StringVar();instructions=tk.StringVar();ttk.Label(window,textvariable=caption).pack();ttk.Label(window,textvariable=instructions).pack()
    canvas=tk.Canvas(window,width=1120,height=420,bg='#202020');canvas.pack()
    box_status=tk.StringVar();scale_status=tk.StringVar();endpoint=tk.IntVar(value=0)
    bbox_bar=ttk.Frame(window);bbox_bar.pack()
    for key,label in (('accepted_proposal','BBox proposal OK'),('adjusted','BBox adjusted by reviewer'),('uncertain','BBox uncertain')):
        ttk.Radiobutton(bbox_bar,text=label,variable=box_status,value=key).pack(side='left',padx=8)
    iris_bar=ttk.Frame(window)
    for key,label in (('valid','Iris scale VALID'),('invalid','Iris scale INVALID'),('uncertain','Iris scale UNCERTAIN')):
        ttk.Radiobutton(iris_bar,text=label,variable=scale_status,value=key).pack(side='left',padx=8)
    endpoint_bar=ttk.Frame(window)
    for key,label in ((0,'Image-left iris edge'),(1,'Image-right iris edge')):ttk.Radiobutton(endpoint_bar,text=label,variable=endpoint,value=key).pack(side='left')
    annotator=tk.StringVar();notes=tk.StringVar();ttk.Label(window,text='Reviewer name/ID').pack();ttk.Entry(window,textvariable=annotator,width=35).pack()
    ttk.Label(window,text='Notes (required for uncertain)').pack();ttk.Entry(window,textvariable=notes,width=130).pack()
    state={'index':0}
    def render():
        roi=state['display_roi'];im=state['image'].crop(roi);factor=min(1120/im.width,420/im.height)
        w,h=max(1,round(im.width*factor)),max(1,round(im.height*factor));state['sx'],state['sy']=w/im.width,h/im.height
        state['photo']=ImageTk.PhotoImage(im.resize((w,h)));canvas.delete('all');canvas.create_image(0,0,anchor='nw',image=state['photo'])
        def rectangle(b,color):
            if b:canvas.create_rectangle((b[0]-roi[0])*state['sx'],(b[1]-roi[1])*state['sy'],(b[2]-roi[0])*state['sx'],(b[3]-roi[1])*state['sy'],outline=color,width=2)
        rectangle(state['candidate'],'orange');rectangle(state['bbox'],'lime')
        if state['stage']=='iris':
            for i,p in enumerate(state['endpoints']):
                if p is not None:
                    x,y=(p[0]-roi[0])*state['sx'],(p[1]-roi[1])*state['sy'];canvas.create_line(x-5,y,x+5,y,fill='cyan',width=2);canvas.create_text(x,y-12,text='left' if i==0 else 'right',fill='white')
    def load():
        row,eye,candidate=pending[state['index']]
        with Image.open(image_path(row['relative_path'])) as image:im=image.convert('RGB')
        a=row['eye_roi_source_xyxy'];dx=(a[2]-a[0])*.15;dy=(a[3]-a[1])*.5
        roi=[max(0,int(a[0]-dx)),max(0,int(a[1]-dy)),min(im.width,int(a[2]+dx)),min(im.height,int(a[3]+dy))]
        state.update(row=row,eye=eye,image=im,candidate=list(candidate),bbox=list(candidate),stage='bbox',start=None,display_roi=roi,
                     endpoints=copy.deepcopy([row['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right')]))
        box_status.set('');scale_status.set('');notes.set('');endpoint.set(0)
        bbox_bar.pack();iris_bar.pack_forget();endpoint_bar.pack_forget();button.configure(text='Confirm bbox / review iris')
        caption.set(f'{state["index"]+1}/{len(pending)} | {eye.upper()} | {Path(row["relative_path"]).name} | {row["orientation"]}')
        instructions.set('STAGE 1: review full eye + both corners + small margin. Orange proposal / green chosen. Drag to adjust. Centers/iris endpoints hidden.')
        render()
    def click(event):
        if state['stage']=='bbox':state['start']=(event.x,event.y)
        else:
            roi=state['display_roi'];x=event.x/state['sx']+roi[0];y=event.y/state['sy']+roi[1]
            if roi[0]<=x<roi[2] and roi[1]<=y<roi[3]:state['endpoints'][endpoint.get()]=[round(x,3),round(y,3)];render()
    def drag(event):
        if state['stage']=='bbox' and state['start'] is not None:
            roi=state['display_roi'];b=view_bbox(state['start'],(event.x,event.y),state['sx'],state['sy'],roi[2]-roi[0],roi[3]-roi[1])
            state['bbox']=[b[0]+roi[0],b[1]+roi[1],b[2]+roi[0],b[3]+roi[1]];box_status.set('adjusted');render()
    canvas.bind('<Button-1>',click);canvas.bind('<B1-Motion>',drag);canvas.bind('<ButtonRelease-1>',lambda event:(drag(event),state.update(start=None)))
    def advance():
        if state['index']+1==len(pending):messagebox.showinfo('Complete','Batch saved; centers and training pipeline unchanged.');window.destroy()
        else:state['index']+=1;load()
    def save():
        try:
            if state['stage']=='bbox':
                # Validate bbox decision without requiring iris yet. Never reject via GT containment.
                record(state['row'],state['eye'],state['bbox'],box_status.get(),state['endpoints'],'invalid',annotator.get(),notes.get(),state['image'].width,state['image'].height,state['candidate'])
                state['stage']='iris';bbox_bar.pack_forget();iris_bar.pack();endpoint_bar.pack();button.configure(text='Save eye review / next')
                instructions.set('STAGE 2: verify existing IRIS edges, not pupil edges. Choose VALID / INVALID / UNCERTAIN. Click selected edge only if it needs correction. Bbox is frozen.')
                render();return
            row=record(state['row'],state['eye'],state['bbox'],box_status.get(),state['endpoints'],scale_status.get(),annotator.get(),notes.get(),state['image'].width,state['image'].height,state['candidate'])
            if sha(image_path(row['relative_path']))!=row['image_sha256']:raise ValueError('Image changed')
            row['batch_spec_sha256']=sha(SPEC)
            LOG.parent.mkdir(parents=True,exist_ok=True)
            with LOG.open('a',encoding='utf-8') as handle:handle.write(json.dumps(row,ensure_ascii=False)+'\n')
        except ValueError as exc:messagebox.showerror('Review incomplete',str(exc));return
        advance()
    bar=ttk.Frame(window);bar.pack();button=ttk.Button(bar,command=save);button.pack(side='left',padx=5)
    ttk.Button(bar,text='Skip without saving',command=advance).pack(side='left',padx=5)
    load()
    if args.smoke_ui:window.update_idletasks();print(json.dumps({'gui_constructed':True,'pending':len(pending),'stage':'bbox','centers_hidden':True,'writes':False}));window.destroy();return
    window.mainloop()


if __name__=='__main__':main()
