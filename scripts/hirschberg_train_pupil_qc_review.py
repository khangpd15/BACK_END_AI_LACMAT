"""Two-stage train-only pupil QC; separate log, no annotation/crop modifications."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from scripts.audit_hirschberg_train_pupil_qc import OUT,SNAPSHOT

LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_train_pupil_crop_label_qc_v1.jsonl')


def build_record(row,answers,reviewer,notes,queue_hash):
    choices={'crop_qc':('ok','suspect','uncertain'),'pupil_clarity':('clear','partly_hidden_or_blurred','not_discernible'),
             'image_orientation':('usual','rotated_or_unusual','uncertain'),'pupil_label_qc':('plausible','suspect','uncertain')}
    if not reviewer.strip():raise ValueError('Enter reviewer ID')
    if any(answers.get(k) not in options for k,options in choices.items()):raise ValueError('Complete both review stages')
    if any(v in ('suspect','uncertain','rotated_or_unusual','not_discernible') for v in answers.values()) and not notes.strip():raise ValueError('Explain suspected/uncertain cases in notes')
    return {'relative_path':row['image'],'subject_id':row['subject_id'],'eye':row['eye'],'split':'train','review_id':row['review_id'],
            'image_sha256':row['image_sha256'],'queue_sha256':queue_hash,'timestamp':datetime.now(timezone.utc).isoformat(),
            'reviewer':reviewer.strip(),'notes':notes.strip(),'answers':answers,'stage1_GT_hidden':True,'CNN_hidden':True,
            'previous_annotation_exposure_possible':True,'annotations_modified':False,'training_crop_modified':False,'decision':'qc_reviewed'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--smoke-ui',action='store_true');args=p.parse_args()
    queue=json.loads((OUT/'review_queue.json').read_text());qhash=sha(OUT/'review_queue.json')
    assert len(queue)==30 and len({r['subject_id'] for r in queue})==30 and all(r['split']=='train' for r in queue)
    assert sha(SNAPSHOT)==json.loads((OUT/'config.json').read_text())['snapshot_sha256']
    reviewed={}
    if LOG.exists():
        for line in LOG.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line);assert r['queue_sha256']==qhash;reviewed[r['relative_path'],r['eye']]=r
    pending=[r for r in queue if (r['image'],r['eye']) not in reviewed]
    if args.check:print(json.dumps({'queued':30,'pending':len(pending),'train_only':True,'log':str(LOG)}));return
    if not pending:print('All30 eyes reviewed. Labels/crops unchanged.');return
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import Image,ImageTk
    w=tk.Tk();w.title('Hirschberg TRAIN pupil crop-label QC (30 people)');w.geometry('1050x790')
    if args.smoke_ui:w.withdraw()
    state={'index':0,'stage':1};caption=tk.StringVar();note=tk.StringVar();reviewer=tk.StringVar()
    ttk.Label(w,textvariable=caption).pack(pady=6);canvas=tk.Canvas(w,width=980,height=445);canvas.pack()
    ttk.Label(w,text='Stage1: judge crop/pupil clarity before GT. Stage2: GT pupil GREEN / reflex ORANGE. CNN hidden. No relabeling.').pack()
    choices={'crop_qc':('ok','suspect','uncertain'),'pupil_clarity':('clear','partly_hidden_or_blurred','not_discernible'),
             'image_orientation':('usual','rotated_or_unusual','uncertain'),'pupil_label_qc':('plausible','suspect','uncertain')}
    variables={k:tk.StringVar() for k in choices};buttons={}
    for k,options in choices.items():
        bar=ttk.Frame(w);bar.pack();ttk.Label(bar,text=k+':').pack(side='left');buttons[k]=[]
        for option in options:
            b=ttk.Radiobutton(bar,text=option,value=option,variable=variables[k]);b.pack(side='left',padx=6);buttons[k].append(b)
    fields=ttk.Frame(w);fields.pack(pady=4);ttk.Label(fields,text='Reviewer ID:').pack(side='left');ttk.Entry(fields,textvariable=reviewer,width=20).pack(side='left')
    ttk.Label(fields,text=' Notes:').pack(side='left');ttk.Entry(fields,textvariable=note,width=85).pack(side='left')
    def render():
        r=pending[state['index']];assert sha(image_path(r['image']))==r['image_sha256']
        mode='blind' if state['stage']==1 else 'overlays'
        with Image.open(OUT/mode/f'{r["review_id"]:02}.png') as im:state['photo']=ImageTk.PhotoImage(im.copy())
        canvas.delete('all');canvas.create_image(0,0,anchor='nw',image=state['photo'])
        caption.set(f'{state["index"]+1}/{len(pending)} | {r["eye"].upper()} | {Path(r["image"]).name} | Stage{state["stage"]}')
        for k,bs in buttons.items():
            for b in bs:b.configure(state='normal' if (k=='pupil_label_qc')==(state['stage']==2) else 'disabled')
        action.configure(text='Lock stage1 / show GT' if state['stage']==1 else 'Save QC / next')
    def advance():
        if state['index']+1==len(pending):messagebox.showinfo('Done','QC log saved. Original annotations/crops unchanged.');w.destroy();return
        state['index']+=1;state['stage']=1;note.set('')
        for v in variables.values():v.set('')
        render()
    def save():
        try:
            if state['stage']==1:
                if any(not variables[k].get() for k in choices if k!='pupil_label_qc'):raise ValueError('Complete stage1 choices')
                state['stage']=2;render();return
            r=pending[state['index']];record=build_record(r,{k:v.get() for k,v in variables.items()},reviewer.get(),note.get(),qhash)
            assert sha(image_path(r['image']))==r['image_sha256'] and sha(OUT/'review_queue.json')==qhash
            with LOG.open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            advance()
        except ValueError as e:messagebox.showerror('Incomplete QC',str(e))
    action=ttk.Button(w,command=save);action.pack(pady=5);ttk.Button(w,text='Skip without saving',command=advance).pack()
    render()
    if args.smoke_ui:w.update_idletasks();print(json.dumps({'gui_constructed':True,'pending':len(pending),'records_written':False}));w.destroy();return
    w.mainloop()


if __name__=='__main__':main()
