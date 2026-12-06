"""Render scientific figures and numerical tables from the frozen introduction run."""
from app.workspace_paths import resolve_workspace_path
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=resolve_workspace_path(ROOT/'reports/introduction_20261015_v1'))
    args=ap.parse_args();run=args.run.resolve();figs=run/'figures';figs.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(run/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from matplotlib.patches import Circle,Ellipse
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.facecolor':'white','savefig.facecolor':'white'})
    rows=json.loads((run/'results.json').read_text(encoding='utf-8'))
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    def save(fig,name):
        fig.savefig(figs/name,dpi=160,bbox_inches='tight');plt.close(fig)
    def text(ax,value):ax.axis('off');ax.text(.03,.95,value,va='top',transform=ax.transAxes,wrap=True)
    # Original measured crops next to the runtime overlays, all selected cases.
    for start in range(0,len(rows),6):
        group=rows[start:start+6];fig,axs=plt.subplots(len(group),4,figsize=(15,2.1*len(group)),squeeze=False)
        for i,r in enumerate(group):
            folder=run/r['case_folder']
            for j,side in enumerate(('image_left','image_right')):
                for col,suffix in ((0,'crop'),(1,'combined')):
                    ax=axs[i,2*j+col];path=folder/f'{side}_{suffix}.png'
                    if path.exists():
                        with Image.open(path) as im:ax.imshow(im.convert('RGB'))
                        ax.axis('off')
                    else:text(ax,'ROI unavailable; no invented landmarks')
                    ax.set_title(f'{r["case_id"]} | {r["source_label"]} | {"L" if j==0 else "R"} {suffix}',fontsize=9)
        fig.suptitle('Actual dataset crops and AI overlays | L/R = stored image sides | AI proposals, not verified labels',y=1.005)
        fig.tight_layout();save(fig,f'contact_{start//6+1:02d}.png')
    examples=['C01','C02','C07','C10','C13','C15','C16']
    for r in rows:
        if r['case_id'] not in examples:continue
        fig,axs=plt.subplots(2,3,figsize=(14,6.8),gridspec_kw={'width_ratios':[1.2,1.2,1]})
        for i,side in enumerate(('image_left','image_right')):
            e=r['eyes'][side];m=e['measurement'];folder=run/r['case_folder']
            for j,suffix in enumerate(('crop','combined')):
                p=folder/f'{side}_{suffix}.png'
                if p.exists():
                    with Image.open(p) as im:axs[i,j].imshow(im.convert('RGB'))
                    axs[i,j].axis('off')
                else:text(axs[i,j],'ROI unavailable')
                axs[i,j].set_title(f'{side}: {suffix}')
            a=axs[i,2]
            if m:
                vx,vy=m['dx_R'],m['dy_R'];limit=max(.45,abs(vx)*1.25,abs(vy)*1.25)
                a.add_patch(Circle((0,0),1,fill=False,color='#aaaaaa',linestyle='--'))
                a.scatter([0],[0],color='#2463eb',label='pupil P')
                a.annotate('',xy=(vx,vy),xytext=(0,0),arrowprops={'arrowstyle':'->','color':'#e05252','lw':2})
                a.scatter([vx],[vy],color='#e05252',label='reflex F')
                a.axhline(0,color='#dddddd');a.axvline(0,color='#dddddd')
                a.set(xlim=(-limit,limit),ylim=(limit,-limit),aspect='equal',xlabel='dx / iris radius; +right',ylabel='dy / iris radius; +down')
                a.set_title(f'dx/R={vx:+.3f}; dy/R={vy:+.3f}\n|v|/R={m["distance_R"]:.3f}; R={m["radius_px"]:.2f}px',fontsize=10)
                a.legend(loc='lower left',fontsize=8)
            else:text(a,'Measurement unavailable')
        fig.suptitle(f'{r["case_id"]} | source label: {r["source_label"]} | runtime: INCONCLUSIVE\n'
                     'Vector is pupil-to-reflex in stored-image axes; anatomical sides and fixation unverified',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.91));save(fig,f'{r["case_id"]}_detail.png')
    # Conceptual schematic: one right eye (OD), mirror undone, nasal points right.
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    conditions=[((-.45,0),'Reflex temporal → possible inward eye deviation'),((.45,0),'Reflex nasal → possible outward eye deviation'),
                ((0,-.45),'Reflex superior → possible downward eye deviation'),((0,.45),'Reflex inferior → possible upward eye deviation')]
    for ax,((x,y),title) in zip(axs.flat,conditions):
        ax.add_patch(Ellipse((0,0),2.8,1.65,fill=False,color='#777777'))
        ax.add_patch(Circle((0,0),.7,fill=False,color='#22a57b',lw=2))
        ax.add_patch(Circle((0,0),.28,color='#1f2937'))
        ax.scatter([0],[0],color='#39a5ff',s=35,label='Pupil center')
        ax.scatter([x],[y],color='#e05252',s=65,label='Reflex')
        ax.annotate('',xy=(x,y),xytext=(0,0),arrowprops={'arrowstyle':'->','color':'#e05252','lw':2})
        ax.text(-1.35,1,'Temporal',ha='center');ax.text(1.35,1,'Nasal / nose',ha='center')
        ax.set(xlim=(-1.65,1.65),ylim=(1.25,-1.25),aspect='equal');ax.axis('off');ax.set_title(title,fontsize=11)
    fig.suptitle('Conceptual OD only, unmirrored | interpret relative to fixation/baseline\nNo numerical diagnostic threshold; physiological nasal reflex offset may occur',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.91));save(fig,'direction_principle.png')
    # Common and differential components: explicitly synthetic, not patient data.
    fig,axs=plt.subplots(1,3,figsize=(15,4.7))
    settings=[((.10,0),(-.10,0),'Symmetric nasal offsets can yield D ≠ 0'),((.25,.10),(.25,.10),'Common shift: D = 0 is not proof of normal'),
              ((.12,.04),(.38,.04),'Same direction can coexist with large difference')]
    for ax,(left,right,title) in zip(axs,settings):
        left,right=np.array(left),np.array(right);c=(left+right)/2;d=left-right
        for vec,color,label in [(left,'#2166ac','image-left'),(right,'#e05252','image-right'),(c,'#209b73','C'),(d,'#9b59b6','D')]:
            ax.annotate('',xy=vec,xytext=(0,0),arrowprops={'arrowstyle':'->','color':color,'lw':2})
            ax.plot([],[],color=color,label=f'{label}: ({vec[0]:+.2f},{vec[1]:+.2f})')
        ax.set(xlim=(-.4,.5),ylim=(.3,-.3),aspect='equal',xlabel='camera x / R',ylabel='camera y / R')
        ax.axhline(0,color='#dddddd');ax.axvline(0,color='#dddddd');ax.set_title(title,fontsize=10);ax.legend(fontsize=8,loc='lower left')
    fig.suptitle('Synthetic mathematical examples | common C=(L+R)/2; difference D=L−R | not clinical cases')
    fig.tight_layout();save(fig,'common_difference_principle.png')
    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    axs[0].bar(['QC blocked','Fixation unknown'],[summary['screening_reasons'].get('invalid_reflex_landmark',0),summary['screening_reasons'].get('fixation_not_confirmed',0)],color=['#e05252','#ebaa3d'])
    axs[0].set(title='Web main result: all 18 INCONCLUSIVE',ylabel='Images',ylim=(0,19))
    axs[1].bar(['Web final','Web preview','Legacy v0.5'],[0,summary['preview_count'],summary['legacy_predicted_count']],color=['#aaaaaa','#4c90c0','#4c90c0'])
    axs[1].set(title='Class-bearing outputs; different roles',ylabel='Images / 18',ylim=(0,19))
    classes=['normal','esotropia','exotropia'];cm=np.zeros((3,4),dtype=int)
    for r in rows:
        label=r['legacy_service'].get('predictedClass','INCONCLUSIVE').lower()
        cm[classes.index(r['source_label']),classes.index(label) if label in classes else 3]+=1
    axs[2].imshow(cm,cmap='Blues',vmin=0,vmax=max(1,cm.max()))
    for i in range(3):
        for j in range(4):axs[2].text(j,i,str(cm[i,j]),ha='center',va='center',color='black')
    axs[2].set(xticks=range(4),xticklabels=['normal','eso','exo','INC'],yticks=range(3),yticklabels=classes,
               xlabel='Legacy service output',ylabel='Unverified source label',title='Source-label agreement, not clinical accuracy')
    fig.tight_layout();save(fig,'runtime_summary.png')
    fig,axs=plt.subplots(1,2,figsize=(14,6))
    colors={'normal':'#228855','esotropia':'#b05ac7','exotropia':'#d28022'}
    for r in rows:
        for side,marker in [('image_left','o'),('image_right','^')]:
            e=r['eyes'][side];m=e['measurement']
            if m:
                valid=e['qc']['eligible_for_score'];axs[0].scatter(m['dx_R'],m['dy_R'],marker=marker,c=colors[r['source_label']],s=45,alpha=.8)
                axs[0].annotate(r['case_id']+('L' if side=='image_left' else 'R'),(m['dx_R'],m['dy_R']),fontsize=6,xytext=(3,3),textcoords='offset points')
        c=r['comparison']
        if c.get('available'):
            axs[1].scatter(c['common_norm'],c['difference_norm'],color=colors[r['source_label']],s=45)
            axs[1].annotate(r['case_id'],(c['common_norm'],c['difference_norm']),fontsize=8,xytext=(3,3),textcoords='offset points')
    axs[0].axhline(0,color='#dddddd');axs[0].axvline(0,color='#dddddd');axs[0].invert_yaxis()
    axs[0].set(xlabel='Reflex minus pupil: dx/R',ylabel='dy/R (+down)',title='All 36 raw AI eye measurements, including QC failures')
    axs[1].set(xlabel='|common component C| (R)',ylabel='|difference D| (R)',title='Stored-image axes; no clinical cutoff')
    for label,color in colors.items():axs[1].scatter([],[],c=color,label='source '+label)
    axs[1].legend();fig.tight_layout();save(fig,'measured_vectors.png')
    # Tables are generated from raw JSON to prevent copying/rounding mistakes.
    status=['| Ca | Nguồn | Nhãn nguồn | Trùng train classifier | Web chính | Preview | Service v0.5 |','|---|---|---|---|---|---|---|']
    eye_table=['| Ca | Bên ảnh | dx (px) | dy (px) | R (px) | dx/R | dy/R | khoảng cách/R | QC |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    pair_table=['| Ca | Cx | Cy | Dx | Dy | dot > 0 |','|---|---:|---:|---:|---:|---|']
    csvrows=[]
    for r in rows:
        p=r.get('model_preview') or {};preview=p.get('class_proposal') or p.get('reason') or 'QC chặn'
        status.append(f'| {r["case_id"]} | {r["source"]} | {r["source_label"]} | {"Có" if r["classifier_train_hash_overlap"] else "Không"} | {r["screening"].get("reason")} | {preview} | {r["legacy_service"].get("predictedClass")} |')
        for side,e in r['eyes'].items():
            m=e['measurement'];qc=e['qc'];q='PASS nghiên cứu' if qc['eligible_for_score'] else '; '.join(qc['reasons'])
            if m:
                vals=' | '.join(f'{m[k]:+.3f}' for k in ['dx_px','dy_px','radius_px','dx_R','dy_R','distance_R'])
                eye_table.append(f'| {r["case_id"]} | {side} | {vals} | {q} |')
                csvrows.append({'case_id':r['case_id'],'side':side,'source_label':r['source_label'],**m,'qc_eligible':qc['eligible_for_score'],'qc_reasons':';'.join(qc['reasons'])})
        c=r['comparison']
        if c.get('available'):
            vals=' | '.join(f'{v:+.3f}' for v in c['common']+c['difference_od_minus_os'])
            pair_table.append(f'| {r["case_id"]} | {vals} | {c["same_half_plane"]} |')
    for name,table in [('status_table.md',status),('eye_table.md',eye_table),('pair_table.md',pair_table)]:
        (run/name).write_text('\n'.join(table)+'\n',encoding='utf-8')
    with (run/'eye_measurements.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    print(f'Rendered {len(list(figs.glob("*.png")))} figures and 36 eye rows')


if __name__=='__main__':main()
