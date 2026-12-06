"""Parallel frozen-pipeline comparison on the current selected image folder."""
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,write_json,read_jsonl
from research.hirschberg_localization.resnet_reference import resnet
from research.hirschberg_localization.screening_fusion import ScreeningFusion,CLASSES,geometry,image_panel,tensor,normalize_features
from scripts.export_hirschberg_review163_steps import overlay
A=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_selected_20261010_v1')
B=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_crop256_resnet50_geometry_20261011_v1')
L=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
DATA=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
OUT=resolve_workspace_path(ROOT/'reports/screening_comparison_clear_images_20261011_v1')
MAP={'nor':'normal','eso':'esotropia','exo':'exotropia'}


def metrics(rows,name):
    matrix=np.zeros((3,4),int)
    for r in rows:
        label=r[name]['class_proposal'];j=CLASSES.index(label) if label else 3
        matrix[CLASSES.index(r['truth']),j]+=1
    m=matrix[:,:3];accepted=m.sum();total=matrix.sum();tp=np.diag(m)
    recall=np.divide(tp,m.sum(1),out=np.zeros(3),where=m.sum(1)>0)
    precision=np.divide(tp,m.sum(0),out=np.zeros(3),where=m.sum(0)>0)
    f1=np.divide(2*recall*precision,recall+precision,out=np.zeros(3),where=recall+precision>0)
    return {'total':int(total),'classified':int(accepted),'inconclusive':int(matrix[:,3].sum()),
        'coverage':float(accepted/total) if total else None,'conditional_accuracy':float(tp.sum()/accepted) if accepted else None,
        'macro_f1_classified':float(f1.mean()) if accepted else None,
        'recall_classified_only':dict(zip(CLASSES,map(float,recall))),
        'correct_classified_count':int(tp.sum()),'confusion_rows_true_columns_predicted_plus_abstain':matrix.tolist()}


def main():
    assert not OUT.exists(),'Refuse overwrite'
    ac=torch.load(A/'resnet50_candidate_final.pt',map_location='cpu',weights_only=True)
    bc=torch.load(B/'candidate_final.pt',map_location='cpu',weights_only=True)
    assert ac['architecture']=='resnet50' and ac['classes']==['nor','eso','exo']
    expected_a=json.loads((A/'train_results.json').read_text())['resnet50']['checkpoint_sha256']
    expected_b=json.loads((B/'completion.json').read_text())['checkpoint_sha256']
    assert digest(A/'resnet50_candidate_final.pt')==expected_a and digest(B/'candidate_final.pt')==expected_b
    assert digest(L/'proposals.jsonl')==bc['config']['localizer_proposals_sha256']
    original={r['source_sha256']:r for r in json.loads((A/'snapshot.json').read_text())}
    proposals={r['sha256']:r for r in read_jsonl(L/'proposals.jsonl')}
    btrain={r['sha256'] for r in json.loads((B/'snapshot.json').read_text(encoding='utf-8'))['records']}
    selected={};duplicates=[]
    for group in ('nor','eso','exo','unk'):
        for p in sorted((DATA/group).rglob('*')):
            if not p.is_file() or p.suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}:continue
            h=digest(p)
            if h in selected:
                assert selected[h]['group']==group,'Conflicting source folders'
                duplicates.append({'source_path':str(p.relative_to(ROOT)),'canonical':selected[h]['source_path']});continue
            assert group in MAP and h in original and h in proposals,'Dataset changed: audit before comparison'
            selected[h]={'source_path':str(p.relative_to(ROOT)),'group':group,'truth':MAP[group],
                'sha256':h,'image_id':proposals[h]['image_id'],'A_train_exposed':True,'B_train_exposed':h in btrain}
    rows=list(selected.values());assert rows
    protected={str(p.relative_to(ROOT)):digest(p) for p in DATA.rglob('*') if p.is_file()}
    for folder in (A,B,L):
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix in {'.pt','.pth','.json','.jsonl','.md','.png','.jpg'}:
                protected[str(p.relative_to(ROOT))]=None
    with ThreadPoolExecutor(max_workers=8) as pool:
        protected=dict(zip(protected,pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)),protected)))
    OUT.mkdir();(OUT/'per_image').mkdir();write_json(OUT/'protected_before.json',protected)
    cfg={'model_A':'ResNet50 image-only','model_B':'ResNet50 + paired-eye geometry',
         'checkpoint_A_sha256':expected_a,'checkpoint_B_sha256':expected_b,'unique_images':len(rows),
         'duplicate_copies':len(duplicates),'labels':'current source folder; clinical reference unverified',
         'selection':'all current unique images, no failure filtering','independent_evaluation':False,
         'inference':'two worker threads; separate CUDA streams when available; no retraining',
         'fairness':'same raw images, each frozen native preprocessing; different crops/training109 versus106',
         'timing':'classifier forward only; frozen ROI/localizer cost excluded; isolated batch1 benchmark separate from concurrent run'}
    write_json(OUT/'protocol.json',cfg);write_json(OUT/'protocol_hash.json',{'sha256':digest(OUT/'protocol.json')})
    torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
    model_a=resnet('resnet50');model_a.fc=torch.nn.Linear(model_a.fc.in_features,3);model_a.load_state_dict(ac['state_dict']);model_a=model_a.to(device).eval()
    model_b=ScreeningFusion();model_b.load_state_dict(bc['state_dict']);model_b=model_b.to(device).eval()
    a_panels=[];b_panels=[];b_features=[];valid_indices=[];source_images=[]
    for i,r in enumerate(rows):
        with Image.open(resolve_workspace_path(ROOT/r['source_path'])) as im:image=im.convert('RGB')
        source_images.append(image)
        old=original[r['sha256']];ap={'image_left':{'bbox':old['crop_transforms'][0]['bbox']},'image_right':{'bbox':old['crop_transforms'][1]['bbox']}}
        pic,_=image_panel(image,ap);a_panels.append(pic)
        proposal=proposals[r['sha256']];features=geometry(proposal,*image.size)
        try:pic,_=image_panel(image,proposal)
        except ValueError:pic=None
        b_panels.append(pic)
        reason='missing_or_invalid_bilateral_geometry' if not all(features[-2:]) else ('missing_or_invalid_eye_crop' if pic is None else None)
        r['B']={'status':'INCONCLUSIVE','class_proposal':None,'reason':reason,'uncalibrated_scores':None}
        if not reason:
            valid_indices.append(i);b_features.append(normalize_features(features,bc['mean'],bc['std']))
    xa=torch.stack([tensor(p) for p in a_panels]).to(device)
    xb=torch.stack([tensor(b_panels[i]) for i in valid_indices]).to(device)
    bio=torch.from_numpy(np.stack(b_features)).to(device)
    barrier=Barrier(2)
    def worker(name):
        stream=torch.cuda.Stream() if device=='cuda' else None
        barrier.wait();start=time.perf_counter();parts=[]
        def calculate():
            with torch.no_grad():
                data=xa if name=='A' else xb
                for i in range(0,len(data),4):
                    out=model_a(data[i:i+4]) if name=='A' else model_b(data[i:i+4],bio[i:i+4])
                    parts.append(out.softmax(1).cpu().numpy())
        if stream is not None:
            # Inputs/weights were prepared on default stream before workers.
            with torch.cuda.stream(stream):calculate()
            stream.synchronize()
        else:calculate()
        return np.concatenate(parts),time.perf_counter()-start
    if device=='cuda':torch.cuda.synchronize()
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa=pool.submit(worker,'A');fb=pool.submit(worker,'B');pa,ta=fa.result();pb,tb=fb.result()
    parallel_seconds=time.perf_counter()-start
    for r,p in zip(rows,pa):r['A']={'status':'HUMAN_REVIEW','class_proposal':CLASSES[int(p.argmax())],'uncalibrated_scores':dict(zip(CLASSES,map(float,p)))}
    for index,p in zip(valid_indices,pb):rows[index]['B']={'status':'HUMAN_REVIEW','class_proposal':CLASSES[int(p.argmax())],'reason':None,'uncalibrated_scores':dict(zip(CLASSES,map(float,p)))}
    def latency(name):
        values=[]
        with torch.no_grad():
            for i in range(40):
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter()
                if name=='A':model_a(xa[:1])
                else:model_b(xb[:1],bio[:1])
                if device=='cuda':torch.cuda.synchronize()
                if i>=10:values.append((time.perf_counter()-t)*1000)
        return {'median_ms_batch1':float(np.median(values)),'p90_ms_batch1':float(np.percentile(values,90)),'warmup':10,'repeats':30}
    costs={'A':latency('A'),'B':latency('B'),'device':device,'parallel_wall_seconds':parallel_seconds,'parallel_workers_seconds':{'A':ta,'B':tb}}
    common=[r for r in rows if r['B']['class_proposal']]
    summary={'all_unique':{'A':metrics(rows,'A'),'B':metrics(rows,'B')},
             'common_classified_subset':{'A':metrics(common,'A'),'B':metrics(common,'B')},
             'prediction_disagreements_on_common':sum(r['A']['class_proposal']!=r['B']['class_proposal'] for r in common),
             'status_or_prediction_differences':sum(r['A']['class_proposal']!=r['B']['class_proposal'] for r in rows),'costs':costs}
    write_json(OUT/'results.json',rows);write_json(OUT/'summary.json',summary);write_json(OUT/'duplicate_copies.json',duplicates)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,name in zip(axes,('A','B')):
        matrix=np.array(summary['all_unique'][name]['confusion_rows_true_columns_predicted_plus_abstain'])
        ax.imshow(matrix,cmap='Blues');ax.set_xticks(range(4),CLASSES+['INCONCLUSIVE'],rotation=25,ha='right');ax.set_yticks(range(3),CLASSES)
        ax.set_title('A: image-only' if name=='A' else 'B: image + geometry');ax.set_xlabel('Prediction');ax.set_ylabel('Source folder label')
        for i in range(3):
            for j in range(4):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.suptitle('TRAIN-exposed comparison: not independent accuracy');fig.tight_layout();fig.savefig(OUT/'confusion_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4));axes[0].bar(['A','B'],[summary['all_unique'][n]['coverage']*100 for n in ('A','B')]);axes[0].set_ylim(0,110);axes[0].set_title('Classification coverage (%)')
    axes[1].bar(['A','B'],[costs[n]['median_ms_batch1'] for n in ('A','B')]);axes[1].set_title('Isolated classifier latency (ms)');fig.tight_layout();fig.savefig(OUT/'coverage_latency.png',dpi=160);plt.close(fig)
    visual_rows=[]
    for i,r in enumerate(rows):
        card=Image.new('RGB',(1440,520),'#202329');draw=ImageDraw.Draw(card)
        draw.text((15,10),r['image_id']+' | source='+r['truth']+' | TRAIN EXPOSED',fill='white')
        proposal=proposals[r['sha256']];image=source_images[i];combined=image.copy()
        for side in ('image_left','image_right'):
            e=proposal[side];edges=[e['iris_left'],e['iris_right']] if e.get('iris_left') and e.get('iris_right') else None
            combined=overlay(combined,[0,0,image.width,image.height],{'pupil':e.get('pupil'),'reflex':e.get('reflex'),'iris_edges':edges},('pupil','iris','reflex','vector'))
        for col,(pic,title) in enumerate(((image,'Original'),(a_panels[i],'A: frozen input'),(b_panels[i],'B: frozen input'),(combined,'B: localizer proposal'))):
            draw.text((col*360+10,40),title,fill='white')
            if pic:
                resized=ImageOps.contain(pic,(340,330));card.paste(resized,(col*360+(360-resized.width)//2,70+(330-resized.height)//2))
            else:draw.text((col*360+15,180),'NO VALID EYE CROP',fill='#ffb070')
        for j,name in enumerate(('A','B')):
            prediction=r[name];scores=prediction['uncalibrated_scores']
            draw.text((15,420+j*35),name+': '+str(prediction['class_proposal'] or 'INCONCLUSIVE')+' | '+(str(scores) if scores else prediction['reason']),fill='white')
        card.save(OUT/'per_image'/(r['image_id']+'.jpg'),quality=94)
        if r['A']['class_proposal']!=r['B']['class_proposal']:visual_rows.append(r)
    write_json(OUT/'difference_cases.json',visual_rows)
    def embed(name):return '!['+name+']('+str((OUT/name).resolve()).replace('\\','/')+')'
    report='# So sánh hai model sàng lọc — clear_images_20261010_strict\n\n'
    report+='A: ResNet50 chỉ ảnh. B: ResNet50 + geometry pupil/reflex/iris từ crop256. Hai checkpoint được chạy song song trên cùng ảnh nguồn; giữ preprocessing riêng của từng model. Không train lại, không đổi ngưỡng hoặc promote.\n\n'
    report+=f'{len(rows)} ảnh duy nhất; {len(duplicates)} bản sao được ghi riêng, không tính lặp. Nhãn từ folder nguồn, chưa xác thực lâm sàng độc lập.\n\n'
    report+='| Chỉ số | A: ảnh | B: ảnh + geometry |\n|---|---:|---:|\n'
    for title,key in [('Số ảnh','total'),('Có phân loại','classified'),('Không kết luận','inconclusive'),('Đúng nhãn nguồn trong các ảnh đã phân loại','correct_classified_count')]:
        report+=f'| {title} | {summary["all_unique"]["A"][key]} | {summary["all_unique"]["B"][key]} |\n'
    for title,key in [('Độ phủ','coverage'),('Độ khớp nhãn có điều kiện','conditional_accuracy'),('Macro-F1 trên ảnh có phân loại','macro_f1_classified')]:
        report+=f'| {title} | {summary["all_unique"]["A"][key]:.4f} | {summary["all_unique"]["B"][key]:.4f} |\n'
    report+=f'| Median forward batch1 ({device}), ms | {costs["A"]["median_ms_batch1"]:.3f} | {costs["B"]["median_ms_batch1"]:.3f} |\n\n'
    report+=embed('confusion_comparison.png')+'\n\n'+embed('coverage_latency.png')+'\n\n'
    report+=f'## Trên cùng {len(common)} ảnh cả hai có phân loại\n\nA accuracy={metrics(common,"A")["conditional_accuracy"]:.4f}; B accuracy={metrics(common,"B")["conditional_accuracy"]:.4f}. Bất đồng lớp: {summary["prediction_disagreements_on_common"]}. Không tính INCONCLUSIVE là normal hoặc âm tính.\n\n'
    report+='## Các ca khác trạng thái hoặc khác dự đoán\n\n'
    for r in visual_rows:
        report+=f'### {r["image_id"]}\n\nNguồn: `{r["source_path"]}`; nhãn `{r["truth"]}`. A: `{r["A"]["class_proposal"]}`; B: `{r["B"]["class_proposal"] or "INCONCLUSIVE"}`; lý do B: `{r["B"].get("reason")}`.\n\n'+embed('per_image/'+r['image_id']+'.jpg')+'\n\n'
    report+='## Bảng từng ảnh\n\n| Ảnh | Nhãn nguồn | A | B | Hình so sánh |\n|---|---|---|---|---|\n'
    for r in rows:
        link=str((OUT/'per_image'/(r['image_id']+'.jpg')).resolve()).replace('\\','/')
        report+=f'| {Path(r["source_path"]).name} | {r["truth"]} | {r["A"]["class_proposal"]} | {r["B"]["class_proposal"] or "INCONCLUSIVE"} | [Xem]({link}) |\n'
    report+='\n## Kết luận và giới hạn\n\nChưa đủ bằng chứng chọn model chính xác hơn trên người mới. Độ khớp chỉ phản ánh TRAIN đã thấy: A train109 ảnh, B train106 ảnh; localizer B cũng có training overlap. Hai model dùng crop khác nhau, nên không tách được tác dụng riêng của geometry/kiến trúc. Crop A dùng tâm/radius iris chấm tay khi có, còn B dùng ROI detector/CNN; đây cũng là khác biệt preprocessing cần ghi nhận.\n\n'
    report+='A có độ phủ lớn hơn; B có cơ chế từ chối khi geometry/crop thiếu. Cơ chế từ chối này chưa chứng minh an toàn hoặc chính xác lâm sàng. INCONCLUSIVE phải được kiểm tra lại, không phải normal. Không gọi raw softmax là xác suất mắc bệnh. Không có lớp giả lác.\n\n'
    report+=f'Thời gian chạy song song={parallel_seconds:.3f}s, có tranh chấp GPU/CPU; không dùng thời gian worker đó để so tốc độ riêng. Benchmark riêng dùng cùng batch1,10warmup,30lần đo; chỉ forward classifier, chưa tính crop/detector/localizer. Cần người mới độc lập, nhãn chuyên gia và preprocessing chốt trước để chọn model theo hiệu năng sàng lọc.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    after={}
    with ThreadPoolExecutor(max_workers=8) as pool:after=dict(zip(protected,pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)),protected)))
    changes=[p for p in protected if protected[p]!=after[p]];write_json(OUT/'protected_after.json',after);assert not changes,changes
    write_json(OUT/'completion.json',{'images':len(rows),'duplicate_copies':len(duplicates),'summary':summary,
        'protected_files':len(protected),'protected_changes':changes,'report_sha256':digest(OUT/'REPORT.md'),
        'independent_evaluation':False,'parallel_inference':True,'models_promoted':False})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
