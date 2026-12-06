"""Prepare explicit human review of real failures, without using them for training."""
from app.workspace_paths import resolve_workspace_path
import json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=resolve_workspace_path(ROOT/'data/reviews/real_landmark_review_20261011_v1')
EXCLUDE={'c69a577fc31841f2ae1a3d7959f38b21','46397dd1164b4ad6ad1a277cb1aa6839','b7c9ad0a972f4bc097112e297f9123de'}
HTML='''<!doctype html><meta charset="utf-8"><title>Rà soát landmark ảnh real</title>
<style>body{background:#17212b;color:white;font:16px Arial;margin:20px}button,select{padding:9px;margin:4px}canvas{max-width:95vw;border:1px solid #789}p{max-width:1100px}#msg{color:#ffdc55}</style>
<h2>Chấm lại pupil / reflex / iris trên ảnh real</h2>
<p>Điểm ban đầu là proposal AI, chưa phải ground truth. Pupil là tâm đồng tử; không ép trùng tâm iris. Iris: chấm trái/phải/trên/dưới phần mống mắt, không chấm mép mi. Rìa bị che chọn occluded/not_visible; không đoán. Vòng tròn vàng chỉ tham chiếu hai rìa. Không nhìn rõ thì chọn occluded/not_visible hoặc bỏ scale hợp lệ.</p>
<select id="case"></select><select id="side"><option>image_left</option><option>image_right</option></select>
<select id="kind"><option>pupil</option><option>reflex</option><option>iris_left</option><option>iris_right</option><option>iris_top</option><option>iris_bottom</option></select>
<select id="visibility"><option>visible</option><option>occluded</option><option>not_visible</option></select>
<label><input type="checkbox" id="scale">Iris scale nhìn rõ, hợp lệ</label>
<label><input type="checkbox" id="show" checked>Hiện điểm AI ban đầu (xám)</label>
<p>Chọn điểm rồi click ảnh để sửa. Xanh lá: pupil; đỏ: reflex; xanh dương: rìa iris; vàng: tâm iris suy ra từ hai rìa.</p>
<canvas id="canvas"></canvas><p id="msg"></p>
<button id="save">Lưu mắt này — đã kiểm tra bằng tay</button><button id="next">Ảnh tiếp</button><button id="export">Xuất nhãn đã kiểm tra JSON</button>
<p>Lưu giữ trong trình duyệt này. Bấm “Xuất nhãn” để có file JSON lưu bền; chưa có nhãn nào tự động đưa vào train. Ảnh nguồn và kết quả AI cũ giữ nguyên.</p>
<script>
const DATA=__DATA__,KEY='hirschberg-real-landmark-review-20261011-v1';
const $=id=>document.getElementById(id),saved=JSON.parse(localStorage.getItem(KEY)||'{}');
let image=new Image(),current=null,eye=null,box=null;
DATA.forEach((r,i)=>$('case').add(new Option(r.filename,i)));
function key(){return current.source_sha256+':'+$('side').value}
function load(){current=DATA[+$('case').value];let base=current.eyes[$('side').value];eye=structuredClone(saved[key()]||base);box=base.bbox||[0,0,current.width,current.height];$('scale').checked=!!eye.iris_scale_valid;image.onload=draw;image.src=current.source_copy;sync()}
function sync(){$('visibility').value=(eye.visibility||{})[$('kind').value]||'visible';draw()}
function point(p,color,r=5){if(!p)return;let x=p[0]-box[0],y=p[1]-box[1],c=$('canvas').getContext('2d');c.strokeStyle=color;c.lineWidth=2;c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.stroke();c.beginPath();c.moveTo(x-r,y);c.lineTo(x+r,y);c.moveTo(x,y-r);c.lineTo(x,y+r);c.stroke()}
function draw(){if(!image.complete||!image.naturalWidth||!box)return;let cv=$('canvas');cv.width=box[2]-box[0];cv.height=box[3]-box[1];let c=cv.getContext('2d');c.drawImage(image,box[0],box[1],cv.width,cv.height,0,0,cv.width,cv.height);let colors={pupil:'#00ff88',reflex:'#ff4242',iris_left:'#459bff',iris_right:'#459bff',iris_top:'#459bff',iris_bottom:'#459bff'};
if($('show').checked)Object.keys(colors).forEach(k=>point(current.eyes[$('side').value][k],'#aaa',8));
Object.keys(colors).forEach(k=>{if(!eye.visibility||!eye.visibility[k]||eye.visibility[k]==='visible')point(eye[k],colors[k])});
const rims=['iris_left','iris_top','iris_right','iris_bottom'].map(k=>(eye.visibility?.[k]&&eye.visibility[k]!=='visible')?null:eye[k]);if(rims.every(Boolean)){c.strokeStyle='#459bff';c.beginPath();rims.forEach((p,i)=>i?c.lineTo(p[0]-box[0],p[1]-box[1]):c.moveTo(p[0]-box[0],p[1]-box[1]));c.closePath();c.stroke()}let a=eye.iris_left,b=eye.iris_right;if(a&&b){let x=(a[0]+b[0])/2-box[0],y=(a[1]+b[1])/2-box[1],r=Math.hypot(a[0]-b[0],a[1]-b[1])/2;c.strokeStyle='#ffdc55';c.beginPath();c.moveTo(a[0]-box[0],a[1]-box[1]);c.lineTo(b[0]-box[0],b[1]-box[1]);c.stroke();c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.stroke();point([x+box[0],y+box[1]],'#ffdc55')}
$('msg').textContent=current.filename+' / '+$('side').value+' — '+(eye.human_reviewed?'Đã lưu kiểm tra':'Chưa xác nhận')+' | '+Object.values(saved).filter(v=>v.human_reviewed).length+' mắt đã lưu';}
$('canvas').onclick=e=>{let rect=$('canvas').getBoundingClientRect(),x=(e.clientX-rect.left)*$('canvas').width/rect.width+box[0],y=(e.clientY-rect.top)*$('canvas').height/rect.height+box[1];eye[$('kind').value]=[x,y];eye.visibility=eye.visibility||{};eye.visibility[$('kind').value]='visible';eye.human_reviewed=false;sync()};
$('visibility').onchange=()=>{eye.visibility=eye.visibility||{};eye.visibility[$('kind').value]=$('visibility').value;eye.human_reviewed=false;draw()};
$('scale').onchange=()=>{eye.iris_scale_valid=$('scale').checked;eye.human_reviewed=false;draw()};
$('save').onclick=()=>{if($('scale').checked&&(!eye.iris_left||!eye.iris_right||['iris_left','iris_right'].some(k=>eye.visibility?.[k]&&eye.visibility[k]!=='visible'))){alert('Cần đủ hai rìa iris để xác nhận scale');return}for(const k of ['pupil','reflex','iris_left','iris_right','iris_top','iris_bottom'])if(eye.visibility?.[k]&&eye.visibility[k]!=='visible')eye[k]=null;eye.iris_scale_valid=$('scale').checked;eye.human_reviewed=true;eye.reviewed_at=new Date().toISOString();saved[key()]=structuredClone(eye);localStorage.setItem(KEY,JSON.stringify(saved));draw();$('msg').textContent+=' — ĐÃ LƯU trong trình duyệt; hãy xuất JSON khi xong.'};
$('next').onclick=()=>{if(+$('case').value<DATA.length-1)$('case').value=+$('case').value+1;load()};
$('export').onclick=()=>{let records=[];DATA.forEach(r=>['image_left','image_right'].forEach(side=>{let v=saved[r.source_sha256+':'+side];if(v?.human_reviewed)records.push({source_sha256:r.source_sha256,original_case:r.case_id,filename:r.filename,side,coordinate_space:'stored source pixels; no rotation/unwarp',bbox:r.eyes[side].bbox,points:v,training_eligible:false,subject_id:null,clinical_label:null,review_exposure:'AI proposals visible; not blind ground truth'})}));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({schema_version:1,records},null,2)],{type:'application/json'}));a.download='real_landmark_human_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
['case','side'].forEach(k=>$(k).onchange=load);$('kind').onchange=sync;$('show').onchange=draw;load();
</script>'''
def main():
    assert not OUT.exists(),'Refusing overwrite'
    OUT.mkdir();records=[];seen=set();protected={}
    folders=sorted((resolve_workspace_path(ROOT/'artifacts/screening_uploads')).iterdir(),key=lambda p:p.stat().st_mtime,reverse=True)
    for folder in folders:
        if folder.name in EXCLUDE or not (folder/'result.json').exists():continue
        r=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        if r['source_sha256'] in seen:continue
        seen.add(r['source_sha256']);source=next(folder.glob('original.*'));out=OUT/folder.name;out.mkdir()
        for p in (source,folder/'result.json'):
            protected[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
            shutil.copy2(p,out/p.name)
        eyes={}
        for side,e in r['eyes'].items():
            edges=e.get('iris_edges') or [None,None]
            eyes[side]={'bbox':e.get('bbox'),'pupil':e.get('pupil'),'reflex':e.get('reflex'),'iris_left':edges[0],'iris_right':edges[1],
                        'visibility':{k:'visible' if e.get(k) else 'not_visible' for k in ('pupil','reflex')},'iris_scale_valid':False,'human_reviewed':False}
        records.append({'case_id':r['case_id'],'filename':r['filename'],'source_sha256':r['source_sha256'],'width':r['width'],'height':r['height'],
                        'source_copy':folder.name+'/'+source.name,'eyes':eyes})
        if len(records)==8:break
    (OUT/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (OUT/'index.html').write_text(HTML.replace('__DATA__',json.dumps(records).replace('</','<\\/')),encoding='utf-8')
    after={k:hashlib.sha256((resolve_workspace_path(ROOT/k)).read_bytes()).hexdigest() for k in protected}
    (OUT/'protected_before.json').write_text(json.dumps(protected,indent=2));(OUT/'protected_after.json').write_text(json.dumps(after,indent=2))
    (OUT/'completion.json').write_text(json.dumps({'images':len(records),'source_changed':protected!=after,'training_eligible':False,'old_labels_changed':False},indent=2))
    print(json.dumps({'images':len(records),'source_changed':protected!=after}))
if __name__=='__main__':main()
