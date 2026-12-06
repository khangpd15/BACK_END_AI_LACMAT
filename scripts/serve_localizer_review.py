"""Serve a durable local annotation workspace; never edits images or starts training."""
import argparse
import json
import mimetypes
import os
import secrets
import sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_hirschberg_602020 import sha
from research.hirschberg_training.review_autosave import ReviewStore,RevisionConflict,atomic_json


def create_server(queue_path,workspace,port=8758,allowed_root=ROOT):
    queue_path=queue_path.resolve();workspace=workspace.resolve()
    if not workspace.is_relative_to(allowed_root):raise ValueError('Save annotations inside workspace')
    queue=json.loads(queue_path.read_text(encoding='utf-8'))
    if queue.get('train_only') is not True or not queue.get('items'):raise ValueError('TRAIN-only review queue required')
    images={}
    for row in queue['items']:
        path=(queue_path.parent/row['image']).resolve()
        if not path.is_relative_to(queue_path.parent):raise ValueError('Image outside review pack')
        if sha(path)!=row['image_sha256']:raise ValueError('Review image changed')
        images[row['image_sha256']]=path
        row['image']='/image/'+row['image_sha256']
    fingerprint=sha(queue_path);store=ReviewStore(workspace,queue,fingerprint);token=secrets.token_urlsafe(24)
    template=(ROOT/'research/hirschberg_training/localizer_review.html').read_text(encoding='utf-8')
    template=template.replace('width:100%;background:#111;cursor:crosshair;border:1px solid #657080',
                              'max-width:100%;width:auto;height:auto;background:#111;cursor:crosshair;outline:1px solid #657080')
    template=template.replace('Nhãn được giữ trong bộ nhớ trang; hãy xuất JSON trước khi đóng.',
                              'Chỉ rời trang khi thanh trạng thái báo đã lưu xuống ổ đĩa. Bản nháp tự khôi phục khi mở lại.')
    template=template.replace('__REVIEW_DATA__',json.dumps(queue['items'],ensure_ascii=False).replace('<','\\u003c'))
    extra=(ROOT/'research/hirschberg_training/review_autosave.js').read_text(encoding='utf-8')
    config={'token':token,'queue_sha256':fingerprint,'draft_path':str(workspace/'draft.json')}
    extra=extra.replace('__AUTOSAVE_CONFIG__',json.dumps(config).replace('<','\\u003c'))
    page=template.replace('</html>','<script>'+extra+'</script></html>').encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,content_type='application/json; charset=utf-8'):
            body=json.dumps(data,ensure_ascii=False).encode('utf-8') if isinstance(data,(dict,list)) else data
            self.send_response(status);self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)

        def allowed(self,api=False):
            port=self.server.server_address[1]
            if self.headers.get('Host') not in (f'127.0.0.1:{port}',f'localhost:{port}'):return False
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'):return False
            return not api or secrets.compare_digest(self.headers.get('X-Review-Token',''),token)

        def do_GET(self):
            route=urlparse(self.path).path
            if not self.allowed(route.startswith('/api/')):self.reply(403,{'error':'Invalid origin/token'});return
            if route=='/':self.reply(200,page,'text/html; charset=utf-8')
            elif route=='/api/state':self.reply(200,store.load())
            elif route.startswith('/image/') and route[len('/image/'):] in images:
                path=images[route[len('/image/'):]];self.reply(200,path.read_bytes(),mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
            else:self.reply(404,{'error':'Not found'})

        def do_POST(self):
            if not self.allowed(True):self.reply(403,{'error':'Invalid origin/token'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<2_000_000:raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(size))
                if self.path=='/api/save':
                    result=store.save(body['state'],body['base_revision'],body['op_id'])
                    self.reply(200,{'revision':result['revision'],'updated_at':result['updated_at'],'last_op_id':result['last_op_id']})
                elif self.path=='/api/export':self.reply(200,store.export())
                else:self.reply(404,{'error':'Not found'})
            except RevisionConflict as exc:self.reply(409,{'error':str(exc)})
            except (ValueError,KeyError,TypeError) as exc:self.reply(400,{'error':str(exc)})
            except OSError:self.reply(500,{'error':'Disk save failed. Keep page open and download a backup.'})

        def log_message(self,*args):pass

    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.review_store=store;server.review_token=token
    atomic_json(workspace/'server_info.json',{'pid':os.getpid(),'url':f'http://127.0.0.1:{server.server_address[1]}',
                'queue_path':str(queue_path),'queue_sha256':fingerprint,'workspace':str(workspace)})
    return server


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',type=Path,required=True)
    p.add_argument('--workspace',type=Path,default=ROOT/'data/reviews/folder_localizer_autosave_v1')
    p.add_argument('--port',type=int,default=8758)
    args=p.parse_args();server=create_server(args.queue,args.workspace,args.port)
    print(json.dumps({'url':f'http://127.0.0.1:{server.server_address[1]}','saved_revision':server.review_store.load()['revision'],
                      'workspace':str(args.workspace.resolve())}),flush=True)
    server.serve_forever()
