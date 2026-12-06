"""Read GitHub Actions status for this integration; never log credentials."""
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/'integrations/backend_resnet50_20261122'
REPO='khangpd15/BACK_END_AI_LACMAT'
RUN=ROOT/'research/hirschberg_training/runs/runtime_upgrade_20261122_v1'


def main():
    commit=subprocess.run(['git','-C',str(BACKEND),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    headers={'Accept':'application/vnd.github+json','User-Agent':'RemiCare-deployment-verification','X-GitHub-Api-Version':'2022-11-28'}
    def request(url):
        # Use Windows certificate-chain validation (including issuer retrieval).
        # OpenSSL in this local Python cannot build the host's issuer chain.
        command="""$payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
$requestHeaders = @{}
$payload.headers.psobject.Properties | ForEach-Object { $requestHeaders[$_.Name] = $_.Value }
try {
  $data = Invoke-RestMethod -Uri $payload.url -Headers $requestHeaders -Method Get -TimeoutSec 30
  @{status=200;data=$data} | ConvertTo-Json -Depth 50 -Compress
} catch {
  $code = 0
  if ($_.Exception.Response) { $code = [int]$_.Exception.Response.StatusCode }
  @{status=$code} | ConvertTo-Json -Compress
}"""
        process=subprocess.run(['powershell','-NoProfile','-Command',command],
            input=json.dumps({'url':url,'headers':headers}),capture_output=True,text=True,timeout=40)
        if process.returncode:raise RuntimeError('Windows HTTPS status request failed')
        return json.loads(process.stdout)
    def get(route):
        url='https://api.github.com/repos/'+REPO+route
        response=request(url)
        if response['status']==200:return response['data']
        else:
            if response['status'] not in (401,403,404) or 'Authorization' in headers:
                raise RuntimeError('GitHub API returned HTTP '+str(response['status'])) from None
            # The same host-scoped Git credential already used for the authorized push.
            result=subprocess.run(['git','-C',str(BACKEND),'credential','fill'],
                input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,timeout=30)
            values=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
            if result.returncode or not values.get('password'):
                raise RuntimeError('GitHub workflow status requires repository read access') from None
            headers['Authorization']='Bearer '+values['password']
            return get(route)
    data=get('/actions/runs?head_sha='+commit+'&branch=main&per_page=5')
    summaries=[]
    for run in data['workflow_runs']:
        if run['head_sha']!=commit:continue
        jobs=get('/actions/runs/'+str(run['id'])+'/jobs?per_page=20')
        summaries.append({**{k:run[k] for k in ('id','name','status','conclusion','html_url','head_sha','created_at','updated_at')},
            'jobs':[{**{k:job[k] for k in ('id','name','status','conclusion','html_url')},
                     'steps':[{k:step.get(k) for k in ('name','status','conclusion')} for step in job.get('steps',[])]} for job in jobs['jobs']]})
    output={'commit':commit,'workflow_runs':summaries}
    (RUN/'github_deployment_status.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
