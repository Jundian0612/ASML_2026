"""Download published dataset artifacts; no player-page crawling or model fitting."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import time
import requests

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'data/datasets/public_dataset_20261206_v1'

def fetch(url,relative):
    path=DEST/'sources'/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    logpath=DEST/'download_log.json'
    log=json.loads(logpath.read_text(encoding='utf-8')) if logpath.exists() else []
    previous=next((r for r in log if r['url']==url and r.get('file')==relative and r.get('status')==200),None)
    if path.exists():
        if previous and hashlib.sha256(path.read_bytes()).hexdigest()==previous['sha256']:
            return path
        raise RuntimeError('Existing file has no matching successful hash: '+str(path))
    row={'url':url,'file':relative,'retrieved_utc':datetime.now(timezone.utc).isoformat()}
    try:
        response=requests.get(url,timeout=(15,90),headers={'User-Agent':'ASML-NBA-course-dataset-evaluation/1.0'},stream=True)
        row['status']=response.status_code; row['final_url']=response.url; row['content_type']=response.headers.get('Content-Type','')
        if response.status_code==200:
            content=bytearray()
            for chunk in response.iter_content(1024*1024):
                content.extend(chunk)
                if len(content)>128*1024*1024: raise RuntimeError('Artifact exceeds 128 MiB scope limit')
            with path.open('xb') as f: f.write(content)
            row.update(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
        else: row['response_excerpt']=response.text[:300]
    except requests.RequestException as exc:
        row.update(status='network_error',error=str(exc)); raise
    finally:
        log.append(row); logpath.write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
        print(relative,row.get('status'),row.get('bytes',''),flush=True)
    time.sleep(.2)
    return path if path.exists() else None

def discover():
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'README.md').write_text('# Public Dataset Selection\n\nAcquisition in progress. Original research data and previous results are preserved. See download_log.json for URLs, access outcomes and hashes.\n',encoding='utf-8')
    for owner,repo in [('llimllib','nba_data'),('edwinjeon','NBA-Salary-Prediction'),('com-480-data-visualization','HoopViz')]:
        key=owner+'_'+repo
        tree=fetch(f'https://api.github.com/repos/{owner}/{repo}/git/trees/main?recursive=1',key+'_tree.json')
        if tree:
            data=json.loads(tree.read_text(encoding='utf-8')); revision=data.get('sha','main')
            for item in data.get('tree',[]):
                name=item['path']
                if item['type']=='blob' and (name.lower().endswith(('.csv','.parquet','.sqlite','.db','.duckdb','.zip')) or name.upper() in ('README.MD','LICENSE','LICENSE.MD','LICENSE.TXT') or name=='docs/DATA_DICTIONARY.md'):
                    print('ARTIFACT',key,revision,name,item.get('size'),flush=True)
    for url,name in [
      ('https://basketball-data.billmill.org/nba/metadata.json','A_metadata.json'),
      ('https://raw.githubusercontent.com/llimllib/nba_data/main/docs/DATA_DICTIONARY.md','A_DATA_DICTIONARY.md'),
      ('https://raw.githubusercontent.com/llimllib/nba_data/main/README.md','A_README.md'),
      ('https://huggingface.co/api/datasets/Mr-Bridge/nba-salary-cap-contracts-2016-2026','B_hf_metadata.json'),
      ('https://www.kaggle.com/api/v1/datasets/download/mrbridge/nba-salary-cap-contracts-2016-2026','B_kaggle.zip'),
      ('https://www.kaggle.com/api/v1/datasets/download/ratin21/nba-player-stats-and-salaries-2000-2025','C_kaggle.zip')]:
        fetch(url,name)

def curated():
    for owner,repo,files in [
        ('edwinjeon','NBA-Salary-Prediction',['README.md','data/NBA Player Salaries_2000-2025.csv','data/NBA Player Stats and Salaries_2000-2025.csv']),
        ('com-480-data-visualization','HoopViz',['README.md','data/README.md','data/processed/README.md',
            'src/data/player_seasons.csv','src/data/players_metadata.csv','src/data/team_metadata.csv','src/data/team_seasons.csv','src/data/team_games.csv']),
        ('llimllib','nba_data',['pipeline/player_ids.csv','pipeline/team_abbrevs.csv','pyproject.toml'])]:
        key=owner+'_'+repo
        tree=json.loads((DEST/'sources'/(key+'_tree.json')).read_text(encoding='utf-8'))
        for filename in files:
            fetch(f'https://raw.githubusercontent.com/{owner}/{repo}/{tree["sha"]}/{filename}',key+'/'+filename)

def a_raw():
    # Published, already-collected JSON snapshots; no requests to stats.nba.com or player pages.
    for year in range(2021,2026):
        for table in ('team_rosters','team_game_logs_base'):
            fetch(f'https://basketball-data.billmill.org/nba/raw/stats/{year}/{table}.json.gz',f'A_json/{year}_{table}.json.gz')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--discover',action='store_true'); p.add_argument('--curated',action='store_true'); p.add_argument('--a-raw',action='store_true'); p.add_argument('--url'); p.add_argument('--file'); a=p.parse_args()
    if a.discover: discover()
    elif a.curated: curated()
    elif a.a_raw: a_raw()
    else: fetch(a.url,a.file)
