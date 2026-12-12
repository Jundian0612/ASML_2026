"""Retrieve seven DOI metadata records, not datasets or copyrighted papers."""
from pathlib import Path
import json,time
import requests
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'docs/local_consolidation_audit_20261212_v1'
DOIS=['10.1080/00036840802600335','10.1038/s41562-018-0460-y','10.3390/sym15040798','10.1016/j.is.2021.101750','10.1007/978-0-387-84858-7','10.1198/016214506000001437','10.1016/S0169-2070(00)00065-0']
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for i,doi in enumerate(DOIS,1):
        dest=OUT/f'crossref_{i}.json'
        if dest.exists():continue
        r=requests.get('https://api.crossref.org/works/'+requests.utils.quote(doi,safe=''),headers={'User-Agent':'ASML-course-research-metadata-check/1.0'},timeout=40)
        r.raise_for_status();d=r.json()
        assert d['message']['DOI'].lower()==doi.lower()
        with dest.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
        m=d['message'];print(i,m['title'][0],m.get('published',{}).get('date-parts'),flush=True)
        time.sleep(.5)
if __name__=='__main__':main()
