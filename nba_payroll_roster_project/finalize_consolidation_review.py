"""Finalize current documentation drafts and perform scoped publication audit.

No Git staging/commit/push, no model loading/fitting, no historical modification.
"""
from consolidate_completed_research import *
from importlib.metadata import version
import shutil
from PIL import Image

def drafts():
    # Remove a duplicate reused F0 display row, not a result from the full table.
    p=OUT/'core_feature_block_results.csv';d=read(p)
    d=d[~(d.feature_block.eq('F0')&d.research_positioning.eq('Post-test Exploratory Extension'))]
    d.to_csv(p,index=False)
    objectives={1:'Assess within-team salary dispersion and game outcomes for differently defined player cohorts',2:'Test whether prior successful teammate interactions add information beyond individual skills',3:'Predict NBA outcomes using historical efficiency and time-window selection',4:'Characterize injuries and their association with player/team performance',5:'Develop a general statistical learning framework for inference and prediction',6:'Characterize proper scoring rules and their role in probabilistic prediction/estimation',7:'Review out-of-sample forecast evaluation designs and implementation choices'}
    p=OUT/'verified_seven_references.csv';refs=read(p);refs['objective']=refs.reference_number.map(objectives);refs.to_csv(p,index=False)
    for p in [OUT/'CONSOLIDATED_RESEARCH.md',ROOT/'RESEARCH_REPORT.md']:
        s=p.read_text(encoding='utf8');lines=[];seen=set()
        for line in s.splitlines():
            if line.startswith('| F0 |') and line in seen:continue
            if line.startswith('### Experiment'):seen=set()
            if line.startswith('| F0 |'):seen.add(line)
            lines.append(line)
        s='\n'.join(lines)+'\n'
        s=s.replace('Top1/3/5在2024–25 A/B均惡化','Top1/3/5在2024–25 A/B的primary Loss均惡化')
        s=s.replace('這是已看Test後的探索結果，沒有獨立顯著性證據。','這是已看Test後的探索結果，沒有獨立顯著性證據。B Minutes在2024–25的Accuracy為64.3089%，低於同樣本F0的64.7154%；改善指LogLoss/Brier/AUC，不是所有分類指標都改善。')
        s=s.replace('後續探索性extension顯示lagged Position Minutes Share與T−60 Injury Information兩季A/B相關任務有方向一致的觀測改善','後續探索性extension中，lagged Position Minutes Share在A/B、T−60 Injury Information在B，均在兩季primary Loss上有方向一致的觀測改善')
        p.write_text(s,encoding='utf8')
    # Historical figures stay local-only until the user's unrelated move is reviewed.
    p=OUT/'FIGURE_AND_EDA_INDEX.md';s=p.read_text(encoding='utf8')
    s=re.sub(r'\[Actual PNG\]\(\.\./\.\./(figures/baseline_team_season/[^)]+)\)',r'Local-only archived PNG: `\1` (not included in this new publication candidate list).',s)
    p.write_text(s,encoding='utf8')
    p=ROOT/'RESEARCH_REPORT.md';s=p.read_text(encoding='utf8')
    extra='\n### Original Seven References: Verified Integration\n\n下表為指定七篇的實際書目與研究用途，不以閱讀摘要冒稱全文；完整作者、日期、資料、方法與限制另見[逐篇驗證](docs/research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md)。\n\n'
    zh=[('Salary dispersion／NBA game-level不同球員cohorts','僅出版社摘要片段；完整結果方向與精確賽季未確認，不引用二手結論'),('Prior shared success／NBA等五類競賽；歷史skill與Logit比較','論文報告共享成功帶來額外資訊；不是本研究retained-minutes代理，2019卷期／2018線上皆保留'),('6567 NBA games／歷史efficiency與rolling windows','不同window表現不同；賽後efficiency擬合不得冒充賽前預測'),('2010–March2020 missed-game records／傷病分類與統計關聯','弱整體關係與不同傷病類別；非T60預測或本研究salary-weighted availability驗證'),('Supervised learning／風險與模型評估之理論教材','提供Conditional Expectation、LDA、regularization與ensemble依據，非NBA特定實證結論'),('Proper scoring rules／機率估計理論','支持LogLoss及Brier的目標，不能保證有限sample改善顯著；2007卷期年保留'),('Out-of-sample方法回顧／fixed與rolling origins','更新動態inputs與重新fit參數不同；多個評估period較能揭露不穩定，非授權本研究重調參')]
    rr=[]
    for r,(method,finding) in zip(refs.itertuples(),zh):rr.append(dict(Reference=f'[{r.title}](https://doi.org/{r.doi})',Year=r.citation_year,Method=method,Finding_and_Limit=finding))
    p.write_text(s+extra+table(pd.DataFrame(rr))+'\n',encoding='utf8')
    status=ROOT/'docs/RESEARCH_STATUS.md'
    with status.open('a',encoding='utf8') as f:f.write('\n\n## 21. 2026-12-12: Final Research Consolidation (No Training/Commit/Push)\n\n完成348列正式／探索整合結果表，補齊extension MAE/R²及分類指標，僅保存predictions重算630個metrics；解析433份研究文件／程式／CSV／JSON／圖檔metadata。完整報告整合原18章與實質extension公式／各季完整表／案例／文獻；主模型不改。新增三張既有描述量的缺少圖（salary histogram、position HHI、Gini），無新模型、搜參或預測。53-entry圖表索引分正式／探索／歷史。\n\n使用者提供原七篇DOI後已全部Crossref書目核對，先前「無法識別七篇」已解決；Mukherjee2019卷期／2018線上並存、Sarlis完整作者Chatziilias、Gneiting2007卷期年明列；Katayama全文與具體結果仍未確認，不從二手填補。原source/phase/extension舊檔不改。\n\n新增上傳前清單與獨立public aggregate資料夾；外部nba_followup六檔、原始injury/cache、逐筆predictions、models、workflow notes及private audit均local-only，ignore規則具體限定、不刪除本機檔案、不改原Git history。原圖搬移等不相關dirty changes保留，不stage。主README與NBA README以英文更新探索發現及限制。原完整salary-weightedavailability仍NA；B minutes雖LogLoss下降，但2024–25Accuracy64.31%較F0的64.72%低，不能宣稱所有指標改善。完成最終檢查後停止，不Commit/Push。\n')

def audit():
    inv=read(PRIVATE/'full_research_read_inventory.csv')
    for r in inv.itertuples():
        if r.path.startswith(('results/','docs/final_report_preparation/')):assert sha(ROOT/r.path)==r.sha256,r.path
    dataset=ROOT/'data/datasets/course_research_20261206_v6';m=json.loads((dataset/'dataset_manifest.json').read_text(encoding='utf8'))
    for n in ['player_salary_position.csv','team_season_dataset.csv','game_level_dataset.csv']:assert sha(dataset/n)==m['outputs_sha256'][n]
    # Capture the original package's bytes; never include it in the public scope.
    original=json.loads((E1/'audit_manifest.json').read_text(encoding='utf8'))['external_inputs']
    for n,h in original.items():assert sha(ROOT/'data/nba_followup'/n)==h
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT.parent).decode('utf8').split('\0')
    stage=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT.parent).decode().strip();assert not stage,'Existing index unexpectedly nonempty; do not alter it'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT.parent).decode().strip()=='main'
    remote=subprocess.check_output(['git','remote','get-url','origin'],cwd=ROOT.parent).decode().strip();assert remote=='https://github.com/Jundian0612/ASML_2026.git'
    own=['consolidate_completed_research.py','prepare_consolidated_documentation.py','fetch_consolidation_reference_metadata.py','finalize_consolidation_review.py','analyze_nba_followup_exploratory.py','audit_external_followup_v2.py','reproduce_external_injury_csv.py','finalize_external_followup_audit.py','complete_extension_verification.py','diagnose_external_auc_ties.py','document_extension_completion.py','seal_extension_completion.py','verify_extension_completion.py','verify_external_followup_audit_v2.py']
    candidates=[ROOT.parent/n for n in ['README.md','.gitignore','.gitattributes','requirements-nba.txt']]+[ROOT/n for n in ['README.md','RESEARCH_REPORT.md','docs/INDEX.md','docs/RESULTS_INDEX.md']+own]
    candidates += [p for p in OUT.rglob('*') if p.is_file()]
    candidates += list((E2/'figures').glob('*.png'))
    candidates += [ROOT/'docs/publication'/n for n in ['publication_manifest.json','publication_checks.json','RESEARCH_STATUS_PUBLIC.md']]
    patterns={
      'workstation_absolute_path':re.compile(r'[A-Za-z]:[\\/]+(?:Users|Program Files|Windows)[\\/]+'),
      'credential_token':re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,})'),
      'private_key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
      'capability_link':re.compile(r'https?://(?:www\.)?overleaf\.com/(?:\d+|read/)[A-Za-z0-9/]+|(?:access_token|auth_token|api_key)=[A-Za-z0-9_\-]{16,}')}
    def scan(paths):
        findings=[]
        for p in paths:
            if not p.is_file():continue
            if p.suffix.lower() in ['.md','.py','.csv','.json','.ipynb','.yml','.yaml','.txt','.bib']:
                s=p.read_text(encoding='utf-8-sig',errors='replace')
                if p.suffix=='.ipynb':json.loads(s) # scan outputs and metadata as well as cells
                for kind,pat in patterns.items():
                    if pat.search(s):findings.append(dict(path=os.path.relpath(p,ROOT.parent).replace('\\','/'),type=kind))
            elif p.suffix=='.png':
                with Image.open(p) as im:s=json.dumps(im.info,default=str)
                for kind,pat in patterns.items():
                    if pat.search(s):findings.append(dict(path=os.path.relpath(p,ROOT.parent).replace('\\','/'),type='image_metadata_'+kind))
        return findings
    bad=scan(candidates);assert not bad,('Candidate publication findings (values redacted)',bad)
    # Existing history/current tracked contents are separate from the proposed scope.
    existing=scan([ROOT.parent/n for n in tracked if n])
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z'],cwd=ROOT.parent).decode('utf8').split('\0')
    existing+=scan([ROOT.parent/n for n in untracked if n and ROOT.parent/n not in candidates])
    with (PRIVATE/'privacy_findings_redacted.json').open('x',encoding='utf8') as f:json.dump(existing,f,ensure_ascii=False,indent=2)
    with (PRIVATE/'git_status.txt').open('x',encoding='utf8') as f:f.write(subprocess.check_output(['git','status','--short'],cwd=ROOT.parent).decode('utf8'))
    ignored=[]
    for p in [ROOT/'data/nba_followup/nba_feature_followup.py',ROOT/'docs/RESEARCH_STATUS.md',ROOT/'AGENTS.md',ROOT.parent/'.venv-nba/pyvenv.cfg',PRIVATE/'crossref_1.json']:
        r=subprocess.run(['git','check-ignore','-q',str(p)],cwd=ROOT.parent);assert r.returncode==0,p
        ignored.append(os.path.relpath(p,ROOT.parent).replace('\\','/'))
    assert not subprocess.check_output(['git','ls-files','nba_payroll_roster_project/data/nba_followup'],cwd=ROOT.parent).strip()
    sizes=[dict(path=os.path.relpath(p,ROOT.parent).replace('\\','/'),bytes=p.stat().st_size) for p in candidates]
    assert max(r['bytes'] for r in sizes)<100*1024*1024
    # Review all candidate relative Markdown links against tracked+candidate closure,
    # not merely local existence (which would allow broken links after publishing).
    published={p.resolve() for p in candidates}|{(ROOT.parent/n).resolve() for n in tracked if n}
    broken=[];localonly=[]
    for p in candidates:
        if p.suffix!='.md':continue
        s=p.read_text(encoding='utf8');assert s.count('```')%2==0,p
        for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',s):
            link=link.strip('<>').split('#')[0]
            if not link or '://' in link:continue
            q=(p.parent/link).resolve()
            if not q.exists():broken.append((str(p.relative_to(ROOT.parent)),link))
            elif q.is_file() and q not in published:localonly.append((str(p.relative_to(ROOT.parent)),link))
    assert not broken,broken
    assert not localonly,('Local-only target in prospective public Markdown',localonly)
    report=ROOT/'RESEARCH_REPORT.md';s=report.read_text(encoding='utf8');assert s.count('$')%2==0 and s.count('$$')%2==0
    req=ROOT.parent/'requirements-nba.txt';assert 'pyarrow==26.0.1' in req.read_text()
    summary=dict(repository='Jundian0612/ASML_2026',branch='main',staged_files=0,models_fit=0,hyperparameter_search=False,new_prediction=False,raw_data_changed=False,dataset_hashes_verified=3,external_originals_preserved=6,read_inventory_files=len(inv),saved_prediction_metric_checks=630,candidate_sensitive_findings=0,other_worktree_findings=len(existing),candidate_relative_links='PASS including publication closure',max_candidate_bytes=max(x['bytes'] for x in sizes),python_packages={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib','seaborn','pyarrow','xgboost']},public_scope='Reviewed own code, documentation, aggregate metrics and derived figures only; not a third-party data license grant',commit=False,push=False)
    return candidates,summary,sizes

def main():
    if (OUT/'consolidation_manifest.json').exists():raise FileExistsError('Consolidation already sealed')
    drafts()
    # Expected public review target is written before transitive-link verification.
    write('PUBLICATION_REVIEW.md','''# Publication Review — No Commit or Push

## Proposed Scope

Author-written documentation/code, own aggregate model metrics and derived figures only. No redistribution grant is invented for the underlying NBA/salary inputs. This review covers proposed additions, not every historical third-party resource.

The external six-file package has no established redistribution permission: its original code, CSVs and README remain local. The raw/source injury/salary datasets, individual predictions, serialized models, cache, source PDF downloads, private workflow notes and internal logs are also excluded. Ignore rules are narrow and do not untrack anything already committed.

## Checks

Expected repository main/origin confirmed. Index remains empty. No model training/tuning, Commit, Push, Force Push, history rewrite or visibility change. Existing unrelated figure moves/deletions and script edits are preserved, not selected for this release. Root/NBA README use English; the maintained research report uses Traditional Chinese with English terminology/math.

Candidate text/Notebook patterns and PNG metadata are scanned without exposing matched private values; relative links are checked against tracked plus recommended files, not just local file existence. Full redacted details and excluded-path inventories stay local, not in the public report. Candidate file sizes are below GitHub's100MiB per-file limit; no LFS is introduced.

## Rights and Remaining Limits

Publicly accessible third-party papers/datasets are cited, not repackaged. Only three descriptive figures of already-computed quantities are newly rendered; no external teaching PDF or supplied source program is added. Aggregate research findings do not certify rights to redistribute the underlying raw dataset. Legacy current/history rights remain as documented in the existing publication scope; this task neither rewrites history nor authorizes upload.

The research retains one unresolved retention AUC discrepancy, salary/availability missingness, unverified publication vintages and exploratory post-test status. Katayama full-text findings remain unverified; other seven-reference reading limits are explicit.

## Next Commit Recommendation

Use the explicit [candidate file list](recommended_commit_files.csv), review its diff, and exclude all other untracked work. Never use unconditional `git add .`. This file list is a proposal only, not staging or permission to push. [Local-only categories](excluded_publication_categories.csv) explain the exclusions without exposing sensitive values.
''')
    # Draft placeholder lists are filled before link-closure audit; no model output is touched.
    save('recommended_commit_files.csv',pd.DataFrame(columns=['path','bytes','reason']))
    save('excluded_publication_categories.csv',pd.DataFrame([
       dict(category='External supplied six files',location='data/nba_followup/',reason='Redistribution permission unconfirmed; preserve local originals'),
       dict(category='Raw inputs, injury report snapshots, official downloaded PDFs',location='data/datasets/ and local audit source folders',reason='Source rights and cache; use links/manifests not bulk redistribution'),
       dict(category='Individual predictions and fitted binaries',location='local results predictions/models',reason='Not needed for aggregate publication; retained for reproducibility'),
       dict(category='Workflow instructions and internal research status',location='local ignored workflow files',reason='Preserve working rules/private operational context; publish clean research narrative'),
       dict(category='Local audit and Crossref raw records',location='ignored local consolidation audit',reason='Internal checks; public selected metadata only'),
       dict(category='Virtual environments and credentials',location='ignored local environment/configuration',reason='Machine-specific or sensitive; pinned dependencies provided instead'),
       dict(category='Unrelated pre-existing uncommitted changes',location='existing figure reorganization and other work',reason='Not silently staged or deleted')]))
    # Candidate manifest is about this release only, not a replacement science manifest.
    candidates,summary,sizes=audit()
    rows=pd.DataFrame(sizes);rows['reason']='Own documentation/code, aggregate results or derived figure; reviewed candidate only'
    rows.to_csv(OUT/'recommended_commit_files.csv',index=False)
    with (OUT/'repository_review_summary.json').open('x',encoding='utf8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    with threadpool_limits(1):main()
