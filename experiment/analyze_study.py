import csv,hashlib,json,math,statistics,time,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/workspace/grokfast-project')
OUT=ROOT/'analysis'
OUT.mkdir(exist_ok=True)
all_m=[json.loads(p.read_text()) for p in (ROOT/'runs').glob('*/manifest.json') if p.parent.name.startswith(('formal_','reproduce_'))]
assert len(all_m)==22 and all(m['status']=='completed' and m.get('returncode')==0 for m in all_m),'Some runs are incomplete'
assert (ROOT/'runs/formal_driver.exit').read_text().strip()=='0','Driver did not finish successfully'
formal=sorted([m for m in all_m if m['label'].startswith('formal_')],key=lambda m:(m['mode'],m['seed']))
assert len(formal)==20 and {m['seed'] for m in formal}=={1,2,3,4,5}
modes=['author_baseline','wd_control','ema','norm']
labels={'author_baseline':'Baseline (wd=0)','wd_control':'Baseline (wd=.005)','ema':'Grokfast-EMA','norm':'Norm-matched control'}
colors={'author_baseline':'#667085','wd_control':'#D97706','ema':'#2563EB','norm':'#059669'}
audit={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'run_count':22,'formal_count':20,'checks':[]}
for seed in range(1,6):
    group=[m for m in formal if m['seed']==seed]
    assert len(group)==4
    for key in ['initialization_sha256','train_indices_sha256','validation_indices_sha256']:
        assert len({m[key] for m in group})==1,(seed,key)
assert len({m['initialization_sha256'] for m in formal})==5
assert len({m['train_indices_sha256'] for m in formal})==5
assert len({m['author_main_sha256'] for m in all_m})==1
assert len({m['study_sha256'] for m in all_m})==1
assert next(iter({m['author_main_sha256'] for m in all_m}))==hashlib.sha256((ROOT/'author/main.py').read_bytes()).hexdigest()
audit['checks']+=['Paired initializations and splits match within seeds','Five distinct initializations and splits','Same author and study source hashes for all 22 runs']
data={}
per_run=[]
for m in all_m:
    rows=list(csv.DictReader((ROOT/'runs'/m['label']/'metrics.csv').open()))
    assert len(rows)==5000 and int(rows[-1]['step'])==50000,m['label']
    assert all(int(r['step'])==10*(i+1) for i,r in enumerate(rows)),m['label']
    for r in rows:
        assert all(math.isfinite(float(r[k])) for k in ['train_accuracy','validation_accuracy','train_loss','validation_loss']),m['label']
    assert abs(float(rows[-1]['validation_accuracy'])-m['final_validation_accuracy'])<1e-9
    data[m['label']]=rows
    per_run.append({'run':m['label'],'mode':m['mode'],'seed':m['seed'],'split':'formal' if m in formal else 'reproduction','final_validation_accuracy_pct':100*m['final_validation_accuracy'],'first95_step':(m['thresholds']['0.95']['first'] or {}).get('onset_step'),'sustained95_onset_step':(m['thresholds']['0.95']['sustained_100_evaluations'] or {}).get('onset_step'),'sustained95_confirmation_step':(m['thresholds']['0.95']['sustained_100_evaluations'] or {}).get('confirmation_step'),'wall_seconds':m['wall_seconds']})
audit['checks']+=['Each CSV has all 5000 evaluations through 50000 updates','All logged losses and accuracies finite']
audits=[a for m in formal if m['mode']=='norm' for a in m['norm_audits']]
audit['norm_sample_max_relative_error']=max(a['max_relative_norm_error'] for a in audits)
audit['sampled_zero_direction_exceptions']=sum(a['undefined_zero_direction_parameters'] for a in audits)
audit['norm_match_samples_pass']=audit['norm_sample_max_relative_error']<1e-5 and audit['sampled_zero_direction_exceptions']==0
summary=[]
for mode in modes:
    ms=[m for m in formal if m['mode']==mode]
    final=[100*m['final_validation_accuracy'] for m in ms]
    row={'mode':mode,'n':len(ms),'final_accuracy_pct_mean':statistics.mean(final),'final_accuracy_pct_sample_sd':statistics.stdev(final)}
    for metric,key in [('first','first95'),('sustained_100_evaluations','sustained95')]:
        values=[(m['thresholds']['0.95'][metric] or {}).get('onset_step') for m in ms]
        reached=[v for v in values if v is not None]
        row[key+'_successes']=len(reached)
        row[key+'_censored_at_50000']=len(ms)-len(reached)
        row[key+'_mean_among_reached']=statistics.mean(reached) if reached else None
        row[key+'_sample_sd_among_reached']=statistics.stdev(reached) if len(reached)>1 else None
        row[key+'_restricted_mean_to_50000']=statistics.mean(v if v is not None else 50000 for v in values)
    summary.append(row)
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write_csv(OUT/'per_run_results.csv',per_run)
write_csv(OUT/'formal_summary.csv',summary)
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'all_manifests.json').write_text(json.dumps(all_m,indent=2)+'\n')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(8.0,3.15))
steps=np.arange(10,50001,10)
for mode in modes:
    vals=np.array([[float(r['validation_accuracy'])*100 for r in data[m['label']]] for m in formal if m['mode']==mode])
    mean=vals.mean(0);sd=vals.std(0,ddof=1)
    for ax in axs:
        ax.plot(steps,mean,label=labels[mode],color=colors[mode],linewidth=1.3)
        ax.fill_between(steps,np.maximum(0,mean-sd),np.minimum(100,mean+sd),color=colors[mode],alpha=.12,linewidth=0)
for ax in axs:
    ax.axhline(95,color='black',linestyle=':',linewidth=.8)
    ax.set_xlabel('Optimizer updates');ax.set_ylabel('Validation accuracy (%)');ax.set_ylim(0,102);ax.grid(alpha=.18)
axs[0].set_xlim(0,50000);axs[0].set_title('A. Full training budget')
axs[1].set_xlim(0,10000);axs[1].set_title('B. Early training')
axs[0].legend(fontsize=7,loc='lower right')
fig.tight_layout();fig.savefig(OUT/'validation_curves.pdf');fig.savefig(OUT/'validation_curves.png',dpi=220);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.1),sharey=True)
markers=['o','s','^','D','v']
for ax,metric,title in zip(axs,['first','sustained_100_evaluations'],['First validation accuracy >=95%','Sustained >=95% (100 evaluations)']):
    for i,mode in enumerate(modes):
        for j,m in enumerate(sorted([m for m in formal if m['mode']==mode],key=lambda m:m['seed'])):
            v=m['thresholds']['0.95'][metric]
            ax.scatter(i+(j-2)*.08,v['onset_step'] if v else 50000,color=colors[mode],marker=markers[j] if v else 'x',s=25)
    ax.set_xticks(range(4),['Base','WD','EMA','Norm']);ax.set_yscale('log');ax.set_ylim(500,70000);ax.grid(axis='y',alpha=.2);ax.set_title(title,fontsize=9);ax.axhline(50000,color='gray',linestyle=':',linewidth=.7)
axs[0].set_ylabel('Optimizer updates (log scale)')
fig.tight_layout();fig.savefig(OUT/'threshold_comparison.pdf');fig.savefig(OUT/'threshold_comparison.png',dpi=220);plt.close(fig)
(OUT/'README.md').write_text('All results are measured from the saved author-code runs. Formal seeds1-5 are separate from reproduction seed0. Shading is mean +/- sample SD across5 seeds. Crosses at50000 in the threshold plot indicate right censoring, NOT successful threshold attainment. Sustained times mark the start of100 consecutive evaluations; confirmation occurs990 updates later. Restricted mean to50000 is explicitly capped event-free time with administrative censoring; it must not be described as mean time among successful runs. Norm matching is before Adam and does not equate the final Adam update norms. See PROTOCOL.md for the pilot disclosure and hypotheses.\n')
with zipfile.ZipFile('/workspace/Grokfast_Measured_Study_Final.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if p.is_file() and '.git' not in rel.parts and '__pycache__' not in rel.parts and p.suffix!='.pyc':
            z.write(p,str(rel))
print('AUDIT',json.dumps(audit))
for row in summary:print('SUMMARY',json.dumps(row))
print('FINAL_ARCHIVE_BYTES',Path('/workspace/Grokfast_Measured_Study_Final.zip').stat().st_size)
