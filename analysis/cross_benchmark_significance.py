#!/usr/bin/env python3
from __future__ import annotations

import argparse, csv, json
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
 ('Qwen3-VL-4B','SFT'): ROOT/'outputs/unpie_qwen4b_common607_v1/qwen3vl4b_sftonly_ckpt300_common607_v1/unpie_rank_freegen_predictions.jsonl',
 ('Qwen3-VL-4B','MVEL'): ROOT/'outputs/unpie_qwen4b_common607_v1/qwen3vl4b_fullmvel_ckpt800_common607_v1/unpie_rank_freegen_predictions.jsonl',
 ('Qwen3-VL-8B','SFT'): ROOT/'outputs/unpie_qwen8b_common607_v1/qwen3vl8b_sftonly_ckpt700_common607_v1/unpie_rank_freegen_predictions.jsonl',
 ('Qwen3-VL-8B','MVEL'): ROOT/'outputs/unpie_qwen8b_common607_v1/qwen3vl8b_fullmvel_ckpt800_common607_v1/unpie_rank_freegen_predictions.jsonl',
 ('InternVL3-8B','SFT'): ROOT/'outputs/unpie_internvl_common607_v1/internvl3_8b_sftonly_ckpt100_unpie_common607_v1/unpie_rank_freegen_predictions.jsonl',
 ('InternVL3-8B','MVEL'): ROOT/'outputs/unpie_internvl_common607_v1/internvl3_8b_fullpco_ckpt800_unpie_common607_v1/unpie_rank_freegen_predictions.jsonl',
}
BACKBONES=['Qwen3-VL-4B','Qwen3-VL-8B','InternVL3-8B']
METRICS=['Rank','FreeGen','Joint']
LANGS=['de','fr','ko']
SPLITS=['homographic','heterographic']


def read_jsonl(path: Path) -> list[dict[str,Any]]:
    out=[]
    with path.open(encoding='utf-8') as f:
        for n,line in enumerate(f,1):
            line=line.strip()
            if not line: continue
            try: out.append(json.loads(line))
            except json.JSONDecodeError as e: raise RuntimeError(f'Invalid JSON {path}:{n}') from e
    return out


def write_csv(path: Path, rows: list[dict[str,Any]]) -> None:
    fields=[]; seen=set()
    for r in rows:
        for k in r:
            if k not in seen: seen.add(k); fields.append(k)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def pair_records(rows, backbone, method):
    g=defaultdict(list)
    for r in rows: g[(str(r['pair_id']),str(r['target_lang']))].append(r)
    out=[]
    for (pid,lang),rs in sorted(g.items()):
        rs.sort(key=lambda x:int(x['image_side']))
        if len(rs)!=2 or [int(x['image_side']) for x in rs] != [1,2]:
            raise RuntimeError(f'Bad pair-side structure: {backbone}/{method}/{pid}/{lang}')
        splits={str(x['split']) for x in rs}
        if len(splits)!=1: raise RuntimeError(f'Split mismatch: {pid}/{lang}')
        rank=all(bool(x['rank_correct']) for x in rs)
        free=all(bool(x['surface_freegen_correct']) for x in rs)
        out.append({'backbone':backbone,'method':method,'pair_id':pid,'lang':lang,'split':next(iter(splits)),
                    'Rank':int(rank),'FreeGen':int(free),'Joint':int(rank and free)})
    return out


def bootstrap_ci(d, B, seed):
    rng=np.random.default_rng(seed); vals=[]; left=B
    while left:
        b=min(500,left); idx=rng.integers(0,len(d),size=(b,len(d)))
        vals.append(d[idx].mean(1)); left-=b
    lo,hi=np.percentile(np.concatenate(vals),[2.5,97.5]); return float(lo),float(hi)


def perm_p(d, B, seed):
    rng=np.random.default_rng(seed); obs=abs(float(d.mean())); ext=0; done=0
    while done<B:
        b=min(500,B-done); s=rng.choice(np.array([-1.,1.]),size=(b,len(d)))
        ext += int(np.sum(np.abs((s*d).mean(1)) >= obs-1e-15)); done += b
    return float((ext+1)/(B+1))


def holm(rows):
    fam=defaultdict(list)
    for i,r in enumerate(rows): fam[(r['scope_type'],r['scope_value'],r['metric'])].append(i)
    for ids in fam.values():
        ids=sorted(ids,key=lambda i:rows[i]['raw_p']); m=len(ids); running=0.0
        for rank,i in enumerate(ids):
            running=max(running,min(1.0,(m-rank)*rows[i]['raw_p']))
            rows[i]['holm_p']=running; rows[i]['holm_family_size']=m


def sig(p):
    return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def select(rs, st, sv):
    if st=='all': return rs
    if st=='language': return [r for r in rs if r['lang']==sv]
    if st=='split': return [r for r in rs if r['split']==sv]
    raise ValueError((st,sv))


def clusters(records, backbone, method, metric, st, sv):
    g=defaultdict(list)
    for r in select(records,st,sv):
        if r['backbone']==backbone and r['method']==method: g[r['pair_id']].append(float(r[metric]))
    return {k:float(np.mean(v)) for k,v in g.items()}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output-dir',default=str(ROOT/'outputs/unpie_commute_significance_v1'))
    ap.add_argument('--bootstrap-iters',type=int,default=20000)
    ap.add_argument('--permutation-iters',type=int,default=100000)
    ap.add_argument('--seed',type=int,default=20260712)
    a=ap.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)

    records=[]; audit_runs={}; ref_ids=None; ref_inv=None
    inv_fields=('pair_id','target_lang','image_side','split','correct_sense')
    for (bb,method),path in RUNS.items():
        if not path.is_file(): raise FileNotFoundError(path)
        rows=read_jsonl(path)
        if len(rows)!=3642: raise RuntimeError(f'{bb}/{method}: rows={len(rows)}, expected 3642')
        ids=[str(r['row_id']) for r in rows]
        if len(ids)!=len(set(ids)): raise RuntimeError(f'{bb}/{method}: duplicate row_id')
        m={str(r['row_id']):r for r in rows}; ordered=sorted(m)
        inv={rid:tuple(m[rid].get(k) for k in inv_fields) for rid in ordered}
        if ref_ids is None: ref_ids,ref_inv=ordered,inv
        else:
            if ordered!=ref_ids: raise RuntimeError(f'{bb}/{method}: row IDs differ')
            for rid in ordered:
                if inv[rid]!=ref_inv[rid]: raise RuntimeError(f'{bb}/{method}: invariant mismatch {rid}')
        for r in rows:
            if 'rank_correct' not in r or 'surface_freegen_correct' not in r:
                raise RuntimeError(f'{bb}/{method}: missing formal scorer fields')
        prs=pair_records(rows,bb,method)
        if len(prs)!=1821: raise RuntimeError(f'{bb}/{method}: pair-language={len(prs)}')
        pl=defaultdict(set)
        for r in prs: pl[r['pair_id']].add(r['lang'])
        if len(pl)!=607 or any(v!=set(LANGS) for v in pl.values()):
            raise RuntimeError(f'{bb}/{method}: bad 607x3 cluster structure')
        records.extend(prs)
        audit_runs[f'{bb}|{method}']={'path':str(path),'rows':3642,'pair_language_records':1821,'source_pairs':607,
          'Rank':float(np.mean([r['Rank'] for r in prs])),'FreeGen':float(np.mean([r['FreeGen'] for r in prs])),
          'Joint':float(np.mean([r['Joint'] for r in prs]))}

    scopes=[('all','all')]+[('language',x) for x in LANGS]+[('split',x) for x in SPLITS]
    results=[]
    for si,(st,sv) in enumerate(scopes):
        for mi,metric in enumerate(METRICS):
            for bi,bb in enumerate(BACKBONES):
                s=clusters(records,bb,'SFT',metric,st,sv); m=clusters(records,bb,'MVEL',metric,st,sv)
                if set(s)!=set(m): raise RuntimeError(f'Cluster mismatch {bb}/{metric}/{st}/{sv}')
                ids=sorted(s); svs=np.array([s[x] for x in ids]); mvs=np.array([m[x] for x in ids]); d=mvs-svs
                base=a.seed+si*100000+mi*10000+bi*1000
                lo,hi=bootstrap_ci(d,a.bootstrap_iters,base+11); p=perm_p(d,a.permutation_iters,base+29)
                nrec=len(select([r for r in records if r['backbone']==bb and r['method']=='SFT'],st,sv))
                results.append({'scope_type':st,'scope_value':sv,'backbone':bb,'metric':metric,
                  'n_pair_language_records':nrec,'n_source_pair_clusters':len(ids),
                  'SFT':float(svs.mean()),'MVEL':float(mvs.mean()),'delta':float(d.mean()),
                  'ci95_low':lo,'ci95_high':hi,'wins':int(np.sum(d>0)),'losses':int(np.sum(d<0)),
                  'ties':int(np.sum(d==0)),'raw_p':p,'bootstrap_iterations':a.bootstrap_iters,
                  'permutation_iterations':a.permutation_iters,'seed':base})
    holm(results)
    for r in results: r['sig']=sig(r['holm_p'])
    overall=[r for r in results if r['scope_type']=='all']
    paper=[]
    for r in overall:
        paper.append({'Backbone':r['backbone'],'Metric':r['metric'],'SFT':round(100*r['SFT'],2),
          'MVEL':round(100*r['MVEL'],2),'Delta_pp':round(100*r['delta'],2),
          'CI95_pp':f"[{100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}]",
          'Wins':r['wins'],'Losses':r['losses'],'Ties':r['ties'],
          'Raw_p':f"{r['raw_p']:.6f}",'Holm_3_p':f"{r['holm_p']:.6f}",'Sig':r['sig']})
    write_csv(out/'unpie_significance_all_scopes.csv',results)
    write_csv(out/'unpie_significance_overall.csv',overall)
    write_csv(out/'unpie_significance_paper_table.csv',paper)
    audit={'protocol':'CoMMuTE-consistent Rank/FreeGen/Joint significance on UNPIE',
      'freegen_scorer':'same character 1-6-gram candidate mapper stored in surface_freegen_correct',
      'point_estimates':'1821 pair-language records','inference_cluster':'607 source pairs with de/fr/ko kept together',
      'bootstrap_iterations':a.bootstrap_iters,'permutation_iterations':a.permutation_iters,'seed':a.seed,
      'holm_family':'three backbones separately within each scope and metric','runs':audit_runs}
    (out/'unpie_significance_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    print('='*142)
    print('UNPIE — CoMMuTE-CONSISTENT PAIRED SIGNIFICANCE')
    print('='*142)
    print(f"{'Backbone':18s}{'Metric':10s}{'SFT':>9s}{'MVEL':>9s}{'Delta':>10s}{'95% CI':>24s}{'Wins':>8s}{'Loss':>8s}{'Ties':>8s}{'Raw p':>12s}{'Holm-3 p':>12s}{'Sig':>7s}")
    print('-'*142)
    for r in paper:
        print(f"{r['Backbone']:18s}{r['Metric']:10s}{r['SFT']:9.2f}{r['MVEL']:9.2f}{r['Delta_pp']:+10.2f}{r['CI95_pp']:>24s}{r['Wins']:8d}{r['Losses']:8d}{r['Ties']:8d}{r['Raw_p']:>12s}{r['Holm_3_p']:>12s}{r['Sig']:>7s}")
    print('='*142)
    print('[WRITE]',out/'unpie_significance_paper_table.csv')
    print('[WRITE]',out/'unpie_significance_overall.csv')
    print('[WRITE]',out/'unpie_significance_all_scopes.csv')
    print('[WRITE]',out/'unpie_significance_audit.json')

if __name__=='__main__': main()
