"""Backtest del modelo de props contra el promedio reciente de cada jugador (ver reports/props.md).

    cd src
    python ../scripts/evaluar_props.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, polars as pl
from nflpred.models import props as P
ps,_=P.load_data()
ps0,sched=P.load_data(); tt,pp=P.build_features(ps0,sched)
teams=tt.join(P.team_actuals(ps),on=['game_id','team'])
coef=P.fit_level1(teams.filter(pl.col('season').is_between(2011,2024)))
t=P.apply_level1(teams,coef)
pl_=pp
m=P.player_means(pl_,t).join(ps.select('game_id','player_id','receiving_yards','receptions','rushing_yards','passing_yards',
     ((pl.col('rushing_tds')+pl.col('receiving_tds'))>0).alias('td')),on=['game_id','player_id'])
W={'train':pl.col('season').is_between(2011,2024),'val':pl.col('season')==2025,'test':pl.col('season')==2026}
cfg={'rec_yds':('mu_rec_yds','naive_rec_yds','receiving_yards',15),'rec':('mu_rec','naive_rec','receptions',1.5),
     'rush_yds':('mu_rush_yds','naive_rush_yds','rushing_yards',15),'pass_yds':('mu_pass_yds','naive_pass_yds','passing_yards',100)}
for st,(mu,nv,act,thr) in cfg.items():
    out=[]
    for name,w in W.items():
        d=m.filter(w&pl.col(mu).is_not_null()&pl.col(nv).is_not_null()&(pl.col(nv)>=thr))
        a=d[act].to_numpy(); e1=np.abs(d[mu].to_numpy()-a); e0=np.abs(d[nv].to_numpy()-a); diff=e0-e1
        out.append(f"{name}: modelo {e1.mean():.2f} vs ingenuo {e0.mean():.2f} (z={diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff))):.1f}, n={len(a)})")
    print(f"{st:9s}", " | ".join(out))
def ll(p,y): p=np.clip(p,0.01,0.99); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
out=[]
for name,w in W.items():
    d=m.filter(w&pl.col('naive_anytime_td').is_not_null()&(pl.col('position')!='QB')&((pl.col('hist_tgt')+pl.col('hist_car'))>2))
    y=d['td'].cast(pl.Float64).to_numpy()
    out.append(f"{name}: modelo {ll(d['p_anytime_td'].to_numpy(),y):.4f} vs ingenuo {ll(d['naive_anytime_td'].to_numpy(),y):.4f} (n={len(y)})")
print("anytime TD", " | ".join(out))
