"""Compara Elo+QB contra Elo+QB+WR/TE/RB partido por partido (ver reports/skill_players.md).

    cd src
    python ../scripts/evaluar_skill.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, polars as pl
from nflpred.evaluate import backtest as bt, metrics
from nflpred.players import qb, skill
from nflpred.team import elo
s=bt.load_schedules(); W=bt.WINDOWS
p,qp=bt.load_qb_model()
qadj=qb.adjustments(s,qb.qb_games(),qp).select("game_id","qb_adj_home_pts")
sp=skill.SkillParams(m_rec=240,m_rush=50,decay=0.98,team_mem=0.95,c=0.5)
a=skill.adjustments(s,skill.player_games(),sp).select("game_id","skill_adj_home_pts")
g=s.join(qadj,on="game_id",how="left").join(a,on="game_id",how="left")
def go(with_skill):
    gg=g.with_columns((pl.col("qb_adj_home_pts").fill_null(0)+(pl.col("skill_adj_home_pts").fill_null(0) if with_skill else 0)).alias("adj_home_pts"))
    preds,_=elo.run(gg,p); return gg.join(preds,on="game_id")
A,B=go(False),go(True)
for name,w in W.items():
    x=A.filter(w&(pl.col("result")!=0)&pl.col("result").is_not_null()).select("game_id","result",pl.col("elo_prob_home").alias("a")).join(
      B.select("game_id",pl.col("elo_prob_home").alias("b")),on="game_id")
    y=(x["result"].to_numpy()>0).astype(float)
    def l(q): q=np.clip(q,1e-6,1-1e-6); return -(y*np.log(q)+(1-y)*np.log(1-q))
    la,lb=l(x["a"].to_numpy()),l(x["b"].to_numpy()); d=la-lb; se=d.std(ddof=1)/np.sqrt(len(d))
    print(f"{name:14s} QB={la.mean():.4f}  QB+skill={lb.mean():.4f}  mejora={d.mean():.4f}  z={d.mean()/se:.2f}")
x=B.filter(pl.col("skill_adj_home_pts").is_not_null()&(pl.col("season")>=2012))
print("ajuste skill: sd", round(x["skill_adj_home_pts"].std(),2), " p95 |adj|", round(x["skill_adj_home_pts"].abs().quantile(0.95),2))
print("--- solo partidos con |ajuste skill| > 1 pt (falta alguien importante) ---")
for name,w in [("2010-2024",W["entrenamiento"]),("2025-2026",(pl.col("season")>=2025)&(pl.col("week")<=13))]:
    x=A.filter(w&(pl.col("result")!=0)&pl.col("result").is_not_null()).select("game_id","result",pl.col("elo_prob_home").alias("a")).join(
      B.select("game_id",pl.col("elo_prob_home").alias("b"),"skill_adj_home_pts"),on="game_id").filter(pl.col("skill_adj_home_pts").abs()>1)
    y=(x["result"].to_numpy()>0).astype(float)
    def l(q): q=np.clip(q,1e-6,1-1e-6); return -(y*np.log(q)+(1-y)*np.log(1-q))
    d=l(x["a"].to_numpy())-l(x["b"].to_numpy()); se=d.std(ddof=1)/np.sqrt(len(d))
    print(f"{name:10s} n={len(d)}  mejora={d.mean():.4f}  z={d.mean()/se:.2f}")
