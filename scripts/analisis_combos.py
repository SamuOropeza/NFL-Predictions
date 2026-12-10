"""Efectos condicionales en el volumen (2010-2025, temporada regular):
1) QB suplente vs titular habitual: pase sobre lo esperado (PROE) y % de carrera.
2) Sin el RB1: PROE, % de carrera (por estilo del equipo) y acarreos de RBs.
Comparaciones pareadas dentro del mismo equipo y temporada.

    python scripts/analisis_combos.py
"""
import polars as pl, numpy as np
p=pl.read_parquet('data/raw/pbp.parquet',columns=['game_id','season','week','posteam','pass_oe','qb_dropback','rush_attempt','qb_scramble','rusher_player_id','receiver_player_id','pass_attempt','two_point_attempt','season_type']).filter((pl.col('season')<=2025)&(pl.col('season_type')=='REG')&(pl.col('two_point_attempt')==0))
s=pl.read_parquet('data/raw/schedules.parquet').filter((pl.col('season').is_between(2010,2025))&(pl.col('game_type')=='REG'))
pos=pl.read_parquet('data/raw/players.parquet',columns=['gsis_id','position'])
# QB titular por equipo-partido
st=pl.concat([s.select('game_id','season',pl.col('home_team').alias('team'),pl.col('home_qb_id').alias('qb')),
              s.select('game_id','season',pl.col('away_team').alias('team'),pl.col('away_qb_id').alias('qb'))])
prim=st.group_by('season','team','qb').len().sort('len',descending=True).group_by('season','team').first().select('season','team',pl.col('qb').alias('qb1'))
st=st.join(prim,on=['season','team']).with_columns((pl.col('qb')!=pl.col('qb1')).alias('suplente'))
# por equipo-partido: PROE y % carrera
tg=p.group_by('game_id',pl.col('posteam').alias('team')).agg((pl.col('pass_oe').mean()).alias('proe'),
   ((pl.col('rush_attempt')==1)&(pl.col('qb_scramble')==0)).sum().alias('rush'),(pl.col('qb_dropback')==1).sum().alias('db'))
tg=tg.with_columns((pl.col('rush')/(pl.col('rush')+pl.col('db'))).alias('pct_carrera'))
d=st.join(tg,on=['game_id','team'])
def paired(d,flag,col):
    x=d.group_by('season','team',flag).agg(pl.col(col).mean()).pivot(on=flag,index=['season','team'],values=col).drop_nulls()
    diff=(x['true']-x['false']).to_numpy(); return diff.mean(), diff.std(ddof=1)/np.sqrt(len(diff)), len(diff)
print("1) QB SUPLENTE vs titular habitual (mismo equipo y temporada)")
for c in ['proe','pct_carrera']:
    m,se,n=paired(d,'suplente',c); print(f"   {c:12s} diferencia={m:+.4f} (EE {se:.4f}, n={n} equipo-temporadas)")
# RB1
car=p.filter((pl.col('rush_attempt')==1)&(pl.col('qb_scramble')==0)&pl.col('rusher_player_id').is_not_null()).group_by('season','game_id',pl.col('posteam').alias('team'),pl.col('rusher_player_id').alias('pid')).len().join(pos,left_on='pid',right_on='gsis_id').filter(pl.col('position').is_in(['RB','FB']))
rb1=car.group_by('season','team','pid').agg(pl.col('len').sum().alias('tot'),pl.len().alias('gp')).sort('tot',descending=True).group_by('season','team').first().filter(pl.col('gp')>=6).select('season','team',pl.col('pid').alias('rb1'))
touch=pl.concat([p.select('game_id','posteam',pl.col('rusher_player_id').alias('pid')),p.select('game_id','posteam',pl.col('receiver_player_id').alias('pid'))]).drop_nulls().unique()
dd=d.join(rb1,on=['season','team']).join(touch.rename({'posteam':'team'}).with_columns(pl.lit(True).alias('jugo')),left_on=['game_id','team','rb1'],right_on=['game_id','team','pid'],how='left').with_columns(pl.col('jugo').fill_null(False)).with_columns((~pl.col('jugo')).alias('sin_rb1'))
dd=dd.filter(~pl.col('suplente'))  # aislar el efecto RB1 con el QB titular
print("2) SIN EL RB1 (con QB titular)")
for c in ['proe','pct_carrera']:
    m,se,n=paired(dd,'sin_rb1',c); print(f"   {c:12s} diferencia={m:+.4f} (EE {se:.4f}, n={n})")
# por estilo del equipo: terciles de % carrera del equipo con RB1
style=dd.filter(pl.col('jugo')).group_by('season','team').agg(pl.col('pct_carrera').mean().alias('estilo'))
q=style['estilo'].quantile(0.67)
dd2=dd.join(style,on=['season','team']).with_columns((pl.col('estilo')>=q).alias('terrestre'))
for t in [True,False]:
    m,se,n=paired(dd2.filter(pl.col('terrestre')==t),'sin_rb1','pct_carrera'); print(f"   equipos {'terrestres' if t else 'resto     '}: % carrera {m:+.3f} (EE {se:.3f}, n={n})")
# reparto de acarreos: cuánto del volumen del RB1 se queda en otros RB
rbteam=car.group_by('game_id','team').agg(pl.col('len').sum().alias('car_rb'))
x=dd.join(rbteam,on=['game_id','team']).join(tg.select('game_id','team','rush'),on=['game_id','team'],suffix='_t')
m,se,n=paired(x.with_columns(pl.col('car_rb').cast(pl.Float64)),'sin_rb1','car_rb'); print(f"   acarreos totales de RBs: {m:+.2f} por partido (EE {se:.2f})")
