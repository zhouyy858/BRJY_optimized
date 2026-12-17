from pathlib import Path
from tempfile import mkdtemp
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
with np.load(root/'inputs.npz',allow_pickle=False) as data:
 W,r,ok,events,pos,p,close=[data[k] for k in 'W r ok events pos p close'.split()]
 idx=pd.DatetimeIndex(data['dates'])
 last=pd.DataFrame(data['last'],index=idx,columns=['volume','low','high','vwap'])
n=len(idx)
start=idx.searchsorted('2024-01-01')
years=(idx[-1]-idx[start-1]).days/365.25
dest=Path(mkdtemp(prefix='brjy_v10_'))
print(dest)
def save(df,name):
 df.to_csv(dest/name,mode='x')

audit=[];out=[]
def run(name,floor=.15,early=False,buffer=0,dyn=False,off=False,strict=False,c=.001,capital=1e6):
 held=np.zeros(5);cash=1.;shares=0.;pending=np.zeros(5);qty=0.
 curve=[];weights=[];pre=[];days=turn=miss=part=0
 for i in range(start,n):
  t=i-1
  base=name=='V53'
  nav=cash+held.sum()+shares*p[i];bw=shares*p[i]/nav
  if i>start:pre.append(bw)
  core=i==start or events[t-1]
  change=pos[i]!=pos[t] and not base
  low=0 if base else (.1+np.clip(1.5*r[i-20:i,5].std(),.03,.065) if dyn else floor)
  repair=not base and (bw<min(.125,low-.005,.115 if off and pos[i]==0 else .125) or bw>.45) and max(0,qty)*p[i]+pending.clip(0).sum()<=cash+1e-6
  if core or change or repair:
   eq=(1-low)*W[t,:4] if core else held[:4]/nav
   free=(cash+held[4])/nav
   br=0 if base else min(low+.27*pos[i],max(0,1-eq.sum()))
   if off and pos[i]==0:br=min(br,.12)
   if i!=start and not base:br=min(br,max(low,bw+max(0,free-np.maximum(eq-held[:4]/nav,0).sum())/(1+c)))
   if strict and not core:
    br=min(br,bw+free/(1+c))
   targetcash=buffer if not pos[i] else 0
   pending=np.r_[eq,max(0,1-eq.sum()-br-targetcash)]*nav-held
   if not core:pending[:4]=0
   qty=br*nav/p[i]-shares
  # ETF notional proxy only. Daily returns mark existing positions, never set orders.
  held*=1+r[i,:5]
  sell=np.minimum(held,(-pending).clip(0))*ok[i,:5]
  buy=pending.clip(0)*ok[i,:5]
  f=last.vwap.iloc[i]
  valid=np.isfinite(f) and f>0 and last.volume.iloc[i]>0 and last.low.iloc[i]-.005<=f<=last.high.iloc[i]+.005
  block=not valid or (qty>0 and f>=close[t]*1.098) or (qty<0 and f<=close[t]*.902)
  limit=last.volume.iloc[i]*.05/capital
  q=0 if block else np.clip(qty,-min(shares,limit),limit)
  k=min(1,max(0,cash)/((buy.sum()+(q*f if q>0 else 0))*(1+c)+1e-20))
  buy*=k
  if q>0:q*=min(1,k+(sell[4]*(1-c)/(q*f*(1+c)) if early else 0))
  amount=q*f if q else 0.
  gross=sell.sum()+buy.sum()+abs(amount)
  cash+=sell.sum()-buy.sum()-amount-c*gross
  shares+=q;held+=buy-sell
  assert min(cash,shares,held.min())>=-1e-9
  value=cash+held.sum()+shares*close[i]
  curve.append(value);weights.append(shares*close[i]/value)
  turn+=gross/nav;days+=gross>1e-7
  missed=abs(qty)>1e-9 and abs(q)<1e-9
  partial=abs(q)>1e-9 and abs(qty-q)>1e-9
  miss+=missed;part+=partial
  if c==.001 and capital==1e6:
   audit.append([name,idx[i],value,bw,weights[-1],pos[i],core,change,qty,q,block,limit,sell[4],cash,gross,sum(buy[:4]+sell[:4]),missed,partial])
  pending-=buy-sell;qty-=q
  pending[(pending<0)&(held<1e-10)]=0
  pending[abs(pending)<1e-9]=0
  if abs(qty)<1e-10:qty=0.
  if cash<1e-9 and sell.sum()<1e-9 and q>=0 and not block:
   pending[pending>0]=0;qty=min(0,qty)
 a=np.r_[1,curve];annual=pd.Series(a[1:]/a[:-1],index=idx[start:]).groupby(idx[start:].year).prod()-1
 dd=min(a/np.maximum.accumulate(a)-1);cg=a[-1]**(1/years)-1
 def violations(z):return 0 if base else sum(not .1-1e-9<=v<=.5+1e-9 for v in z)
 out.append([name,c,capital,*annual,cg,dd,cg/-dd,turn,days,violations(weights),violations(pre),miss,part,min(weights),max(weights)])
cases={'V53':{},**{'A'+str(j):dict(floor=j/100) for j in [10,11,12,13,15]},'B':dict(early=True),'C2':dict(buffer=.02),'C5':dict(buffer=.05),'D':dict(dyn=True),'E':dict(off=True),'F':dict(strict=True),'CF5':dict(buffer=.05,strict=True),'CEF':dict(buffer=.02,off=True,strict=True),'BCF':dict(buffer=.02,early=True,strict=True),'ACDEF':dict(buffer=.02,dyn=True,off=True,strict=True),'ABCDEF':dict(buffer=.02,dyn=True,off=True,early=True,strict=True)}
for c,capital in [(.001,1e6),(.002,1e6),(.001,1e7)]:
 for name,kw in cases.items():run(name,c=c,capital=capital,**kw)
result=pd.DataFrame(out,columns='name fee capital y24 y25 y26 cagr dd calmar turnover days violations pre miss partial low high'.split())
for name in ['V53','A15']:
 result['diff_'+name]=result.cagr-result.cagr.where(result.name==name).groupby([result.fee,result.capital]).transform('max')
result['diff_old']=result.cagr-0.23556549469720722
save(result,'comparison.csv')
log=pd.DataFrame(audit,columns='name date value preweight weight signal core change order fill block limit sold cash gross eq miss partial'.split())
save(log,'daily.csv')
focus=log[log.date.isin(pd.to_datetime(['2026-01-08','2026-08-07','2026-08-10','2026-09-22']))]
save(focus,'focus.csv')
print(result.iloc[:len(cases)].drop(columns=['fee','capital','diff_old']).round(4).to_string(index=False))
print(focus[focus.name.isin(['A15','B'])][['name','date','order','fill','block','sold','limit']].round(5))
