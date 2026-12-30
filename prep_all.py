"""household x hour arrays for the four extra data sets. usage: prep_all.py goi|heapo|iflex|dkheat"""
import sys,io,glob,os,zipfile,numpy as np,pandas as pd
R=os.environ.get('BC_DATA','../');w=sys.argv[1]
def save(o,name,zero=.02,lo=.08):
    o=np.stack(o).astype(np.float32);k=(o.mean(1)>lo)&((o<1e-6).mean(1)<zero)&np.isfinite(o).all(1);print(name,o.shape,'kept',k.sum(),'mean kWh/h %.3f'%o[k].mean(),flush=True);np.save(R+name+'.npy',o[k])
if w=='goi':          # Spain, 1 June 2020 to 30 May 2021, homes only (cnae 9820/9821/9810), at most 1 % imputed hours
    import zstandard,tarfile
    m=pd.read_csv(R+'data/goi/metadata.csv',low_memory=False);home=set(m.user[m.cnae.astype(str).str[:4].isin(['9820','9821','9810'])]);out=[];n=0
    with open(R+'data/goi/imp-in.tzst','rb') as fh:
        tf=tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(fh),mode='r|')
        for e in tf:
            if not e.isfile() or not e.name.endswith('.csv'): continue
            b=tf.extractfile(e).read();u=os.path.basename(e.name)[:-4]
            if u not in home or len(b)<240000: continue
            d=pd.read_csv(io.BytesIO(b));t=d.timestamp.values
            i=np.searchsorted(t,'2020-06-01 00:00:00')
            if i+8736>len(t) or t[i]!='2020-06-01 00:00:00' or t[i+8735]!='2021-05-30 23:00:00' or d.imputed.values[i:i+8736].mean()>.01: continue
            out.append(d.kWh.values[i:i+8736]);n+=1
            if n>=5000: break
    save(out,'goi')
if w=='heapo':        # Switzerland, heat-pump homes, one year from each home that has 364 complete days
    out=[]
    for f in sorted(glob.glob(R+'data/heapo/x/heapo_data/smart_meter_data/15min/*.csv')):
        d=pd.read_csv(f,sep=';',usecols=['Timestamp','kWh_received_Total']);t=pd.to_datetime(d.Timestamp,utc=True);s=pd.Series(d.kWh_received_Total.values,index=t);s=s[~s.index.duplicated()].asfreq('15min').resample('1h').sum(min_count=4)
        a=s.index[0].ceil('1D');s=s[a:];v=s.values[:len(s)//24*24]
        if len(v)<8736: continue
        bad=np.isnan(v);cs=np.r_[0,np.cumsum(bad)];st=np.arange(0,len(v)-8736+1,24);g=cs[st+8736]-cs[st];j=len(st)-1-np.argmin(g[::-1])
        if g[j]>40: continue
        z=pd.Series(v[st[j]:st[j]+8736]).interpolate(limit_direction='both').values;out.append(z)
    save(out,'heapo',zero=.05)
if w=='iflex':        # Norway, winter 2020/21 (phase 2), homes with at least 112 complete days
    d=pd.read_csv(R+'data/iflex/data_hourly.csv',usecols=['ID','From','Demand_kWh']);d['From']=pd.to_datetime(d.From,utc=True);out=[]
    d=d[d.From>='2020-08-01'];p=d.pivot_table(index='From',columns='ID',values='Demand_kWh');p=p.asfreq('1h');print(p.shape,p.index[0],p.index[-1],flush=True);a=p.index[0].ceil('1D');p=p[a:];V=p.values[:len(p)//24*24]
    g=np.isnan(V).mean(0);print('missing',np.quantile(g,[.1,.25,.5,.75,.9]));V=V[:,g<.005];V=pd.DataFrame(V).interpolate(limit_direction='both').values;save(list(V.T),'iflex',zero=.02)
if w=='dkheat':       # Denmark, district-heating meters, heating season 1 Oct 2018 to 28 Apr 2019 (210 days)
    z=zipfile.ZipFile(R+'data/dkheat/h.zip');out=[];a=pd.Timestamp('2018-10-01',tz='UTC');ix=pd.date_range(a,periods=210*24+1,freq='1h')
    for n in [i.filename for i in z.infolist() if '02_processed_final_data/' in i.filename and i.filename.endswith('.csv')]:
        d=pd.read_csv(z.open(n),usecols=['time_rounded','energy_heat_kwh','inlet_flow_energy_m3xC','back_flow_energy_m3xC']);d['t']=pd.to_datetime(d.time_rounded,utc=True);s=(d.set_index('t').energy_heat_kwh);s=s[~s.index.duplicated()].reindex(ix)
        if s.isna().mean()>.01: continue
        v=np.diff(s.interpolate(limit_direction='both').values);
        if v.min()<-1: continue
        out.append(np.clip(v,0,None))
    save(out,'dkheat',zero=.1,lo=.5)
