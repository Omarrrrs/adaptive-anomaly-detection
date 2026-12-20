import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiment import flight, adaptive, metrics, NegativeSelection, FAULT, DRIFT, T, ROOT

def test_split_and_labels():
    tr=set(range(12)); va=set(range(100,106)); te=set(range(200,220))
    assert not tr&va and not tr&te and not va&te
    a,y=flight(200,True,True)
    assert a.shape==(480,6) and np.isfinite(a).all() and y.sum()==200
    assert not y[:FAULT].any() and not flight(200,True,False)[1].any()
    assert np.array_equal(a,flight(200,True,True)[0])

def test_adaptation_causal():
    score=lambda x: np.linalg.norm(x,axis=1)
    x=np.ones((90,2)); z=x.copy(); z[60:]=100
    for gate in [False,True]:
        assert np.allclose(adaptive(score,x,2,gate)[:60],adaptive(score,z,2,gate)[:60])

def test_negative_selection():
    x=np.zeros((20,2)); m=NegativeSelection().fit(x,3)
    assert (np.linalg.norm(m.centers,axis=1)-m.radii>=.65-1e-10).all()
    assert m.score(x).shape==(20,)

def test_alarm_metrics():
    y=flight(200,False,True)[1]; s=np.zeros(T); s[10:12]=2;s[FAULT+5:]=2
    m=metrics(y,s,1,False)
    assert m['delay_capped_s']==5 and m['detected']==1
    assert np.isclose(m['false_alarms_hour'],3600/FAULT)
    assert np.isclose(m['recall'],195/200)
    assert metrics(y,np.zeros(T),1,False)['delay_capped_s']==200

def test_output_grain():
    df=pd.read_csv(ROOT/'results/flight_metrics.csv')
    assert len(df)==1200 and not df.duplicated(['seed','flight','scenario','model']).any()
    assert df.ap.dropna().between(0,1).all() and df.recall.dropna().between(0,1).all()
    assert df.loc[df.scenario.isin(['stable','drift']),'ap'].isna().all()
    assert len(pd.read_csv(ROOT/'results/contrasts.csv'))==4
