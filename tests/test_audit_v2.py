import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from socdt import ecm
from socdt.bms import BMSErrorModel, reported_soc
from socdt.episodes import _resample, build_cell_episodes, reference_capacities
from socdt.io_nasa import Step
from socdt.twin import EKFConfig, run_twin, run_twin_tv, coulomb_twin


def step(k, comment, typ, start, duration, current, voltage=3.7, n=61):
    rt = np.linspace(0, duration, n)
    return Step(k, comment, typ, start+rt, rt, np.full(n, voltage),
                np.full(n, current), np.full(n, 25.0), '')


def test_failed_and_skipped_pulses_still_advance_charge(monkeypatch):
    steps = [step(0,'reference discharge','D',0,7200,1),
             step(1,'pulsed load (rest)','R',7300,60,0),
             step(2,'pulsed load (discharge)','D',7360,360,1),
             step(3,'pulsed load (rest)','R',7720,60,0),
             step(4,'pulsed load (discharge)','D',7780,360,1,n=10),
             step(5,'pulsed load (rest)','R',8140,60,0),
             step(6,'pulsed load (discharge)','D',8200,360,1),
             step(7,'pulsed load (rest)','R',8560,60,0),
             step(8,'reference discharge','D',9000,7200,1)]
    calls=[]
    def fit(fun,x0,**kwargs):
        calls.append(1)
        return SimpleNamespace(success=len(calls)>1,x=x0,fun=np.zeros(4),nfev=1,optimality=0.)
    monkeypatch.setattr(ecm,'least_squares',fit)
    out=ecm.fit_pulses('A',steps)
    assert out.step.tolist()==[6]
    assert out.z.iloc[0]==pytest.approx(1-(.1+.1+.05)/2)


def test_bin_current_is_charge_conserving_for_bms_and_coulomb():
    t=np.array([0.,5.,10.,15.,20.,30.]); i=np.array([0.,4.,4.,1.,1.,3.])
    grid, interval,v,temp,q=_resample(t,i,np.ones(len(t))*3.7,np.ones(len(t))*25)
    point=i[np.searchsorted(t,grid,side='right')-1]
    ep=pd.DataFrame(dict(t_s=grid,current_a=point,current_interval_a=interval,voltage_v=v))
    z=1-q/2
    np.testing.assert_allclose(reported_soc(grid,point,2,1,BMSErrorModel(0,0,1e-12),interval_current_a=interval),z,atol=1e-11)
    np.testing.assert_allclose(coulomb_twin(ep,2),z,atol=1e-12)
    assert not np.allclose(coulomb_twin(ep.drop(columns='current_interval_a'),2),z)


def test_ekf_uses_interval_for_propagation_and_point_for_voltage():
    t=np.array([0.,10.,20.]); point=np.array([0.,4.,1.]); interval=np.array([0.,2.,3.]); cap=2.
    z=1-np.cumsum(interval*np.diff(t,prepend=0))/(3600*cap)
    vals=dict(r0=.08,r1=.03,tau1=40.,r2=.04,tau2=500.)
    pm=ecm.ParamModel({k:np.array([np.log(v),0.,0.,0.]) for k,v in vals.items()})
    zg=ecm.Z_GRID; oc=ecm.OCVModel(zg,3.2+zg,np.ones(len(zg)))
    v1=v2=0.; voltage=[]
    for k in range(len(t)):
        if k:
            a1=np.exp(-10/40); a2=np.exp(-10/500)
            v1=a1*v1+.03*(1-a1)*interval[k]; v2=a2*v2+.04*(1-a2)*interval[k]
        voltage.append(oc(z[k])-.08*point[k]-v1-v2)
    ep=pd.DataFrame(dict(t_s=t,current_a=point,current_interval_a=interval,voltage_v=voltage))
    for result in [run_twin(ep,oc,pm,cap,0.),run_twin_tv(ep,oc,pm,cap,np.zeros(len(t)))]:
        np.testing.assert_allclose(result[0],z,atol=1e-10)
        np.testing.assert_allclose(result[2],0.,atol=1e-10)


def test_reference_capacity_has_completion_time():
    ref=reference_capacities([step(0,'reference discharge','D',10,7200,1)])
    assert ref.t.iloc[0]==10
    assert ref.t_available.iloc[0]==7210


def test_invalid_interval_current_rejected():
    with pytest.raises(ValueError,match='interval current'):
        reported_soc([0.,10.],[1.,2.],2,1,BMSErrorModel(0,0),interval_current_a=[0.,np.nan])


def test_duplicate_step_boundary_preserves_integrated_charge():
    # Current changes from 1 A to 4 A at t=10. A duplicate timestamp is a
    # physical transition, not a positive-duration interval.
    t=np.array([0.,10.,10.,20.]); i=np.array([1.,1.,4.,4.])
    grid,interval,v,temp,q=_resample(t,i,np.array([4.,3.9,3.6,3.5]),np.full(4,25.))
    np.testing.assert_allclose(interval[1:],[1.,4.])
    np.testing.assert_allclose(q,[0.,10/3600,50/3600])
    assert v[1]==pytest.approx(3.6)


def test_nested_source_partition_and_duplicate_sample_rejection(monkeypatch):
    from socdt import pipeline
    cells=['A','B','C','D']
    eps=pd.DataFrame([dict(cell=c,episode_id=c+'_e',soh=.9,soh_causal=.8,age_days=1,throughput_ah=1,archive=2,c_last_ref_ah=2.) for c in cells])
    smp=pd.DataFrame([dict(cell=c,episode_id=c+'_e',k=k,t_s=k*10.,current_a=1.,current_interval_a=1.,voltage_v=3.8,z_ref=1-k/720.) for c in cells for k in range(2)])
    ocvs=pd.DataFrame([dict(cell=c,test=0,z=z,ocv=3.2+z) for c in cells for z in [0.,1.]])
    pul=pd.DataFrame([dict(cell=c,rmse_v=.001,z=z,fade=f,fade_causal=f,**{p:.1 for p in ecm.PARAMS}) for c in cells for z,f in [(.2,.1),(.4,.3),(.6,.1),(.8,.2)]])
    original=ecm.ParamModel.fit
    seen=[]
    def fit(p,*a,**kw):
        seen.append(set(p.cell)); return original(p,*a,**kw)
    monkeypatch.setattr(ecm.ParamModel,'fit',staticmethod(fit))
    out=pipeline.run_loco(eps,smp,ocvs,pul,['A','B','C'],42,estimator='coulomb')
    assert set(out.cell)=={'A','B','C'}
    assert seen==[{'B','C'},{'A','C'},{'A','B'}]
    with pytest.raises(pd.errors.MergeError):
        # Duplicate the key, not the time, to reach the merge check.
        smp2=smp.copy(); smp2.loc[1,'k']=0
        pipeline.run_loco(eps,smp2,ocvs,pul,['A','B','C'],42,estimator='coulomb')
