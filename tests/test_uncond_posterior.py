"""Behavioral checks for causal windows and differentiable posterior guidance."""
import numpy as np
import pytest
import torch


def api():
    from training import uncond_posterior
    return uncond_posterior


def window():
    return np.arange(np.datetime64('2020-01-01T01','h'),
                     np.datetime64('2020-01-02T01','h')).astype('datetime64[s]')


def test_window_requires_exact_24_past_and_current_hours():
    p=api()
    t=window()
    p.validate_window(t,'2020-01-02T00:00:00')
    for bad in (t[:-1],t+np.timedelta64(1,'h'),t[::-1]):
        with pytest.raises(ValueError):
            p.validate_window(bad,'2020-01-02T00:00:00')


def test_mur_requires_available_and_support_times_unless_explicitly_unverified():
    p=api()
    with pytest.raises(ValueError):
        p.validate_window(window(),window()[-1],mur_time='2020-01-01T09:00:00')
    info=p.validate_window(window(),window()[-1],mur_time='2020-01-01T09:00:00',
                           allow_unverified_mur=True)
    assert info['mur_realtime_verified'] is False
    for field in ('mur_time','mur_available_time','mur_support_end'):
        args=dict(mur_time='2020-01-01T09:00:00',
                  mur_available_time='2020-01-01T20:00:00',
                  mur_support_end='2020-01-01T12:00:00')
        args[field]='2020-01-02T01:00:00'
        with pytest.raises(ValueError):
            p.validate_window(window(),window()[-1],allow_unverified_mur=True,**args)


def test_hidden_values_and_land_do_not_change_likelihood():
    p=api()
    x=torch.zeros(1,24,1,8,8,requires_grad=True)
    E=torch.ones_like(x)
    E[:,:,:,:,0]=0
    m=torch.zeros_like(x,dtype=torch.bool)
    m[:,0,0,0,1]=True
    m[:,:,:,:,0]=True
    y=torch.full_like(x,float('nan'))
    y[m]=1
    first=p.GaussianObservation(y,m,.5)
    loss=first.loss(x,E)
    assert loss.item()==2.0
    loss.sum().backward()
    assert x.grad[0,0,0,0,1].item()==-4.0
    assert torch.count_nonzero(x.grad).item()==1
    y[~m]=123456
    y[:,:,:,:,0]=999
    second=p.GaussianObservation(y,m,.5)
    assert second.loss(x,E).item()==2.0


def test_background_only_sees_current_frame_block_mean():
    p=api()
    x=torch.zeros(1,24,1,8,8,requires_grad=True)
    y=torch.ones(1,1,1,8,8)
    term=p.GaussianObservation(y,torch.ones_like(y,dtype=torch.bool),1.,
                               frame_indices=(-1,),block=4,name='mur')
    E=torch.ones_like(x)
    assert term.loss(x,E).item()==0.5
    checker=torch.tensor([[1.,-1.],[-1.,1.]]).repeat(4,4)
    perturbed=x.detach().clone()
    perturbed[0,-1,0]=checker
    perturbed[:,0]=100
    assert term.loss(perturbed,E).item()==0.5
    term.loss(x,E).sum().backward()
    assert torch.count_nonzero(x.grad[:,:-1]).item()==0
    assert torch.count_nonzero(x.grad[:,-1]).item()==64


class GaussianDenoiser(torch.nn.Module):
    """Exact unit-Gaussian clean posterior mean for an analytic test problem."""
    sigma_min=.02
    sigma_max=2.

    def __init__(self):
        super().__init__()
        self.seen=[]

    def forward(self,x,sigma,E):
        self.seen.append(bool(torch.all(x[E==0]==0)))
        return x/(1+sigma**2)*E


def test_likelihood_gradient_through_denoiser_matches_finite_difference():
    p=api()
    net=GaussianDenoiser().eval()
    x=torch.zeros(1,24,1,8,8,dtype=torch.float64,requires_grad=True)
    E=torch.ones_like(x)
    y=torch.zeros_like(x)
    y[0,-1,0,0,0]=1
    m=y.bool()
    term=p.GaussianObservation(y,m,.5)
    loss=term.loss(net(x,torch.tensor(.5),E),E).sum()
    grad=torch.autograd.grad(loss,x)[0]
    assert grad[0,-1,0,0,0].item()==pytest.approx(-3.2)
    eps=1e-5
    a=x.detach().clone()
    a[0,-1,0,0,0]+=eps
    b=x.detach().clone()
    b[0,-1,0,0,0]-=eps
    fd=(term.loss(net(a,torch.tensor(.5),E),E)-term.loss(net(b,torch.tensor(.5),E),E))/(2*eps)
    assert grad[0,-1,0,0,0].item()==pytest.approx(fd.item(),rel=1e-5)


def test_posterior_changes_with_observations_and_projects_every_network_input():
    p=api()
    net=GaussianDenoiser().eval()
    E=torch.ones(1,24,1,8,8)
    E[:,:,:,:,0]=0
    m=E.bool()
    y=torch.zeros_like(E)
    term=p.GaussianObservation(y,m,.5)
    args=dict(steps=12,seed=312,max_guidance_rms=.2)
    guided=p.posterior_heun_sample(net,E,[term],**args)
    prior=p.posterior_heun_sample(net,E,[],**args)
    assert guided.current.shape==(1,1,8,8)
    assert guided.sequence is None
    assert torch.isfinite(guided.current).all()
    assert guided.current.square().sum()<prior.current.square().sum()
    shifted=p.posterior_heun_sample(net,E,[p.GaussianObservation(y+1,m,.5)],**args)
    assert not torch.equal(guided.current,shifted.current)
    assert torch.equal(guided.current,p.posterior_heun_sample(net,E,[term],**args).current)
    assert all(net.seen)
    assert guided.current[:,:,:,0].abs().max()==0
    assert any(t['guidance_rms']>0 for t in guided.trace)


def test_no_observations_matches_original_sampler_and_zero_guidance():
    p=api()
    from training.uncond_edm import uncond_heun_sample
    net=GaussianDenoiser().eval()
    E=torch.ones(1,24,1,8,8)
    E[:,:,:,:,0]=0
    empty=p.GaussianObservation(torch.full_like(E,float('nan')),torch.zeros_like(E,dtype=torch.bool),1.)
    expected=uncond_heun_sample(net,E,steps=4,seed=9)
    actual=p.posterior_heun_sample(net,E,[empty],steps=4,seed=9,return_sequence=True)
    assert torch.equal(actual.sequence,expected)
    zero=p.posterior_heun_sample(net,E,[p.GaussianObservation(E,E.bool(),1.)],
                                 steps=4,seed=9,guidance_scale=0,return_sequence=True)
    assert torch.equal(zero.sequence,expected)


def test_invalid_domain_and_observation_error_are_rejected():
    p=api()
    E=torch.ones(1,24,1,8,8)
    with pytest.raises(ValueError):
        p.GaussianObservation(E,E.bool(),0.)
    with pytest.raises(ValueError):
        p.GaussianObservation(torch.full_like(E,float('nan')),E.bool(),1.)
    E[:,0,0,0,0]=0
    with pytest.raises(ValueError):
        p.posterior_heun_sample(GaussianDenoiser().eval(),E,[],steps=2)


def write_case(path,**changes):
    fields=dict(times=window().astype(str),target_time=str(window()[-1]),units='degC',
                observed=np.full((24,8,8),27.,dtype='f4'),valid=np.ones((24,8,8),dtype=bool),
                E=np.ones((8,8),dtype=bool),patch_yx=np.array([50,20]),
                lat=(28.-np.arange(8)*.02).astype('f4'),
                lon=(104.4+np.arange(8)*.02).astype('f4'))
    fields.update(changes)
    np.savez(path,**fields)


def test_window_loader_normalizes_degc_and_never_uses_hidden_values(tmp_path):
    from scripts.infer_uncond_posterior import load_window
    path=tmp_path/'input.npz'
    valid=np.ones((24,8,8),dtype=bool)
    valid[3]=False
    observed=np.full((24,8,8),27.,dtype='f4')
    observed[3]=np.nan
    write_case(path,observed=observed,valid=valid)
    case=load_window(path,dict(norm=dict(mu=26.,scale=2.)),np.ones((701,951),dtype=bool))
    assert np.isfinite(case['normalized_observed']).all()
    assert case['normalized_observed'][0,0,0]==.5
    assert np.all(case['normalized_observed'][3]==0)
    assert not case['valid'][3].any()


def test_window_loader_rejects_wrong_units_grid_and_domain(tmp_path):
    from scripts.infer_uncond_posterior import load_window
    path=tmp_path/'input.npz'
    manifest=dict(norm=dict(mu=26.,scale=2.))
    ocean=np.ones((701,951),dtype=bool)
    for change in (dict(units='K'),dict(lat=np.arange(8)),dict(E=np.zeros((8,8),dtype=bool))):
        write_case(path,**change)
        with pytest.raises(ValueError):
            load_window(path,manifest,ocean)


def test_unphysical_current_field_cannot_pass_output_validation():
    from scripts.infer_uncond_posterior import field_diagnostics
    current=np.array([[27.,47.5],[np.nan,-14.1]])
    E=np.array([[True,True],[False,True]])
    result=field_diagnostics(current,E)
    assert result['finite_ocean'] is True
    assert result['physical_range_pass'] is False
    assert result['out_of_range_ocean_pixels']==2
    current[0,1]=28
    current[1,1]=25
    assert field_diagnostics(current,E)['physical_range_pass'] is True


def test_full_field_blend_and_recomputed_gradient_match_direct_model():
    p=api()
    net=GaussianDenoiser().eval()
    tiled=p.TiledDenoiser(net,patch=8,stride=5)
    E=torch.ones(1,24,1,13,17)
    E[:,:,:,:,0]=0
    torch.manual_seed(991)
    x=(torch.randn_like(E)*E).requires_grad_(True)
    sigma=torch.tensor(.7)
    result=tiled(x,sigma,E)
    expected=x/(1+.7**2)*E
    assert torch.allclose(result,expected,atol=1e-6)
    (result.square().sum()/2).backward()
    # Analytic derivative of 0.5*sum((x/(1+s^2))^2), including every overlap.
    assert torch.allclose(x.grad,x.detach()/(1+.7**2)**2*E,atol=1e-6)
    assert tiled.last_diagnostics['min_weight_sum']>0
    assert tiled.last_diagnostics['tiles']>1


def test_tiling_rejects_unsupported_sparse_ocean_tiles_but_covers_all_ocean():
    p=api()
    class CoverageDenoiser(GaussianDenoiser):
        def __init__(self):
            super().__init__()
            self.fractions=[]
        def forward(self,x,sigma,E):
            self.fractions.append(float(E.mean()))
            return super().forward(x,sigma,E)
    net=CoverageDenoiser().eval()
    tiled=p.TiledDenoiser(net,patch=8,stride=4)
    E=torch.zeros(1,24,1,13,17)
    E[:,:,:,5,:]=1
    E[:,:,:,7:,:]=1
    x=E.clone()
    result=tiled(x,torch.tensor(.5),E)
    assert torch.allclose(result[E.bool()],torch.full_like(result[E.bool()],.8))
    assert min(net.fractions)>=.3
    assert tiled.last_diagnostics['rejected_tiles']>0
    tiny=torch.zeros_like(E)
    tiny[:,:,:,0,0]=1
    with pytest.raises(ValueError):
        tiled(tiny,torch.tensor(.5),tiny)


def test_background_handles_partial_blocks_on_701_by_951_style_grid():
    p=api()
    x=torch.zeros(1,24,1,9,11)
    y=torch.ones(1,1,1,9,11)
    term=p.GaussianObservation(y,y.bool(),1.,frame_indices=(-1,),block=8)
    assert term.loss(x,torch.ones_like(x)).item()==0.5


def test_recomputed_vjp_matches_real_temporal_network_with_checkpointing():
    import yaml
    from pathlib import Path
    from training.uncond_edm import build_uncond_model
    p=api()
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/model/uncond_edm_multiscale.yaml').read_text())
    torch.manual_seed(92)
    net=build_uncond_model(cfg,1.,small=True).eval()
    with torch.no_grad():
        for name,value in net.named_parameters():
            if 'out_conv.weight' in name or 'temporal.out_projection.weight' in name or 'temporal.conv2.weight' in name:
                value.normal_(0,.02)
    net.requires_grad_(False)
    p.enable_posterior_checkpoint(net,2)
    tiled=p.TiledDenoiser(net,patch=16,stride=12)
    x=torch.randn(1,24,1,20,24,requires_grad=True)
    E=torch.ones_like(x)
    sigma=torch.tensor(.8)
    probe=torch.randn_like(x)
    actual=tiled(x,sigma,E)
    actual_grad=torch.autograd.grad((actual*probe).sum(),x)[0]
    direct=torch.zeros_like(x)
    for y,z,weight in tiled._layout(x):
        direct[...,y:y+16,z:z+16]+=net(x[...,y:y+16,z:z+16],sigma,E[...,y:y+16,z:z+16])*weight
    expected_grad=torch.autograd.grad((direct*probe).sum(),x)[0]
    assert torch.allclose(actual,direct,atol=1e-6,rtol=1e-5)
    assert torch.allclose(actual_grad,expected_grad,atol=2e-5,rtol=2e-4)
    assert all(value.grad is None for value in net.parameters())


def test_preparation_keeps_missing_hours_instead_of_shifting_future_data(tmp_path):
    import json
    from scripts.prepare_posterior_window import prepare_window
    cache=tmp_path/'cache'
    (cache/'llc').mkdir(parents=True)
    (cache/'jaxa').mkdir()
    data=tmp_path/'data'
    data.mkdir()
    manifest=data/'manifest.json'
    manifest.write_text(json.dumps(dict(cache=str(cache/'llc'))))
    np.savez(data/'domain.npz',ocean=np.ones((2,2),dtype=bool))
    rows=[dict(time=str(window()[0])),dict(time=str(window()[-1]))]
    (cache/'jaxa/index.json').write_text(json.dumps(rows))
    np.save(cache/'jaxa/done.npy',np.ones(2,dtype=bool))
    np.array([np.full((2,2),27.),np.full((2,2),28.)],dtype='f4').tofile(cache/'jaxa/sst.dat')
    np.full((2,2,2),4,dtype='u1').tofile(cache/'jaxa/ql.dat')
    packed=prepare_window(manifest,str(window()[-1]))
    assert packed['observed'].shape==(24,2,2)
    assert np.all(packed['observed'][0]==27)
    assert np.all(packed['observed'][-1]==28)
    assert not packed['valid'][1:-1].any()
    assert np.isnan(packed['observed'][1:-1]).all()
    assert len(packed['missing_hours'])==22


def test_optional_bf16_features_leave_weights_unchanged_and_keep_state_gradients():
    import copy
    import yaml
    from pathlib import Path
    from training.uncond_edm import build_uncond_model
    p=api()
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/model/uncond_edm_multiscale.yaml').read_text())
    torch.manual_seed(17)
    base=build_uncond_model(cfg,1.,small=True).eval().requires_grad_(False)
    with torch.no_grad():
        for name,value in base.named_parameters():
            if 'out_conv.weight' in name:
                value.normal_(0,.02)
    low=copy.deepcopy(base)
    p.enable_posterior_checkpoint(low,2,bf16_features=True)
    x=torch.randn(1,24,1,16,16,requires_grad=True)
    E=torch.ones_like(x)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        expected=base(x,torch.tensor(.3),E)
        actual=low(x,torch.tensor(.3),E)
        gradient=torch.autograd.grad(actual.square().mean(),x)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().max()>0
    assert torch.allclose(actual,expected,atol=.015,rtol=.015)
    for first,second in zip(base.parameters(),low.parameters()):
        assert first.dtype==second.dtype==torch.float32 and torch.equal(first,second)


def test_inference_checkpoint_rewrite_preserves_original_vendor_forward_and_gradient():
    import copy
    import yaml
    from pathlib import Path
    from training.uncond_edm import build_uncond_model
    p=api()
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/model/uncond_edm_multiscale.yaml').read_text())
    torch.manual_seed(19)
    original=build_uncond_model(cfg,1.,small=True).eval().requires_grad_(False)
    with torch.no_grad():
        for name,value in original.named_parameters():
            if 'out_conv.weight' in name or 'temporal.conv2.weight' in name or 'temporal.out_projection.weight' in name:
                value.normal_(0,.02)
    checked=copy.deepcopy(original)
    p.enable_posterior_checkpoint(checked,2,decoder_device='cpu')
    x=torch.randn(1,24,1,16,16,requires_grad=True)
    E=torch.ones_like(x)
    probe=torch.randn_like(x)
    first=original(x,torch.tensor(.4),E)
    grad_first=torch.autograd.grad((first*probe).sum(),x)[0]
    second=checked(x,torch.tensor(.4),E)
    grad_second=torch.autograd.grad((second*probe).sum(),x)[0]
    assert torch.allclose(first,second,atol=1e-6,rtol=1e-5)
    assert torch.allclose(grad_first,grad_second,atol=2e-5,rtol=2e-4)
