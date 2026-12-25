"""Offline reproduction of archived numeric experiments. Run from a clean checkout."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from models.layers import M2
from models.regression import standardize, fit_binomial, binomial_nll
from verify import verify

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'replay'


def integrity():
    for line in (ROOT / 'CHECKSUMS.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'File mismatch: {name}')


def paired():
    """Reconstruct paired success from the two individual correctness flags."""
    for flags, file, keys in [('pilot_flags', 'pilot', ['unit', 'model', 'seed']),
                              ('paired_flags', 'scores', ['unit', 'arm', 'seed'])]:
        params = dict(dtype={'seed': str}, keep_default_na=False)
        bits = pd.read_csv(DATA / (flags + '.csv'), **params)
        scores = pd.read_csv(ROOT / 'paired' / (file+'.csv'), **params)
        both = scores.merge(bits, on=keys, validate='one_to_one')
        assert len(both) == len(bits) == len(scores)
        assert both[['first','second']].isin([0, 1]).all().all()
        assert (both['both'] == both['first'] * both['second']).all()
        if 'correct_count' in both:
            assert (both.correct_count == both['first'] + both['second']).all()
        print(f'{file}: {len(bits)} paired rows across {bits.unit.nunique()} distinct units verified')


def classifier():
    """Repeat the five original M2 fits using the archived encoder outputs."""
    cfg = json.loads((DATA / 'classifier.json').read_text())
    with np.load(DATA / 'classifier.npz', allow_pickle=False) as d:
        split, expected = d['split'], d['expected']
        x, a, b, y = [torch.from_numpy(d[k]) for k in ('x', 'a', 'b', 'target')]
    fit = np.flatnonzero(split == 'fit')
    held = np.flatnonzero(split != 'fit')
    assert len(fit) == 5904 and len(held) == 5058
    assert expected.shape == (len(cfg['seeds']), len(held))
    weight = y[fit].bincount().float().rsqrt()
    for i, seed in enumerate(cfg['seeds']):
        # Instantiate the original layers in order to reproduce their initialisation.
        torch.manual_seed(seed)
        head = M2(torch.zeros(cfg['code_count'], 64)).head
        rng = torch.Generator().manual_seed(seed + 600)
        batches = torch.randint(len(fit), (cfg['steps'],cfg['batch']), generator=rng)
        opt = torch.optim.AdamW(head.parameters(), lr=cfg['lr'])
        for indices in batches:
            ix = torch.as_tensor(fit)[indices]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(x[ix],a[ix],b[ix]),y[ix],weight=weight)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = head.eval()(x,a,b).argmax(-1).numpy()
        np.testing.assert_array_equal(pred[held], expected[i])
        primary = split == cfg['primary_split']
        print(f'M2 {seed}: {len(held)} held-out predictions matched, '
              f'{sum(pred[primary] == y.numpy()[primary])}/{primary.sum()} correct on primary split')


def regression():
    """Select a penalty on validation rows. Refit once and check saved test outputs."""
    cfg = json.loads((DATA / 'regression.json').read_text())
    meta = pd.read_csv(DATA / 'observations.csv')
    assert meta.row.is_unique and meta.row.is_monotonic_increasing
    assert meta.groupby('group').split.nunique().max() == 1
    x = np.concatenate([np.load(DATA / f'features-{j}.npz', allow_pickle=False)['x']
                        for j in range(3)])
    assert x.shape == (len(meta), 288) and np.isfinite(x).all()
    tr, va, te = [(meta.split == s).to_numpy() for s in ('train','validation','test')]
    assert (tr.sum(), va.sum(), te.sum()) == (35098,7566,8817)
    assert (tr | va | te).all()
    use = tr | va
    groups, ix = np.unique(meta.group[te].to_numpy(), return_inverse=True)
    assert len(groups) == 27 and meta.group[use].nunique() == 109
    high = meta.high.to_numpy(float)
    ref = pd.read_csv(ROOT / 'efficiency/predictions.csv').set_index(['pool','model','context_id']).sort_index()
    metrics = json.loads((ROOT / 'efficiency/metrics.json').read_text())
    xf, xv, _, _ = standardize(x[tr], x[va])
    xt, xq, _, _ = standardize(x[use], x[te])
    for pool, archive in cfg['expected'].items():
        low = meta[pool].to_numpy(float)
        losses = {}
        for alpha in cfg['penalties']:
            w = fit_binomial(xf,low[tr],high[tr],alpha)
            losses[alpha] = binomial_nll(low[va],high[va],xv@w[1:] + w[0])
            np.testing.assert_allclose(losses[alpha],archive['validation_nll'][str(alpha)],atol=1e-7,rtol=0)
        alpha = min(losses, key=losses.get)
        assert alpha == archive['alpha']
        w = fit_binomial(xt, low[use], high[use], alpha)
        fixed = np.log(low[use].sum()/high[use].sum())
        a, b = [np.bincount(ix, weights=v[te]) for v in (low, high)]
        truth = np.log((a + 0.5)/(b + 0.5))
        scores = {}
        for name,z in [('fixed_recognition_calibrated',np.full(te.sum(),fixed)),
                       ('N1_conv', xq@w[1:] + w[0])]:
            fitted = np.bincount(ix, weights=(low[te]+high[te])*expit(z))
            estimate = np.log((fitted+0.5)/(a+b-fitted+0.5))
            saved = ref.loc[(pool,name)].loc[groups]
            np.testing.assert_allclose(truth, saved.observed_log_ratio, atol=1e-10,rtol=0)
            np.testing.assert_allclose(estimate, saved.predicted_log_ratio, atol=1e-5,rtol=0)
            scores[name] = np.mean((truth-estimate)**2)**0.5
            result = metrics[pool]['models'][name]
            np.testing.assert_allclose(scores[name], result['rmse'], atol=1e-6,rtol=0)
            np.testing.assert_allclose(binomial_nll(low[te],high[te],z), result['read_nll'], atol=1e-7,rtol=0)
        baseline, fitted = scores.values()
        print(f'{pool}: RMSE {baseline:.6f} -> {fitted:.6f} ({100*(1-fitted/baseline):.2f}% lower)')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so validation checks remain enabled.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    integrity()
    paired()
    classifier()
    regression()
    verify()
