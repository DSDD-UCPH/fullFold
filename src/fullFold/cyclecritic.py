"""Minimal CycleCritic-style recycling early exit (analytic variant).

Idea from "Recycle only when you have to!" (Vaitl et al., arXiv 2610.40665):
read a cheap signal off the trunk after every recycle and stop recycling when
it says more cycles will not matter. The paper gates *designs* with learned
critics (kill when P(good) is low); this is the analytic, training-free
counterpart for plain prediction: stop when the trunk has converged.

Signal: after each trunk pass, apply AF3's own distogram head to the pair
representation and take the expected pairwise distance E[d_ij]. The change
between consecutive passes is summarised as the mean |dE[d]| in Angstrom over
(a) all valid token pairs (monomer fold) and (b) cross-chain pairs (interface;
complexes only). Recycling stops once both fall below ``tol`` after at least
``min_passes`` trunk passes. The loop is a ``while_loop`` inside the jitted
model, so the skipped passes are really skipped. Diffusion and the confidence
head always run once on the final trunk output.

Installed by swapping ``alphafold3.model.model.hk`` for a thin proxy whose
``fori_loop`` takes over only the ``recycle_body`` loop; everything else is
delegated to haiku unchanged.
"""

from __future__ import annotations

import inspect
import os

_STATE = {'tol': 0.01, 'min_passes': 3, 'fixed': 0, 'installed': False}


def install(tol: float = 0.01, min_passes: int = 3, fixed: int = 0) -> None:
    """``fixed`` > 0 runs exactly that many trunk passes (research control; ignores tol)."""
    _STATE.update(tol=float(tol), min_passes=max(2, int(min_passes)), fixed=int(fixed))
    if _STATE['installed']:
        return
    from alphafold3.model import model as af3_model
    af3_model.hk = _HaikuProxy(af3_model.hk)
    af3_model.distogram_head = _HeadReuse(af3_model.distogram_head)
    _STATE['installed'] = True


class _HeadReuse:
    """Make Model.__call__'s final DistogramHead reuse the loop's instance.

    Haiku uniquifies module names, so a second head would be 'distogram_head_1'
    and find no parameters. One shared instance keeps the parameter path.
    """

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def DistogramHead(self, *args, **kwargs):
        return _STATE.pop('head', None) or self._module.DistogramHead(*args, **kwargs)


class _HaikuProxy:
    def __init__(self, hk):
        self._hk = hk

    def __getattr__(self, name):
        return getattr(self._hk, name)

    def fori_loop(self, lower, upper, body, init):
        if getattr(body, '__name__', '') != 'recycle_body':
            return self._hk.fori_loop(lower, upper, body, init)
        return _converging_loop(self._hk, lower, upper, body, init)


def _converging_loop(hk, lower, upper, body, init):
    import jax
    import jax.numpy as jnp
    from alphafold3.model.network import distogram_head

    free = inspect.getclosurevars(body).nonlocals
    batch, evo = free['batch'], free['embedding_module']
    head = distogram_head.DistogramHead(
        distogram_head.DistogramHead.Config(), evo.global_config)
    _STATE['head'] = head
    tol, min_passes = _STATE['tol'], _STATE['min_passes']
    if _STATE['fixed']:
        upper = min(upper, _STATE['fixed'])
        tol = -1.0  # never 'converged': the loop ends at the fixed pass count

    mask = batch.token_features.mask.astype(bool)
    asym = batch.token_features.asym_id
    pair = mask[:, None] & mask[None, :]
    cross = pair & (asym[:, None] != asym[None, :])

    trace = bool(os.environ.get('FULLFOLD_CC_TRACE'))

    def expected_distance(emb):
        logits = head(batch, emb, return_distogram=True)['distogram']
        br = head_breaks(head.config)
        edges = jnp.concatenate([jnp.zeros(1), br, br[-1:] + (br[-1] - br[-2])])
        centres = 0.5 * (edges[:-1] + edges[1:])
        probs = jax.nn.softmax(logits, -1)
        return jnp.einsum('ijk,k->ij', probs, centres), probs

    def mean_abs(delta, m):
        return jnp.sum(jnp.where(m, delta, 0.0)) / jnp.maximum(jnp.sum(m), 1)

    def cond(c):
        i, _, _, _, d_all, d_if, _ = c
        converged = (i >= min_passes) & (d_all < tol) & (d_if < tol)
        return (i < upper) & ~converged

    def signals(i, emb, dist, probs, delta, tr):
        """Per-pass candidate signals, printed (trace mode only; research aid)."""
        prev_probs, prev_pair, prev_single = tr
        edges = head_breaks(head.config)
        contact = (jnp.concatenate([edges, edges[-1:] + 1.0]) <= 8.001).astype(jnp.float32)
        npair, ncross = jnp.maximum(pair.sum(), 1), jnp.maximum(cross.sum(), 1)
        masked = jnp.where(pair, delta, 0.0)
        tv = 0.5 * jnp.abs(probs - prev_probs).sum(-1)
        dcon = jnp.abs((probs - prev_probs) @ contact)
        ent = -(probs * jnp.log(probs + 1e-9)).sum(-1)
        dz = jnp.sqrt(jnp.sum(jnp.where(pair[..., None], (emb['pair'] - prev_pair) ** 2, 0.0)))
        zn = jnp.sqrt(jnp.sum(jnp.where(pair[..., None], emb['pair'] ** 2, 0.0)))
        ds = jnp.sqrt(jnp.sum(jnp.where(mask[:, None], (emb['single'] - prev_single) ** 2, 0.0)))
        sn = jnp.sqrt(jnp.sum(jnp.where(mask[:, None], emb['single'] ** 2, 0.0)))
        jax.debug.print(
            'CCTRACE pass={p} dE_all={a:.4f} dE_if={b:.4f} dE_p99={c:.4f} f1={d:.5f} f2={e:.5f} '
            'f1_if={f:.5f} tv={g:.5f} tv_if={h:.5f} dcon={j:.5f} zrel={k:.5f} srel={l:.5f} '
            'ent={m:.4f} ent_if={o:.4f}',
            p=i + 1, a=mean_abs(delta, pair), b=mean_abs(delta, cross),
            c=jnp.quantile(masked.reshape(-1), 0.99),
            d=((delta > 1.0) & pair).sum() / npair, e=((delta > 2.0) & pair).sum() / npair,
            f=((delta > 1.0) & cross).sum() / ncross,
            g=jnp.where(pair, tv, 0).sum() / npair, h=jnp.where(cross, tv, 0).sum() / ncross,
            j=jnp.where(pair, dcon, 0).sum() / npair, k=dz / zn, l=ds / sn,
            m=jnp.where(pair, ent, 0).sum() / npair, o=jnp.where(cross, ent, 0).sum() / ncross)

    def step(c):
        i, emb, key, prev, _, _, tr = c
        emb, key = body(i, (emb, key))
        dist, probs = expected_distance(emb)
        delta = jnp.abs(dist - prev)
        if trace:
            signals(i, emb, dist, probs, delta, tr)
            tr = (probs, emb['pair'], emb['single'])
        first = i == 0
        d_all = jnp.where(first, jnp.inf, mean_abs(delta, pair))
        d_if = jnp.where(first, jnp.inf, mean_abs(delta, cross))
        d_if = jnp.where(jnp.any(cross), d_if, 0.0)
        return i + 1, emb, key, dist, d_all, d_if, tr

    emb0, key0 = init
    n = emb0['pair'].shape[0]
    tr0 = (jnp.zeros((n, n, head.config.num_bins), jnp.float32),
           jnp.zeros_like(emb0['pair']), jnp.zeros_like(emb0['single'])) if trace else None
    carry = (jnp.int32(lower), emb0, key0, jnp.zeros((n, n), jnp.float32),
             jnp.float32(jnp.inf), jnp.float32(jnp.inf), tr0)
    i, emb, key, _, d_all, d_if, _ = hk.while_loop(cond, step, carry)
    jax.debug.print(
        'fullFold cyclecritic: trunk passes {i}/{n} dE[d] all={a:.3f} iface={b:.3f} A',
        i=i, n=upper, a=d_all, b=d_if)
    return emb, key


def head_breaks(cfg):
    import jax.numpy as jnp
    return jnp.linspace(cfg.first_break, cfg.last_break, cfg.num_bins - 1)
