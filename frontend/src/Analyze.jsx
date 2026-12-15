import React, { useState } from 'react'
import { post, pct, f2, col, Svg, Tag, Spin, Err } from './util.jsx'

function Endpoint({ e }) {
  const [open, setOpen] = useState(false)
  return (<div className="ep" onClick={() => setOpen(!open)}>
    <div>{e.name}<small>{e.pathway}</small></div>
    <div className="track"><div className="fill" style={{ width: e.score * 100 + '%', background: col(e.label) }} /></div>
    <div style={{ textAlign: 'right' }}><Tag cls={e.label}>{e.label === 'non-toxic' ? 'NON-TOXIC' : e.label}</Tag>{e.tier && <small className={'conf ' + e.tier}>{e.tier} confidence</small>}</div>
    <div className={'detail' + (open ? ' show' : '')}>
      <div className="note" style={{ marginBottom: 6 }}>Ensemble score {f2(e.score)} · model disagreement {f2(e.spread)} (z-units)</div>
      {Object.entries(e.models).map(([m, v]) => <div className="mrow" key={m}><span>{m}</span><div className="mini"><div style={{ width: v * 100 + '%' }} /></div><span>{f2(v)}</span></div>)}
    </div></div>)
}

function Result({ r }) {
  const tox = r.n_toxic, unc = r.n_uncertain
  const vc = tox >= 3 ? ['var(--redbg)', 'var(--red)', 'High concern'] : tox >= 1 ? ['var(--ambbg)', 'var(--amb)', 'Moderate concern']
    : unc >= 6 ? ['var(--ambbg)', 'var(--amb)', 'Inconclusive'] : ['var(--grnbg)', 'var(--grn)', 'Low concern']
  const inside = r.domain === 'inside'
  return (<div className="tabs-panel">
    <div className="grid g2">
      <div className="card"><Svg html={r.svg} />
        <p className="note" style={{ wordBreak: 'break-all', margin: '10px 0 0' }}><b>Canonical SMILES</b><br />{r.canonical}</p>
        <div className="grid" style={{ gridTemplateColumns: '1fr 1fr 1fr', marginTop: 12 }}>
          <div className="kpi"><b>{r.mw.toFixed(0)}</b><span>Mol. weight</span></div><div className="kpi"><b>{r.logp.toFixed(1)}</b><span>logP</span></div><div className="kpi"><b>{r.heavy}</b><span>Heavy atoms</span></div></div></div>
      <div className="card">
        <div className="verdict" style={{ background: vc[0], color: vc[1] }}>{vc[2]} — {tox} endpoint{tox === 1 ? '' : 's'} predicted toxic, {unc} uncertain of 12</div>
        <div className="grid g3" style={{ marginBottom: 14 }}>
          <div className="kpi"><b>{f2(r.mean_risk)}</b><span>Mean risk score</span></div><div className="kpi"><b>{f2(r.max_risk)}</b><span>Highest endpoint</span></div>
          <div className="kpi"><b>{f2(r.similarity)}</b><span>Similarity to training set</span></div></div>
        <div className={inside ? 'note' : 'warn'} style={{ marginBottom: 12 }}><b>Reliability:</b> {inside ? 'structurally similar to the training data.' : 'unfamiliar structure, lower accuracy expected.'} <b>{r.endpoints.filter(e => e.tier === 'high').length}</b> of 12 endpoint calls are high-confidence (top 30% most decisive scores, where measured accuracy is highest).</div>
        <h3>Endpoint predictions <span className="note" style={{ textTransform: 'none', letterSpacing: 0 }}>(click a row for per-model detail)</span></h3>
        {[...r.endpoints].sort((a, b) => b.score - a.score).map(e => <Endpoint key={e.name} e={e} />)}
        <p className="note" style={{ marginTop: 10 }}>Labels come from conformal prediction at 80% target coverage: <b>UNCERTAIN</b> means the evidence does not support a confident call, so the compound should be tested or reviewed.</p>
      </div></div>

    <div className="card"><h3>Structural alerts (Brenk / PAINS filters)</h3>
      {r.alerts.length ? <><div className="grid g4">{r.alerts.map(a => <div className="cardsm" key={a.name}><Svg html={a.svg} /><b>{a.name}</b><div className="note">{a.source}</div></div>)}</div>
        <p className="note" style={{ marginTop: 10 }}>Highlighted atoms match known problematic substructures. Compare with the model's call: disagreement is a reason for manual review.</p></>
        : <p className="note">No known problematic substructures matched.</p>}</div>

    <div className="card"><h3>Evidence by example: most similar known compounds</h3>
      <div className="grid" style={{ gridTemplateColumns: 'repeat(5,1fr)' }}>{r.neighbors.map((n, i) => <div className="cardsm" key={i}><Svg html={n.svg} />
        <div style={{ marginTop: 6 }}><b>{pct(n.similarity)}</b> similar</div>
        <div className="note">{n.active.length ? `Active in ${n.active.length}/${n.tested}: ${n.active.slice(0, 3).join(', ')}${n.active.length > 3 ? '…' : ''}` : `Inactive in all ${n.tested} tested endpoints`}</div></div>)}</div></div>

    <div className="card"><h3>Make it less toxic: suggested edits</h3>
      <div className="warn" style={{ marginBottom: 12 }}>Model-predicted hypotheses, not lab results. Each rule was checked against real Tox21 matched pairs (shown under each suggestion).</div>
      {r.suggestions.length ? <div className="grid g3">{r.suggestions.map((s, i) => { const ev = s.evidence || {}; return (<div className="cardsm" key={i}><Svg html={s.svg} />
        <div style={{ marginTop: 8 }}><Tag cls={s.delta < 0 ? 'non-toxic' : 'TOXIC'}>{s.delta > 0 ? '+' : ''}{f2(s.delta)} risk</Tag> <b>{s.rule}</b></div>
        <div className="note">Predicted risk {f2(s.risk)} · similarity {f2(s.similarity)} · {s.uncertain}/12 uncertain</div>
        <div className="note" style={{ marginTop: 4 }}>Measured: lowered toxicity in <b>{pct(ev.frac_less || 0)}</b>, raised in {pct(ev.frac_more || 0)} of {ev.pairs || 0} real pairs.</div></div>) })}</div>
        : <p className="note">No validated edit rule applies to this molecule.</p>}</div>
  </div>)
}

export default function Analyze({ examples }) {
  const [smi, setSmi] = useState(''), [busy, setBusy] = useState(false), [err, setErr] = useState(''), [res, setRes] = useState(null)
  const run = async (s = smi) => {
    s = s.trim(); if (!s) return; setErr(''); setBusy(true)
    try { setRes(await post('/api/predict', { smiles: s })) } catch (e) { setErr(e.message); setRes(null) }
    setBusy(false)
  }
  return (<section>
    <div className="card"><h2>Analyze a molecule</h2>
      <p className="sub">Enter a SMILES string to get predicted activity on 12 Tox21 toxicity endpoints, a reliability estimate, similar known compounds and edit suggestions.</p>
      <div className="row"><input type="text" value={smi} onChange={e => setSmi(e.target.value)} onKeyDown={e => e.key === 'Enter' && run()} placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O" style={{ flex: 1, minWidth: 260 }} spellCheck={false} />
        <button className="btn" disabled={busy} onClick={() => run()}>{busy ? <><Spin />Analyzing</> : 'Analyze'}</button></div>
      <div className="row" style={{ marginTop: 12 }}><span className="note">Try:</span>
        {examples.map(e => <span key={e.name} className="chip" onClick={() => { setSmi(e.smiles); run(e.smiles) }}>{e.name}</span>)}</div>
      <Err msg={err} /></div>
    {res && <Result r={res} />}
  </section>)
}
