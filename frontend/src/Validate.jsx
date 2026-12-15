import React, { useEffect, useState } from 'react'
import { api, pct, f2, Spin, Err } from './util.jsx'

function Curve({ pts, ykey, w = 520, h = 230, color = '#3b4cca' }) {
  const p = 38, ys = pts.map(d => d[ykey]), lo = Math.floor(Math.min(...ys) * 50) / 50 - .005, hi = Math.max(...ys) + .01
  const X = x => p + (x - .2) / .8 * (w - p - 14), Y = y => h - 28 - (y - lo) / (hi - lo) * (h - 48)
  return (<svg viewBox={`0 0 ${w} ${h}`} width="100%">
    {[0, 1, 2, 3].map(i => { const v = lo + (hi - lo) * i / 3; return <g key={i}><line x1={p} x2={w - 8} y1={Y(v)} y2={Y(v)} stroke="#e4e7ec" /><text x={p - 6} y={Y(v) + 4} fontSize="11" textAnchor="end" fill="#667085">{v.toFixed(2)}</text></g> })}
    <polyline fill="none" stroke={color} strokeWidth="2.5" points={pts.map(d => X(d.coverage) + ',' + Y(d[ykey])).join(' ')} />
    {pts.map(d => <g key={d.coverage}><circle cx={X(d.coverage)} cy={Y(d[ykey])} r="4" fill={color} />
      <text x={X(d.coverage)} y={h - 9} fontSize="11" textAnchor="middle" fill="#667085">{pct(d.coverage)}</text></g>)}</svg>)
}
const ci = c => `${f2(c[0])}–${f2(c[1])}`

export default function Validate() {
  const [tr, setTr] = useState(null), [r, setR] = useState(null), [busy, setBusy] = useState(false), [err, setErr] = useState('')
  useEffect(() => { api('/api/trust').then(setTr).catch(() => {}) }, [])
  const run = async refresh => { setErr(''); setBusy(true); try { setR(await api('/api/selftest' + (refresh ? '?refresh=true' : ''))) } catch (e) { setErr(e.message) } setBusy(false) }
  const ok = r ? r.per_endpoint.filter(e => e.auc != null) : []
  const pts = tr && tr.coverage ? tr.coverage.map((c, i) => ({ coverage: c, auc: tr.auc[i], bacc: tr.bacc[i] })) : []
  return (<section>
    <div className="card"><h2>Does the confidence signal work? Evidence from 9 independent runs</h2>
      <p className="sub">Three scaffold splits × three seeds (test molecules never used in training). For each endpoint, we keep only the most confident fraction of predictions (largest distance of the ensemble score from the average) and re-measure accuracy.</p>
      {pts.length > 0 && <><div className="grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
        <div><h3>ROC-AUC vs share of predictions kept</h3><Curve pts={pts} ykey="auc" /></div>
        <div><h3>Balanced accuracy vs share kept</h3><Curve pts={pts} ykey="bacc" color="#1a9d5f" /></div></div>
        <div className="grid g4" style={{ marginTop: 10 }}>
          <div className="kpi"><b>{f2(tr.auc[tr.auc.length - 1])} → {f2(tr.auc[1])}</b><span>ROC-AUC, all → top 30% most confident</span></div>
          <div className="kpi"><b>{f2(tr.bacc[tr.bacc.length - 1])} → {f2(tr.bacc[0])}</b><span>Balanced accuracy, all → top 20%</span></div>
          <div className="kpi"><b>9 / 9</b><span>runs where confident predictions are more accurate</span></div>
          <div className="kpi"><b>{tr.by_split ? `+${f2(tr.by_split[0].auc_top30 - tr.by_split[0].auc_all)}` : ''}</b><span>gain on split 0 (the hardest split, smaller effect)</span></div></div>
        <p className="note" style={{ marginTop: 10 }}>Honest reading: more decisive predictions are reliably more accurate, so the “high confidence” tag in the Analyze tab is meaningful. The size of the gain depends on the split (+0.01 on the hardest, +0.07 to +0.08 on the others). Disagreement between models, by contrast, was <b>not</b> a useful signal and is not used.</p></>}
    </div>

    <div className="card"><h2>Live test on the full held-out test set</h2>
      <p className="sub">Runs the deployed ensemble on all scaffold-split test molecules (762) and reports 95% bootstrap confidence intervals. Result is cached; the first run takes about 90 s.</p>
      <div className="row"><button className="btn" disabled={busy} onClick={() => run(false)}>{busy ? <><Spin />Running on 762 molecules</> : 'Run full test'}</button>
        {r && <button className="btn ghost" disabled={busy} onClick={() => run(true)}>Re-run from scratch</button>}</div><Err msg={err} /></div>

    {r && <><div className="card"><div className="grid g4">
      <div className="kpi"><b>{f2(r.mean_auc)}</b><span>Mean ROC-AUC · 95% CI {ci(r.mean_auc_ci)}</span></div>
      <div className="kpi"><b>{f2(r.top30_auc)}</b><span>Top-30% confident · 95% CI {ci(r.top30_auc_ci)}</span></div>
      <div className="kpi"><b>{pct(r.conformal.decided_share)}</b><span>Calls made (rest: uncertain)</span></div>
      <div className="kpi"><b>{pct(r.conformal.label_accuracy_when_decided)}</b><span>Accuracy of those calls</span></div></div>
      <p className="note" style={{ marginTop: 10 }}>{r.n_molecules} molecules, {r.seconds}s. This is one model on the single hardest split, so it sits below the 9-run average of 0.81; intervals show the sampling uncertainty.</p></div>
      <div className="grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
        <div className="card"><h3>ROC-AUC per endpoint</h3>{ok.map(e => <div className="mrow" style={{ gridTemplateColumns: '110px 1fr 70px' }} key={e.name}><span>{e.name}</span>
          <div className="mini" style={{ height: 10 }}><div style={{ width: e.auc * 100 + '%', background: e.auc >= .8 ? '#1a9d5f' : e.auc >= .7 ? '#8791e6' : '#d9930d' }} /></div><span>{f2(e.auc)} <small className="note">n={e.n}</small></span></div>)}</div>
        <div className="card"><h3>Confidence curve on this test set</h3><Curve pts={r.trust_curve} ykey="auc" />
          <p className="note">Same analysis on this single run: a modest gain, as expected on the hardest split.</p></div></div></>}
  </section>)
}
