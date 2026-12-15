import React, { useEffect, useState } from 'react'
import { api, pct } from './util.jsx'

export default function About() {
  const [b, setB] = useState(null), [cl, setCl] = useState(null)
  useEffect(() => { api('/api/benchmark').then(setB); api('/api/clinical').then(setCl).catch(() => {}) }, [])
  if (!b) return <div className="card note">Loading…</div>
  const mx = .83, mn = .74, rules = Object.entries(b.rules).filter(([, v]) => v.pairs >= 20)
  return (<section>
    <div className="card"><h2>Benchmark: ROC-AUC on Tox21 (scaffold split)</h2><p className="sub">{b.note}</p>
      {b.models.map(m => <div className="mrow" style={{ gridTemplateColumns: '190px 1fr' }} key={m.n}><span>{m.n}</span>
        <div className={'bar2' + (m.best ? ' best' : '')}><div style={{ width: (m.v - mn) / (mx - mn) * 100 + '%' }} /><span>{m.v.toFixed(3)}</span></div></div>)}
      <p className="note" style={{ marginTop: 10 }}>Original project baseline (random forest, Morgan fingerprints, split 0): {b.proposal.rf_morgan}. This system on the same split: {b.proposal.ensemble_split0}.</p></div>
    <div className="grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
      <div className="card"><h3>External check: ClinTox</h3><p>Using Tox21 predictions directly to flag clinical-trial toxicity gives ROC-AUC <b>{b.external.clintox_zero_shot}</b> (chance = 0.5). A model trained directly on ClinTox reaches {b.external.clintox_rf}. Tox21 knowledge carries weak signal beyond its own endpoints and is no substitute for target-specific data.</p></div>
      <div className="card"><h3>Edit rules checked against measured data</h3><p className="note">Each rule applied to all Tox21 molecules; where the product also exists in Tox21, measured labels give a real pair.</p>
        <table><thead><tr><th>Rule</th><th>Pairs</th><th>Less toxic</th><th>More toxic</th></tr></thead><tbody>{rules.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.pairs}</td><td>{pct(v.frac_less)}</td><td>{pct(v.frac_more)}</td></tr>)}</tbody></table></div></div>
    {cl && Object.keys(cl.models).length > 0 && <>
      <div className="card"><h2>Clinical-facing models: measured accuracy</h2><p className="sub">Scaffold-grouped 5-fold cross-validation (3 repeats): test molecules have scaffolds unseen in training.</p>
        <table><thead><tr><th>Endpoint</th><th>Molecules</th><th>ROC-AUC (fingerprints + descriptors)</th><th>ROC-AUC (+ Tox21 scores)</th><th>Held-out toxic rate: low / medium / high tier</th><th>Top-10% enrichment</th></tr></thead><tbody>
          {Object.entries(cl.models).map(([k, m]) => <tr key={k}><td>{k}</td><td>{m.n} ({m.pos} positive)</td><td>{m.auc_base.toFixed(3)} ± {m.auc_base_sd.toFixed(3)}</td>
            <td>{m.auc_tox21.toFixed(3)} ± {m.auc_tox21_sd.toFixed(3)} <span className="note">(p={m.p.toFixed(3)}, {m.wins}/{m.folds} folds)</span></td>
            <td>{m.tiers ? m.tiers.table.map(t => pct(t.toxic_rate)).join(' / ') : '–'} <span className="note">(overall {m.tiers ? pct(m.tiers.base_rate) : ''})</span></td><td>{m.enrichment_top10pct.toFixed(1)}x</td></tr>)}</tbody></table></div>
      <div className="card"><h3>Which in-vitro assays predict the clinical-facing endpoints? (ROC-AUC of each Tox21 endpoint score, no extra training)</h3>
        <table><thead><tr><th>Tox21 endpoint</th>{Object.keys(cl.models).map(k => <th key={k}>{k}</th>)}</tr></thead><tbody>
          {Object.keys(Object.values(cl.models)[0].bridge).map(e => <tr key={e}><td>{e}</td>{Object.values(cl.models).map((m, i) => { const v = m.bridge[e]; return <td key={i} style={{ fontWeight: v >= .65 ? 700 : 400, color: v >= .65 ? 'var(--grn)' : v < .5 ? 'var(--red)' : 'inherit' }}>{v.toFixed(2)}</td> })}</tr>)}</tbody></table></div>
      <div className="card"><h3>Edit rules confirmed on a second, independent dataset</h3><p className="note">Rules first chosen from Tox21 pairs, then re-tested on Ames mutagenicity pairs (negative change = less mutagenic).</p>
        <table><thead><tr><th>Rule</th><th>Ames pairs</th><th>Less mutagenic</th><th>More mutagenic</th><th>p</th></tr></thead><tbody>
          {Object.entries(cl.rules).filter(([, v]) => v.Ames && v.Ames.pairs >= 20).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.Ames.pairs}</td><td>{pct(v.Ames.frac_less)}</td><td>{pct(v.Ames.frac_more)}</td><td>{v.Ames.p != null ? v.Ames.p.toExponential(1) : '–'}</td></tr>)}</tbody></table></div></>}
    <div className="card"><h3>How it works</h3><p>Six models (XGBoost, random forest, two neural networks, two graph networks) each predict 12 endpoints. Their standardized outputs are averaged. Conformal prediction converts scores to calls with a guaranteed error rate; compounds unlike the training set are flagged. Honest limits: the ensemble matches the best published scores rather than beating them, and the proposal's adaptive task-weighting idea gave no measurable gain.</p></div>
  </section>)
}
