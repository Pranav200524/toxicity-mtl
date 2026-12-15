import React, { useEffect, useState } from 'react'
import { api, pct } from './util.jsx'

export default function About() {
  const [b, setB] = useState(null)
  useEffect(() => { api('/api/benchmark').then(setB) }, [])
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
    <div className="card"><h3>How it works</h3><p>Six models (XGBoost, random forest, two neural networks, two graph networks) each predict 12 endpoints. Their standardized outputs are averaged. Conformal prediction converts scores to calls with a guaranteed error rate; compounds unlike the training set are flagged. Honest limits: the ensemble matches the best published scores rather than beating them, and the proposal's adaptive task-weighting idea gave no measurable gain.</p></div>
  </section>)
}
