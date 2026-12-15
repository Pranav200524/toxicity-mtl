import React, { useState } from 'react'
import { post, f2, Tag, Spin, Err } from './util.jsx'

const parseCSV = t => {
  const L = t.split(/\r?\n/).map(l => l.trim()).filter(Boolean); if (!L.length) return []
  const head = L[0].split(',').map(x => x.trim().replace(/"/g, '').toLowerCase()), i = head.indexOf('smiles')
  return i >= 0 ? L.slice(1).map(l => (l.split(',')[i] || '').trim().replace(/"/g, '')) : L.map(l => l.split(/[,\s]/)[0])
}

export default function Batch({ examples }) {
  const [text, setText] = useState(''), [rows, setRows] = useState(null), [busy, setBusy] = useState(false), [err, setErr] = useState('')
  const run = async () => {
    const list = text.split(/\r?\n/).map(x => x.trim()).filter(Boolean); if (!list.length) return
    setErr(''); setBusy(true)
    try { setRows((await post('/api/batch', { smiles: list })).rows) } catch (e) { setErr(e.message) }
    setBusy(false)
  }
  const download = () => {
    const c = ['smiles,valid,mean_risk,max_risk,top_endpoint,n_toxic,n_uncertain,similarity,in_domain', ...rows.map(r => r.valid
      ? [`"${r.smiles}"`, 1, r.mean_risk.toFixed(4), r.max_risk.toFixed(4), r.top_endpoint, r.n_toxic, r.n_uncertain, r.similarity.toFixed(3), r.in_domain].join(',') : `"${r.smiles}",0,,,,,,,`)].join('\n')
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([c], { type: 'text/csv' })); a.download = 'toxscreen_results.csv'; a.click()
  }
  const ok = rows ? rows.filter(r => r.valid) : []
  return (<section>
    <div className="card"><h2>Batch screening</h2>
      <p className="sub">Paste SMILES (one per line) or upload a CSV with a <code>smiles</code> column. Molecules are ranked by predicted risk. Up to 500 per run.</p>
      <textarea value={text} onChange={e => setText(e.target.value)} placeholder={'CC(=O)Oc1ccccc1C(=O)O\nNc1ccc(cc1)c1ccc(N)cc1\n...'} />
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn" disabled={busy} onClick={run}>{busy ? <><Spin />Screening</> : 'Screen molecules'}</button>
        <label className="btn ghost" style={{ cursor: 'pointer' }}>Upload CSV<input type="file" accept=".csv,.txt" hidden onChange={e => e.target.files[0]?.text().then(t => setText(parseCSV(t).join('\n')))} /></label>
        <button className="btn ghost" onClick={() => setText(examples.map(e => e.smiles).join('\n') + '\nCCO\nc1ccccc1[N+](=O)[O-]\nClc1ccc(Cl)cc1\nthis_is_not_smiles')}>Load sample set</button>
        {rows && <button className="btn ghost" onClick={download}>Download results (CSV)</button>}</div>
      <Err msg={err} /></div>
    {rows && <div className="card">
      <div className="grid g4" style={{ marginBottom: 14 }}>
        <div className="kpi"><b>{rows.length}</b><span>Molecules</span></div><div className="kpi"><b>{ok.filter(r => r.n_toxic >= 1).length}</b><span>With ≥1 toxic call</span></div>
        <div className="kpi"><b>{ok.filter(r => !r.in_domain).length}</b><span>Outside applicability domain</span></div><div className="kpi"><b>{rows.length - ok.length}</b><span>Invalid SMILES</span></div></div>
      <table><thead><tr><th>#</th><th>SMILES</th><th>Mean risk</th><th>Top endpoint</th><th>Toxic</th><th>Uncertain</th><th>Reliability</th></tr></thead><tbody>
        {rows.map((r, i) => r.valid ? <tr key={i}><td>{i + 1}</td><td className="s" title={r.smiles}>{r.smiles}</td>
          <td><div className="track" style={{ width: 90, display: 'inline-block', verticalAlign: 'middle' }}><div className="fill" style={{ width: r.mean_risk * 100 + '%', background: r.n_toxic ? '#c8372d' : '#8791e6' }} /></div> {f2(r.mean_risk)}</td>
          <td>{r.top_endpoint} ({f2(r.max_risk)})</td><td>{r.n_toxic ? <Tag cls="TOXIC">{r.n_toxic}</Tag> : 0}</td><td>{r.n_uncertain}</td>
          <td><Tag cls={r.in_domain ? 'non-toxic' : 'UNCERTAIN'}>{r.in_domain ? 'IN DOMAIN' : 'LOW'}</Tag></td></tr>
          : <tr key={i}><td>{i + 1}</td><td className="s">{r.smiles}</td><td colSpan={5}><Tag cls="UNCERTAIN">INVALID SMILES</Tag></td></tr>)}</tbody></table></div>}
  </section>)
}
