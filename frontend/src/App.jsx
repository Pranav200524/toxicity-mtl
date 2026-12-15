import React, { useState, useEffect } from 'react'
import { api, post, pct, f2, col, Svg, Tag, Spin, Err } from './util.jsx'
import Analyze from './Analyze.jsx'
import Batch from './Batch.jsx'
import Validate from './Validate.jsx'
import About from './About.jsx'

const TABS = [['analyze', 'Analyze'], ['batch', 'Batch screen'], ['validate', 'Validate'], ['about', 'Benchmarks']]

export default function App() {
  const [tab, setTab] = useState('analyze')
  const [examples, setExamples] = useState([])
  useEffect(() => { api('/api/examples').then(setExamples).catch(() => {}) }, [])
  return (<>
    <header><div className="bar">
      <div className="logo"><i>⬡</i>ToxScreen</div>
      <nav>{TABS.map(([k, l]) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{l}</button>)}</nav>
      <span className="pill">6-model ensemble · 12 Tox21 endpoints</span>
    </div></header>
    <main>
      {/* all tabs stay mounted so results persist when switching */}
      <div hidden={tab !== 'analyze'}><Analyze examples={examples} /></div>
      <div hidden={tab !== 'batch'}><Batch examples={examples} /></div>
      <div hidden={tab !== 'validate'}><Validate /></div>
      {tab === 'about' && <About />}
    </main>
    <footer>Research prototype for a final-year project (22CS811). Predictions are statistical estimates for prioritising compounds, not a substitute for laboratory testing or regulatory assessment.</footer>
  </>)
}
