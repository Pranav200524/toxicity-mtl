import React from "react"
export const api = async (u, o) => {
  const r = await fetch(u, o); const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.detail || 'Request failed'); return j }
export const post = (u, body) => api(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const pct = x => Math.round(x * 100) + '%'
export const f2 = x => Number(x).toFixed(2)
export const col = l => l === 'TOXIC' ? '#c8372d' : l === 'UNCERTAIN' ? '#d9930d' : '#1a9d5f'
export const Svg = ({ html, className = 'mol' }) => <div className={className} dangerouslySetInnerHTML={{ __html: html }} />
export const Tag = ({ cls, children }) => <span className={'tag ' + cls}>{children}</span>
export const Spin = () => <span className="spin" />
export const Err = ({ msg }) => msg ? <div className="err">{msg}</div> : null
