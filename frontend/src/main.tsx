import React, {useEffect, useState} from "react";
import {createRoot} from "react-dom/client";
import "./style.css";

type Prediction = {transaction_id:number; step:number; model:string; score:number; fraud_probability:number|null; anomaly_score:number|null; uncertainty:number|null; uncertainty_review:boolean|null; review_flag:boolean};
type Graph = {nodes:{id:number;step:number}[]; edges:{source:number;target:number}[]};
type Metrics = {pr_auc:number;roc_auc:number;f1:number};
type Investigation = {id:number;transaction_id:string;model:string;decision:string;created_at:string;notes:string};
const pages = ["Overview","Transaction Explorer","Graph Intelligence","Model Laboratory","Investigation"];
async function api<T>(path:string, body?:unknown):Promise<T> {
  const r=await fetch("/api/v1/"+path,body ? {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)} : undefined);
  if(!r.ok) throw new Error("Request failed ("+r.status+")");
  return r.json() as Promise<T>;
}
function App() {
  const [page,setPage]=useState(0), [models,setModels]=useState<string[]>([]), [model,setModel]=useState("");
  const [id,setId]=useState("54751137"), [prediction,setPrediction]=useState<Prediction|null>(null);
  const [graph,setGraph]=useState<Graph|null>(null), [runs,setRuns]=useState<Record<string,Metrics>[]>([]);
  const [records,setRecords]=useState<Investigation[]>([]), [error,setError]=useState(""), [busy,setBusy]=useState(false);
  const [decision,setDecision]=useState("pending"), [notes,setNotes]=useState("");
  const [explanation,setExplanation]=useState<unknown>(null);
  const [initializing,setInitializing]=useState(true);
  useEffect(()=>{let active=true;
    Promise.all([api<{models:string[]}>("models"),api<{runs:Record<string,Metrics>[]}>("metrics")])
      .then(([m,r])=>{if(active){setModels(m.models);setModel(m.models[0]||"");setRuns(r.runs)}})
      .catch(e=>{if(active)setError(String(e))}).finally(()=>{if(active)setInitializing(false)});
    return ()=>{active=false};},[]);
  async function action(fn:()=>Promise<void>){setBusy(true);setError("");try{await fn()}catch(e){setError(String(e))}finally{setBusy(false)}}
  async function inspect(){if(!/^\d+$/.test(id)||!model) throw new Error("Enter a transaction ID and select a model.");
    const p=await api<Prediction>("predict",{transaction_id:Number(id),model});setPrediction(p);setExplanation(null);
    setGraph(await api<Graph>("transactions/"+id+"/graph"));}
  const metricRows=runs.flatMap(r=>Object.entries(r));
  const value=(n:number|null|undefined)=>n==null?"Unavailable":n.toFixed(4);
  if(initializing) return <main role="status">Loading workspace data…</main>;
  return <><header><div><small>RESEARCH WORKSPACE</small><h1>CAUSAL-GRAPH</h1></div><span>Bitcoin · Human review</span></header>
  <nav aria-label="Workspace pages">{pages.map((p,i)=><button key={p} aria-current={page===i?"page":undefined} className={page===i?"active":""} onClick={()=>{setPage(i);setError("");if(i===4) void action(async()=>setRecords(await api<Investigation[]>("investigations")))}}>{p}</button>)}</nav>
  <main><h2>{pages[page]}</h2>{error&&<p role="alert" className="error">{error}</p>}{busy&&<p>Loading…</p>}
  {page===0&&<section><h3>Benchmark workspace</h3><p>Elliptic Bitcoin transactions · chronological evaluation</p><p>{models.length} saved model runs available</p><p>Flags identify candidates for human review.</p></section>}
  {(page===1||page===2||page===4)&&<section><div className="controls"><label>Transaction ID<input value={id} onChange={e=>{setId(e.target.value);setPrediction(null);setGraph(null);setExplanation(null)}}/></label>
  <label>Model<select value={model} onChange={e=>{setModel(e.target.value);setPrediction(null);setGraph(null);setExplanation(null)}}>{models.map(m=><option key={m}>{m}</option>)}</select></label>
  <button disabled={busy||!model} onClick={()=>void action(inspect)}>Inspect</button></div>
  {prediction&&<div className="cards"><article>Fraud probability<strong>{value(prediction.fraud_probability)}</strong></article>
  <article>Anomaly score<strong>{value(prediction.anomaly_score)}</strong></article><article>Uncertainty<strong>{value(prediction.uncertainty)}</strong></article>
  <article>Review flag<strong>{prediction.review_flag?"Needs review":"Not flagged"}</strong></article>
  <article>Disagreement flag<strong>{prediction.uncertainty_review==null?"Unavailable":prediction.uncertainty_review?"Review":"Within cutoff"}</strong></article></div>}
  {prediction&&<><button onClick={()=>void action(async()=>setExplanation(await api("transactions/"+prediction.transaction_id+"/explain?model="+encodeURIComponent(prediction.model))))}>View evidence</button>
  {explanation!=null&&<pre>{JSON.stringify(explanation,null,2)}</pre>}</>}
  {page===2&&graph&&<><h3>Directed neighbours</h3><svg viewBox="0 0 600 320" role="img" aria-label="Transaction neighbourhood">
  <defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="18" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="#8098ad"/></marker></defs>
  {graph.edges.map((e,i)=>{const pos=(n:number)=>{const k=graph.nodes.findIndex(v=>v.id===n);return k===0?[300,160]:[300+220*Math.cos(2*Math.PI*k/graph.nodes.length),160+125*Math.sin(2*Math.PI*k/graph.nodes.length)]};const a=pos(e.source),b=pos(e.target);return <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#8098ad" markerEnd="url(#arrow)"/>})}
  {graph.nodes.map((n,k)=>{const x=k===0?300:300+220*Math.cos(2*Math.PI*k/graph.nodes.length),y=k===0?160:160+125*Math.sin(2*Math.PI*k/graph.nodes.length);const select=()=>{setId(String(n.id));setPrediction(null);setGraph(null);setExplanation(null)};return <g key={n.id} role="button" tabIndex={0} aria-label={"Select transaction "+n.id} onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();select()}}} onClick={select} style={{cursor:"pointer"}}><circle cx={x} cy={y} r="13" fill="#177f83"/><text x={x} y={y+26} textAnchor="middle" fontSize="10">{n.id}</text></g>})}</svg><p>Edges show observed context. Select a node, then choose Inspect.</p></>}
  {page===4&&<><label>Decision<select value={decision} onChange={e=>setDecision(e.target.value)}>{["pending","reviewed","escalated"].map(v=><option key={v}>{v}</option>)}</select></label>
  <label>Review notes<input maxLength={2000} value={notes} onChange={e=>setNotes(e.target.value)}/></label><button disabled={busy||!prediction||String(prediction.transaction_id)!==id||prediction.model!==model} onClick={()=>void action(async()=>{await api("investigate",{transaction_id:Number(id),model,decision,notes});setNotes("");setRecords(await api("investigations"))})}>Save review</button>
  <h3>Recent reviews</h3>{records.length===0?<p>No reviews yet.</p>:records.map(r=><p key={r.id}>{r.transaction_id} · {r.model} · {r.decision} · {r.created_at}</p>)}</>}
  </section>}
  {page===3&&<section><table><thead><tr><th>Run</th><th>PR-AUC</th><th>ROC-AUC</th><th>F1</th></tr></thead><tbody>{metricRows.map(([k,v])=><tr key={k}><td>{k}</td><td>{value(v.pr_auc)}</td><td>{value(v.roc_auc)}</td><td>{value(v.f1)}</td></tr>)}</tbody></table>{!metricRows.length&&<p>No saved results available.</p>}</section>}
  </main></>;
}
createRoot(document.getElementById("root")!).render(<App/>);
