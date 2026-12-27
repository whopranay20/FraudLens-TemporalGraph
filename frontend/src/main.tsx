import React, {useEffect, useMemo, useState} from "react";
import {createRoot} from "react-dom/client";
import "./style.css";

type Prediction = {
  transaction_id: number; step: number; model: string; dataset: string;
  dataset_version: string; model_version: string; timestamp: string;
  fraud_probability: number | null; anomaly_score: number | null;
  uncertainty: number | null; uncertainty_review: boolean | null; review_flag: boolean;
};
type Graph = {nodes: {id: number; step: number}[]; edges: {source: number; target: number}[]};
type Transaction = {transaction_id: number; step: number; feature_names: string[]; features: number[]};
type Model = {
  kind: string; seed: number; feature_set: string; n_features: number; model_version: string;
  split: {train_end: number; val_end: number}; config: Record<string, unknown>; epochs?: number;
};
type Metrics = {
  pr_auc: number; roc_auc: number; f1: number; threshold: number;
  confusion_tn_fp_fn_tp?: number[];
};
type Dataset = {
  nodes: number; edges: number; features: number; time_steps: number;
  labels: Record<string, number>; split: {train_end: number; val_end: number};
  split_labelled: Record<string, {illicit: number; licit: number}>;
};
type Workspace = {
  models: string[]; metadata: Record<string, Model>; dataset: Dataset;
  runs: Record<string, Metrics>[]; datasetVersion: string;
};
type Evidence = {
  prediction: Prediction; neighbours: Graph;
  attribution: null | {
    space?: string; method?: string; scope?: string;
    features?: {name: string; shap: number}[];
    nodes?: {transaction_id: number; is_target: boolean; features: {name: string; sensitivity: number}[]}[];
  };
};
type Investigation = {
  id: number; transaction_id: string; model: string; decision: string; created_at: string;
  notes: string; evidence?: {summary?: string};
};

const pages = ["Overview", "Transaction Explorer", "Graph Intelligence", "Model Laboratory", "Investigation"];
const number = (n: number) => n.toLocaleString();
const score = (n: number | null | undefined) => n == null ? "Unavailable" : n.toFixed(4);
const short = (version: string) => version.replace("sha256:", "").slice(0, 12);

async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch("/api/v1/" + path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  } : undefined);
  if (!response.ok) throw new Error("Request failed (" + response.status + ")");
  return response.json() as Promise<T>;
}

function ModelChart({rows, metadata}: {rows: [string, Metrics][]; metadata: Record<string, Model>}) {
  const groups = new Map<string, number[]>();
  for (const [name, metrics] of rows) {
    const model = metadata[name];
    if (!model) continue;
    const group = model.kind + " / " + model.feature_set;
    groups.set(group, [...(groups.get(group) || []), metrics.pr_auc]);
  }
  return <section><h3>Mean test PR-AUC by model and feature set</h3>
    <p>Each bar averages the saved runs in its group. Seed counts may differ.</p>
    {[...groups].map(([name, values]) => {
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      return <div className="chart-row" key={name}>
        <span>{name}</span><div className="track"><div style={{width: (100 * mean) + "%"}} /></div>
        <span>{score(mean)} ({values.length} runs)</span>
      </div>;
    })}
  </section>;
}

function GraphView({graph, onSelect}: {graph: Graph; onSelect: (id: number) => void}) {
  const point = (id: number): [number, number] => {
    const index = graph.nodes.findIndex(n => n.id === id);
    if (index <= 0) return [300, 160];
    const angle = 2 * Math.PI * (index - 1) / Math.max(1, graph.nodes.length - 1);
    return [300 + 220 * Math.cos(angle), 160 + 125 * Math.sin(angle)];
  };
  return <section><h3>Directed neighbourhood</h3>
    <svg viewBox="0 0 600 320" aria-label="Directed transaction neighbourhood">
      <defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="17" refY="4" orient="auto">
        <path d="M0 0 L8 4 L0 8Z" fill="#8098ad"/>
      </marker></defs>
      {graph.edges.map((edge, i) => {
        const a = point(edge.source), b = point(edge.target);
        return <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#8098ad" markerEnd="url(#arrow)"/>;
      })}
      {graph.nodes.map((node, i) => {
        const [x, y] = point(node.id);
        return <g key={node.id} role="button" tabIndex={0} aria-label={"Select transaction " + node.id}
          onClick={() => onSelect(node.id)} onKeyDown={e => {
            if (e.key === "Enter" || e.key === " ") {e.preventDefault(); onSelect(node.id);}
          }} style={{cursor: "pointer"}}>
          <circle cx={x} cy={y} r="13" fill={i === 0 ? "#17475a" : "#177f83"}/>
          <text x={x} y={y + 24} textAnchor="middle" fontSize="10">{node.id}</text>
        </g>;
      })}
    </svg>
    <p>Observed directed edges. Select a node, then inspect it.</p>
    {!graph.edges.length && <p>No observed edges in this view.</p>}
    <details><summary>Edge list</summary><ul>{graph.edges.map((edge, i) =>
      <li key={i}>{edge.source} → {edge.target}</li>)}</ul></details>
  </section>;
}

function EvidenceView({evidence}: {evidence: Evidence}) {
  const attribution = evidence.attribution;
  return <section><h3>Model evidence</h3>
    <p>{evidence.prediction.model} · {evidence.neighbours.edges.length} observed edges shown</p>
    {attribution?.features && <><p>SHAP values in standardized feature space, log odds.</p>
      <ul>{attribution.features.map(f => <li key={f.name}>{f.name} · {score(f.shap)}</li>)}</ul></>}
    {attribution?.nodes && <><p>{attribution.method}. {attribution.scope}</p>
      {attribution.nodes.map(node => <div key={node.transaction_id}>
        <strong>{node.transaction_id}{node.is_target ? " (target)" : ""}</strong>
        <ul>{node.features.map(f => <li key={f.name}>{f.name} · {score(f.sensitivity)}</li>)}</ul>
      </div>)}</>}
    {!attribution && <p>Feature attribution is unavailable for this model. The observed graph remains available.</p>}
    <details><summary>Structured evidence</summary><pre>{JSON.stringify(evidence, null, 2)}</pre></details>
  </section>;
}

function App() {
  const [page, setPage] = useState(0);
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [model, setModel] = useState("");
  const [labModel, setLabModel] = useState("");
  const [id, setId] = useState("54751137");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [transaction, setTransaction] = useState<Transaction | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [records, setRecords] = useState<Investigation[]>([]);
  const [decision, setDecision] = useState("pending");
  const [notes, setNotes] = useState("");
  const [limit, setLimit] = useState(20);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    Promise.all([
      api<{models: string[]; model_metadata: Record<string, Model>}>("models"),
      api<{runs: Record<string, Metrics>[]; dataset: Dataset; dataset_version: string}>("metrics"),
      api<Investigation[]>("investigations"),
    ]).then(([m, r, reviews]) => {
      if (!active) return;
      setWorkspace({models: m.models, metadata: m.model_metadata, runs: r.runs,
        dataset: r.dataset, datasetVersion: r.dataset_version});
      setModel(m.models[0] || ""); setLabModel(m.models[0] || ""); setRecords(reviews);
    }).catch(e => {if (active) setError(String(e));})
      .finally(() => {if (active) setLoading(false);});
    return () => {active = false;};
  }, []);

  const rows = useMemo(() => workspace?.runs.flatMap(run => Object.entries(run)) || [], [workspace]);
  const selectedMetrics = rows.find(([name]) => name === model)?.[1];
  const confusion = selectedMetrics?.confusion_tn_fp_fn_tp;
  const clearInspection = () => {
    setPrediction(null); setTransaction(null); setGraph(null); setEvidence(null);
  };
  async function action(fn: () => Promise<void>) {
    setBusy(true); setError("");
    try {await fn();} catch (e) {setError(String(e));} finally {setBusy(false);}
  }
  async function inspect() {
    if (!/^\d+$/.test(id) || !model) throw new Error("Enter a transaction ID and select a model.");
    const [p, t, g] = await Promise.all([
      api<Prediction>("predict", {transaction_id: Number(id), model}),
      api<Transaction>("transactions/" + id),
      api<Graph>("transactions/" + id + "/graph?limit=" + limit),
    ]);
    setPrediction(p); setTransaction(t); setGraph(g); setEvidence(null);
  }
  const selectNode = (node: number) => {setId(String(node)); clearInspection();};
  async function saveReview() {
    if (!prediction || prediction.model !== model || String(prediction.transaction_id) !== id)
      throw new Error("Inspect the selected transaction before saving.");
    await api("investigate", {transaction_id: Number(id), model, decision, notes});
    setNotes(""); setRecords(await api<Investigation[]>("investigations"));
  }

  if (loading) return <main role="status">Loading workspace data…</main>;
  return <>
    <header><div><small>RESEARCH WORKSPACE</small><h1>CAUSAL-GRAPH</h1></div>
      <span>Elliptic Bitcoin · Human review</span></header>
    <nav aria-label="Workspace pages">{pages.map((name, index) =>
      <button key={name} disabled={busy} aria-current={page === index ? "page" : undefined}
        className={page === index ? "active" : ""} onClick={() => {setPage(index); setError("");}}>{name}</button>)}</nav>
    <main><h2>{pages[page]}</h2>
      {error && <p role="alert" className="error">{error}</p>}
      {busy && <p role="status">Loading…</p>}
      {!workspace && <p>Workspace data is unavailable. Check the local API and saved runs.</p>}
      {workspace && page === 0 && <>
        <section><h3>Benchmark workspace</h3><p>Elliptic Bitcoin · chronological evaluation</p>
          <div className="cards"><article>Transactions<strong>{number(workspace.dataset.nodes)}</strong></article>
            <article>Directed edges<strong>{number(workspace.dataset.edges)}</strong></article>
            <article>Time steps<strong>{workspace.dataset.time_steps}</strong></article>
            <article>Saved runs<strong>{workspace.models.length}</strong></article></div>
          <p>Dataset fingerprint <code>{short(workspace.datasetVersion)}</code></p>
        </section>
        <section><h3>Evaluation highlights</h3>
          <label>Model run<select value={model} onChange={e => {setModel(e.target.value); clearInspection();}}>
            {workspace.models.map(name => <option key={name}>{name}</option>)}</select></label>
          <p>Test PR-AUC {score(selectedMetrics?.pr_auc)} · F1 {score(selectedMetrics?.f1)}</p>
          <p>Labelled test alerts {confusion ? number(confusion[1] + confusion[3]) : "Unavailable"}</p>
          <p>Flags identify candidates for human review.</p>
        </section>
        <section><h3>Recent investigations</h3>{records.length ? records.slice(0, 5).map(r =>
          <p key={r.id}>{r.transaction_id} · {r.model} · {r.decision}</p>) : <p>No reviews yet.</p>}</section>
      </>}
      {workspace && (page === 1 || page === 2 || page === 4) && <>
        <section><div className="controls">
          <label>Transaction ID<input value={id} disabled={busy} onChange={e => {setId(e.target.value); clearInspection();}}/></label>
          <label>Model<select value={model} disabled={busy} onChange={e => {setModel(e.target.value); clearInspection();}}>
            {workspace.models.map(name => <option key={name}>{name}</option>)}</select></label>
          <button disabled={busy || !model} onClick={() => void action(inspect)}>Inspect</button>
        </div>
        {!workspace.models.length && <p>No saved models are available.</p>}
        {prediction && <>
          <p>{prediction.dataset} · Step {prediction.step} · Model {prediction.model}</p>
          <p>Model version <code title={prediction.model_version}>{short(prediction.model_version)}</code> ·
            Dataset version <code title={prediction.dataset_version}>{short(prediction.dataset_version)}</code></p>
          <div className="cards">
            <article>Fraud probability<strong>{score(prediction.fraud_probability)}</strong></article>
            <article>Anomaly score<strong>{score(prediction.anomaly_score)}</strong></article>
            <article>Uncertainty<strong>{score(prediction.uncertainty)}</strong></article>
            <article>Review flag<strong>{prediction.review_flag ? "Needs review" : "Not flagged"}</strong></article>
            <article>Disagreement flag<strong>{prediction.uncertainty_review == null ? "Unavailable" : prediction.uncertainty_review ? "Review" : "Within cutoff"}</strong></article>
          </div>
          <button disabled={busy} onClick={() => void action(async () =>
            setEvidence(await api<Evidence>("transactions/" + prediction.transaction_id + "/explain?model=" + encodeURIComponent(prediction.model))))}>View evidence</button>
        </>}
        {page === 1 && transaction && <details><summary>Transaction features</summary>
          <div className="feature-list">{transaction.features.map((v, i) =>
            <span key={i}>{transaction.feature_names[i]} · {score(v)}</span>)}</div></details>}
        </section>
        {page === 2 && graph && <>
          <section><label>Maximum edges<select value={limit} disabled={busy} onChange={e => setLimit(Number(e.target.value))}>
            {[10, 20, 30, 50].map(n => <option key={n} value={n}>{n}</option>)}</select></label>
            <button disabled={busy} onClick={() => void action(async () =>
              setGraph(await api<Graph>("transactions/" + id + "/graph?limit=" + limit)))}>Refresh neighbourhood</button></section>
          <GraphView graph={graph} onSelect={selectNode}/>
        </>}
        {evidence && <EvidenceView evidence={evidence}/>}
        {page === 4 && <section><h3>Human review</h3>
          <label>Decision<select value={decision} onChange={e => setDecision(e.target.value)}>
            {["pending", "reviewed", "escalated"].map(v => <option key={v}>{v}</option>)}</select></label>
          <label>Review notes<input maxLength={2000} value={notes} onChange={e => setNotes(e.target.value)}/></label>
          <button disabled={busy || !prediction || prediction.model !== model || String(prediction.transaction_id) !== id}
            onClick={() => void action(saveReview)}>Save review</button>
          <h3>Recent reviews</h3>{records.length ? records.map(r => <article key={r.id}>
            <strong>{r.transaction_id} · {r.decision}</strong><p>{r.model} · {r.created_at}</p>
            {r.evidence?.summary && <p>{r.evidence.summary}</p>}{r.notes && <p>{r.notes}</p>}
          </article>) : <p>No reviews yet.</p>}
        </section>}
      </>}
      {workspace && page === 3 && <>
        <section><h3>Chronological evaluation</h3>
          <p>Train through step {workspace.dataset.split.train_end}; validation through step {workspace.dataset.split.val_end}; later steps are test.</p>
          <p>Labelled test: {number(workspace.dataset.split_labelled.test.illicit)} illicit, {number(workspace.dataset.split_labelled.test.licit)} licit.</p>
          <label>Inspect run metadata<select value={labModel} onChange={e => setLabModel(e.target.value)}>
            {workspace.models.map(name => <option key={name}>{name}</option>)}</select></label>
          {workspace.metadata[labModel] && <>
            <p>{workspace.metadata[labModel].kind} · seed {workspace.metadata[labModel].seed} ·
              {workspace.metadata[labModel].feature_set} features · {workspace.metadata[labModel].n_features} columns</p>
            <details><summary>Full run metadata and feature schema</summary>
              <pre>{JSON.stringify(workspace.metadata[labModel], null, 2)}</pre></details>
          </>}
        </section>
        <ModelChart rows={rows} metadata={workspace.metadata}/>
        <section><h3>Saved run metrics</h3><table><thead><tr>
          <th>Run</th><th>PR-AUC</th><th>ROC-AUC</th><th>F1</th><th>Threshold</th>
        </tr></thead><tbody>{rows.map(([name, metrics]) => <tr key={name}>
          <td>{name}</td><td>{score(metrics.pr_auc)}</td><td>{score(metrics.roc_auc)}</td>
          <td>{score(metrics.f1)}</td><td>{score(metrics.threshold)}</td>
        </tr>)}</tbody></table>{!rows.length && <p>No saved results available.</p>}</section>
      </>}
    </main>
  </>;
}
createRoot(document.getElementById("root")!).render(<App/>);
