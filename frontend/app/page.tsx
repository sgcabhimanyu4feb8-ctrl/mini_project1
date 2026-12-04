"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { motion } from "framer-motion";
import { Activity, ArrowDown, ArrowRight, BookOpenText, Check, ChevronRight, CircleHelp, Database, FileSpreadsheet, Files, FlaskConical, HeartPulse, History, Info, LayoutDashboard, LoaderCircle, ScanHeart, ScanSearch, Settings2, ShieldCheck, Sparkles, UploadCloud, Workflow, X } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Button } from "@/components/ui/button";

type Page = "overview" | "dataset" | "prediction" | "batch" | "models" | "method" | "explain" | "history" | "about";
type AnyRecord = Record<string, any>;
const NAV: { id: Page; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard }, { id: "dataset", label: "Dataset studio", icon: Database },
  { id: "models", label: "Model laboratory", icon: Activity },
  { id: "prediction", label: "Make prediction", icon: ScanHeart }, { id: "batch", label: "Batch prediction", icon: Files },
  { id: "explain", label: "Explainable AI", icon: ScanSearch }, { id: "method", label: "Ensemble architecture", icon: Workflow },
  { id: "history", label: "Experiment history", icon: History },
  { id: "about", label: "About project", icon: BookOpenText }
];
const TITLES = Object.fromEntries(NAV.map(n => [n.id, n.label])) as Record<Page, string>;
const COLORS = ["#2f8b69", "#7562bd", "#4f7fb8", "#bb7b3f", "#bb5e68", "#4f8c5a", "#956bb0"];
const FEATURE_DESCRIPTIONS: Record<string, string> = {
  cp: "Chest pain type",
  trestbps: "Resting blood pressure",
  chol: "Serum cholesterol",
  fbs: "Fasting blood sugar >120 mg/dL",
  restecg: "Resting electrocardiogram results",
  thalach: "Maximum heart rate achieved",
  exang: "Exercise-induced angina",
  oldpeak: "ST depression induced by exercise relative to rest",
  slope: "Peak exercise ST segment slope",
  ca: "Number of major vessels by fluoroscopy",
  thal: "Thalassemia category",
};
function featureLabel(name: string) {
  const description = FEATURE_DESCRIPTIONS[name.trim().toLowerCase()];
  return description ? `${name} (${description})` : name;
}

function apiBase() {
  if (typeof window === "undefined") return process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
  return (localStorage.getItem("heartshield_api") || process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000").replace(/\/$/, "");
}
async function request(path: string, options?: RequestInit) {
  const response = await fetch(`${apiBase()}${path}`, options);
  let result: AnyRecord = {};
  try { result = await response.json(); } catch { result = { detail: "The API returned an unreadable response." }; }
  if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : result.detail?.message || JSON.stringify(result.detail) || "Request failed");
  return result;
}
function fmt(value: unknown) { return typeof value === "number" ? value.toFixed(3) : value == null ? "—" : String(value); }
function downloadCsv(csv: string) { const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); const link = document.createElement("a"); link.href = url; link.download = "heartshield_predictions.csv"; link.click(); URL.revokeObjectURL(url); }
function ErrorBox({ error }: { error: string }) { return <div className="error-box"><Info size={16}/><div><b>That didn’t work.</b><span>{error}</span><small>API: {apiBase()}</small></div></div>; }
function Empty({ icon: Icon = CircleHelp, title, body }: { icon?: typeof CircleHelp; title: string; body: string }) { return <div className="empty"><span className="empty-icon"><Icon size={21}/></span><h3>{title}</h3><p>{body}</p></div>; }

export default function Home() {
  const [page, setPage] = useState<Page>("overview");
  const [apiAddress, setApiAddress] = useState("");
  const [apiModal, setApiModal] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dataset, setDataset] = useState<AnyRecord | null>(null);
  const [health, setHealth] = useState<AnyRecord | null>(null);
  const [metrics, setMetrics] = useState<AnyRecord | null>(null);
  const [schema, setSchema] = useState<AnyRecord | null>(null);
  const [target, setTarget] = useState("");
  const [targetValues, setTargetValues] = useState<AnyRecord[]>([]);
  const [positive, setPositive] = useState<unknown[]>([]);
  const [training, setTraining] = useState<AnyRecord | null>(null);
  const [trainingSeconds, setTrainingSeconds] = useState(0);
  const [predictions, setPredictions] = useState<AnyRecord[]>([]);
  const [predictionMapping, setPredictionMapping] = useState<AnyRecord | null>(null);
  const [explanation, setExplanation] = useState<AnyRecord | null>(null);
  const [experiments, setExperiments] = useState<AnyRecord[]>([]);
  const [recentPredictions, setRecentPredictions] = useState<AnyRecord[]>([]);
  const [metricName, setMetricName] = useState("roc_auc");
  const [testSize, setTestSize] = useState(.2);
  const [tuneHyperparameters, setTuneHyperparameters] = useState(false);
  const [selectedModel, setSelectedModel] = useState("");
  const [batchResult, setBatchResult] = useState<AnyRecord | null>(null);

  const run = useCallback(async (fn: () => Promise<void>) => {
    setError(""); setBusy(true);
    try { await fn(); } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }, []);

  const refresh = useCallback(async () => {
    try { const h = await request("/api/health"); setHealth(h); } catch { setHealth(null); }
    try { setDataset(await request("/api/dataset/summary")); } catch { setDataset(null); }
    try { setMetrics(await request("/api/model/metrics")); } catch { setMetrics(null); }
    try { const recent = await request("/api/predictions/recent"); setRecentPredictions(recent.predictions || []); } catch { setRecentPredictions([]); }
  }, []);

  useEffect(() => { setApiAddress(apiBase()); refresh(); }, [refresh]);
  useEffect(() => {
    if (training?.status !== "running") return;
    let failures = 0;
    let requestPending = false;
    const timer = setInterval(async () => {
      if (requestPending) return;
      requestPending = true;
      try {
        const state = await request("/api/model/status");
        failures = 0;
        setTraining(state);
        if (state.status === "complete") { setMetrics(await request("/api/model/metrics")); refresh(); }
        if (state.status === "failed") setError(state.error || "Training failed.");
      } catch (e) {
        failures += 1;
        if (failures >= 3) {
          const detail = e instanceof Error ? e.message : String(e);
          setTraining({ status: "unavailable", error: `Could not read training status after three attempts. The backend may still be running. ${detail}` });
        }
      } finally {
        requestPending = false;
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [training?.status, refresh]);

  useEffect(() => {
    if (training?.status !== "running") { setTrainingSeconds(0); return; }
    const startedAt = Date.now();
    const timer = setInterval(() => setTrainingSeconds(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [training?.status]);

  useEffect(() => {
    setError("");
    if (page === "overview") refresh();
    if (page === "dataset") request("/api/dataset/summary").then(async d => { setDataset(d); if (d.target) { setTarget(d.target); const values = await request(`/api/dataset/values?column=${encodeURIComponent(d.target)}`); setTargetValues(values.values || []); setPositive((values.values || []).filter((v:AnyRecord) => (d.positive_labels || []).includes(String(v.value))).map((v:AnyRecord) => v.value)); } }).catch(() => setDataset(null));
    if (page === "models") {
      request("/api/model/status").then(setTraining).catch(() => setTraining(null));
      request("/api/model/metrics").then(setMetrics).catch(() => setMetrics(null));
    }
    if (page === "prediction") request("/api/model/schema").then(setSchema).catch(() => setSchema(null));
    if (page === "explain") request("/api/explain/global").then(setExplanation).catch(() => setExplanation(null));
    if (page === "history") request("/api/experiments").then(x => setExperiments(x.experiments || [])).catch(() => setExperiments([]));
  }, [page, refresh]);

  async function uploadDataset(file: File) {
    const form = new FormData(); form.append("file", file);
    await run(async () => { const d = await request("/api/dataset/upload", { method: "POST", body: form }); setDataset(d); setTarget(""); setTargetValues([]); setPositive([]); });
  }
  async function loadDemoDataset() {
    await run(async () => {
      const source = await fetch("/heartshield-demo.csv");
      if (!source.ok) throw new Error("The UCI demo CSV could not be loaded.");
      const form = new FormData();
      form.append("file", await source.blob(), "uci-cleveland-heart-disease.csv");
      const uploaded = await request("/api/dataset/upload", { method: "POST", body: form });
      const observed = await request("/api/dataset/values?column=target");
      const positiveLabels = (observed.values || [])
        .filter((item: AnyRecord) => [1, 2, 3, 4].includes(Number(item.value)))
        .map((item: AnyRecord) => item.value);
      if (!positiveLabels.length || positiveLabels.length === observed.values?.length) {
        throw new Error("The public demo labels did not match the expected UCI target values.");
      }
      await request("/api/dataset/configure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target: "target", positive_labels: positiveLabels }),
      });
      const summary = await request("/api/dataset/summary");
      setDataset({ ...summary, dataset_id: uploaded.dataset_id });
      setTarget("target");
      setTargetValues(observed.values || []);
      setPositive(positiveLabels);
    });
  }
  async function chooseTarget(column: string) {
    setTarget(column); setTargetValues([]); setPositive([]);
    if (!column) return;
    await run(async () => { const d = await request(`/api/dataset/values?column=${encodeURIComponent(column)}`); setTargetValues(d.values || []); if (d.values?.length === 2 && d.values.some((x: AnyRecord) => x.value === 1)) setPositive([1]); });
  }
  async function configureTarget() {
    await run(async () => {
      const d = await request("/api/dataset/configure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ target, positive_labels: positive }) });
      setDataset({ ...d, dataset_id: (await request("/api/dataset/summary")).dataset_id });
    });
  }
  async function startTraining() {
    await run(async () => { await request("/api/model/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ test_size: testSize, random_state: 42, tune_hyperparameters: tuneHyperparameters }) }); setTraining({ status: "running", message: "Training started" }); });
  }
  async function checkTrainingStatus() {
    try {
      setError("");
      const state = await request("/api/model/status");
      setTraining(state);
      if (state.status === "complete") { setMetrics(await request("/api/model/metrics")); refresh(); }
      if (state.status === "failed") setError(state.error || "Training failed.");
    } catch (e) {
      const detail = e instanceof Error ? e.message : String(e);
      setTraining({ status: "unavailable", error: `Could not reach the API. ${detail}` });
    }
  }
  async function predict(form: HTMLFormElement) {
    const values: AnyRecord = Object.fromEntries(new FormData(form).entries());
    for (const field of schema?.features || []) if (!field.categorical) values[field.name] = Number(values[field.name]);
    await run(async () => {
      const result = await request("/api/explain/individual", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ records: [values] }) });
      setPredictions(result.predictions || []); setPredictionMapping(result.label_mapping || null); setExplanation({ ...explanation, individual: result });
    });
  }
  async function uploadBatch(file: File) {
    const form = new FormData(); form.append("file", file);
    await run(async () => setBatchResult(await request("/api/predict/batch", { method: "POST", body: form })));
  }
  async function saveApi() { localStorage.setItem("heartshield_api", apiAddress.trim()); setApiModal(false); await refresh(); }

  const modelRows = useMemo<AnyRecord[]>(() => Object.entries(metrics?.metrics || {}).map(([name, values]) => { const model = values as AnyRecord; return { name, ...model }; }), [metrics]);
  const pageTitle = TITLES[page];
  const pageBody = () => {
    if (page === "overview") return <>
      <div className="eyebrow"><span/>A RESEARCH WORKSPACE FOR CAREFUL INQUIRY</div>
      <div className="hero"><div><h1>Understand the evidence.<br/><em>Keep people at the center.</em></h1><p>Explore what an ensemble learns from your dataset, see how it performs, and keep its limits in view.</p><button className="button primary" onClick={() => setPage("dataset")}>Bring in a dataset <ArrowRight size={15}/></button></div><div className="hero-orbit"><div className="orbit orbit-outer"/><div className="orbit orbit-inner"/><span className="hero-heart"><HeartPulse size={34}/></span><span className="orbit-label label-one">DATA</span><span className="orbit-label label-two">EVIDENCE</span></div></div>
      <div className="notice"><ShieldCheck size={18}/><div><b>A research tool, not a diagnosis.</b><span>HeartShield has not been clinically validated. Its predictions should not guide medical decisions.</span></div><button className="link-button" onClick={() => setPage("about")}>Read the context <ArrowRight size={13}/></button></div>
      <div className="section-title"><div><h2>Your workspace</h2><p>{metrics ? "Current results reflect the held-out test set." : dataset ? "Your dataset is ready for a training run." : "No data has been loaded yet."}</p></div><span className="status-chip"><i className={health?.status === "ok" ? "online" : ""}/>{health?.status === "ok" ? "API CONNECTED" : "API NOT CONNECTED"}</span></div>
      <div className="stats-grid"><Stat icon={Database} label="Active dataset" value={dataset ? `${dataset.rows?.toLocaleString()} rows` : "Not connected"} note={dataset ? `${dataset.columns_count} columns · ${Object.values(dataset.missing_values || {}).reduce((a: any,b: any)=>a+b,0)} missing` : "Upload a CSV to begin"}/><Stat icon={FlaskConical} label="Model status" value={health?.model_trained ? "Trained" : "Awaiting data"} note={metrics ? `${Object.keys(metrics.metrics || {}).length} model pipelines evaluated` : "Training runs appear here"}/><Stat icon={Activity} label="Latest evaluation" value={metrics ? `ROC-AUC ${fmt(metrics.metrics?.["Stacked Ensemble"]?.roc_auc)}` : "No results yet"} note={metrics ? `Held-out test · n=${metrics.test_rows}` : "Reported after training"}/></div>
      {metrics ? <ChartCard rows={modelRows} metric={metricName} setMetric={setMetricName}/> : <div className="empty compact-empty"><span className="empty-icon"><Activity size={19}/></span><h3>No evaluation yet.</h3><p>Train a model to see its actual results on the held-out test set.</p></div>}{recentPredictions.length>0&&<div className="panel"><div className="section-title"><div><h2>Recent model outputs</h2><p>Research predictions from this API session. Patient inputs are not retained here.</p></div></div><Table columns={["Time","Type","Predicted binary class","Model probability"]} rows={recentPredictions.map(x=>({Time:new Date(x.created_at).toLocaleString(),Type:x.source,"Predicted binary class":x.predicted_class,"Model probability":`${(x.model_probability*100).toFixed(1)}%`}))}/></div>}
      <div className="section-title space-top"><div><h2>A good place to start</h2><p>A clear path from data to a measured model output.</p></div></div><div className="steps-grid"><Step num="01" icon={FileSpreadsheet} title="Bring a dataset" text="Upload your CSV and review its columns, missing values, and target." onClick={()=>setPage("dataset")}/><Step num="02" icon={FlaskConical} title="Train and compare models" text="Evaluate the ensemble alongside individual classifiers." onClick={()=>setPage("models")}/><Step num="03" icon={ScanHeart} title="Make an individual prediction" text="Enter one record using the fitted model’s input fields." onClick={()=>setPage("prediction")}/></div>
    </>;
    if (page === "dataset") return <><Heading eyebrow="DATASET STUDIO" title={<>Start with <em>your data.</em></>} text="Bring your own CSV, or explore a public reference dataset. We show the target mapping before you train."/><div className="upload-panel" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();const file=e.dataTransfer.files[0];if(file)uploadDataset(file)}}><UploadCloud size={26}/><h2>Bring in a heart disease dataset</h2><p>Choose your CSV to inspect its columns, missing values, and duplicates.</p><label className="button primary">Choose CSV<input type="file" accept=".csv,text/csv" onChange={e=>e.target.files?.[0]&&uploadDataset(e.target.files[0])}/></label><small>CSV · Up to 30 MB</small><div className="demo-source"><span>Prefer to see a complete run first?</span><button className="button secondary" onClick={loadDemoDataset} disabled={busy}>EXPLORE UCI HEART DISEASE (CLEVELAND) SAMPLE <ArrowRight size={14}/></button><small>303 published records · label mapping is shown below</small><a href="https://archive.ics.uci.edu/dataset/45/heart%2Bdisease" target="_blank" rel="noreferrer">UCI source, citation and license</a></div></div>{busy&&<div className="inline-status"><LoaderCircle className="spin" size={15}/>Reading your dataset…</div>}{dataset&&<><div className="panel data-panel"><div className="section-title"><div><h2>Dataset inspection</h2><p>{dataset.dataset_id} · {dataset.rows} rows · {dataset.columns_count} columns</p></div><span className="status-chip">{dataset.duplicate_rows} duplicate rows</span></div><div className="quality-grid"><Stat label="Numeric columns" value={dataset.numeric_columns?.length}/><Stat label="Categorical columns" value={dataset.categorical_columns?.length}/><Stat label="Missing cells" value={Number(Object.values(dataset.missing_values||{}).reduce((a:any,b:any)=>a+Number(b),0))}/><Stat label="IQR outliers" value={Number(Object.values(dataset.outlier_counts_iqr||{}).reduce((a:any,b:any)=>a+Number(b),0))}/></div><label className="field-label">Target column<select value={target||dataset.target||""} onChange={e=>chooseTarget(e.target.value)}><option value="">Choose a target explicitly</option>{dataset.columns?.map((c:string)=><option key={c}>{c}</option>)}</select></label>{target&&targetValues.length>0&&<div className="target-box"><b>Which label(s) count as positive?</b><p>Select all positive labels. Remaining labels become negative; this mapping is recorded with the experiment.</p><div className="choice-row">{targetValues.map(x=><label key={String(x.value)}><input type="checkbox" checked={positive.includes(x.value)} onChange={e=>setPositive(e.target.checked?[...positive,x.value]:positive.filter(v=>v!==x.value))}/>{String(x.value)} <small>{x.count} rows</small></label>)}</div><button className="button secondary" onClick={configureTarget}>Save target mapping <ArrowRight size={14}/></button></div>}
        {dataset.class_distribution&&Object.keys(dataset.class_distribution).length>0&&<ClassDistribution distribution={dataset.class_distribution}/>}<CorrelationMatrix data={dataset.correlation}/><h3 className="subhead">Column quality</h3><div className="data-list">{dataset.columns?.map((c:string)=><div key={c}><b>{c}</b><span>{dataset.dtypes?.[c]} · {dataset.missing_values?.[c]||0} missing · {dataset.outlier_counts_iqr?.[c]??0} IQR outliers</span></div>)}</div><h3 className="subhead">First rows</h3><Table columns={dataset.columns||[]} rows={dataset.preview||[]}/>{dataset.target&&<p className="success-note"><Check size={14}/> Target configured · positive labels: {(dataset.positive_labels||[]).join(", ")}</p>}</div></>}{error&&<ErrorBox error={error}/>}</>;
    if (page === "models") return <><Heading eyebrow="MODEL LABORATORY" title={<>Compare models <em>with care.</em></>} text="Review sensitivity, calibration, and other measures together before drawing conclusions."/><div className="train-panel"><div><b>Ready to train?</b><p>Stratified holdout evaluation and out-of-fold stacking run on your configured dataset.</p></div><label className="train-control">Test split<select value={testSize} onChange={e=>setTestSize(Number(e.target.value))}><option value={0.2}>20%</option><option value={0.25}>25%</option><option value={0.3}>30%</option></select></label><label className="train-check"><input type="checkbox" checked={tuneHyperparameters} onChange={e=>setTuneHyperparameters(e.target.checked)}/> Tune hyperparameters</label><Button className="button primary" onClick={startTraining} disabled={training?.status==="running"||training?.status==="unavailable"}>{training?.status==="running"?<><LoaderCircle size={15} className="spin"/>Training {Math.floor(trainingSeconds/60)}:{String(trainingSeconds%60).padStart(2,"0")}</>:<>Train models <ArrowRight size={14}/></>}</Button></div>{training?.status==="failed"&&<ErrorBox error={training.error||"Training failed."} />}{training?.status==="unavailable"&&<div className="error-box"><Info size={16}/><div><b>Training status is unavailable.</b><span>{training.error}</span><button className="button secondary" onClick={checkTrainingStatus}>Check status again</button></div></div>}{training?.status==="running"&&<div className="progress"><div><span>{training.message||"Training models"}</span><b>{Math.floor(trainingSeconds/60)}:{String(trainingSeconds%60).padStart(2,"0")} elapsed</b></div><i className="indeterminate"/><small className="subtle">A full run refits models across folds. Tuning takes longer; leave both terminals open while it runs.</small></div>}{error&&<ErrorBox error={error}/>}<div className="metric-intro"><MetricBrief title="Sensitivity" text="How often positive labels in the evaluation set are identified."/><MetricBrief title="Calibration" text="How closely predicted probabilities match observed outcomes."/><MetricBrief title="Specificity" text="How often negative labels in the evaluation set are identified."/></div>{metrics?<><div className="panel"><div className="section-title"><div><h2>Held-out test results</h2><p>Train n={metrics.train_rows} · Test n={metrics.test_rows} · {metrics.folds}-fold internal stacking</p></div><span className="status-chip">REAL TEST PREDICTIONS</span></div><p className="calibration-note">{metrics.calibration_status}</p><label className="field-label small-field">Compare metric<select value={metricName} onChange={e=>setMetricName(e.target.value)}><option value="roc_auc">ROC-AUC</option><option value="recall_sensitivity">Sensitivity</option><option value="specificity">Specificity</option><option value="brier_score">Brier score</option></select></label><ChartCard rows={modelRows} metric={metricName} setMetric={setMetricName}/><Table columns={["Model","Accuracy","Precision","Sensitivity","Specificity","F1","ROC-AUC","PR-AUC","Brier"]} rows={modelRows.map(r=>({Model:r.name,Accuracy:fmt(r.accuracy),Precision:fmt(r.precision),Sensitivity:fmt(r.recall_sensitivity),Specificity:fmt(r.specificity),F1:fmt(r.f1),"ROC-AUC":fmt(r.roc_auc),"PR-AUC":fmt(r.pr_auc),Brier:fmt(r.brier_score)}))}/><label className="field-label small-field">Confusion matrix for<select value={selectedModel||modelRows[0]?.name||""} onChange={e=>setSelectedModel(e.target.value)}>{modelRows.map(r=><option key={r.name}>{r.name}</option>)}</select></label><Confusion rows={modelRows} name={selectedModel||modelRows[0]?.name}/><details className="details"><summary>Cross-validation results</summary><pre>{JSON.stringify(metrics.cross_validation,null,2)}</pre></details></div><CurveChart rows={modelRows} kind="roc_curve" title="ROC curves"/><CurveChart rows={modelRows} kind="pr_curve" title="Precision–recall curves"/><CurveChart rows={modelRows} kind="calibration_curve" title="Calibration curves"/></>:<Empty icon={Activity} title="No training run yet" body="Metrics appear here after a real model training run. No placeholder scores are used."/>}</>;
    if (page === "prediction") return <><Heading eyebrow="INDIVIDUAL PREDICTION" title={<>Assess a <em>single record.</em></>} text="Enter values that match the fitted model’s input fields and their original units."/>{schema?<form className="panel" onSubmit={e=>{e.preventDefault();predict(e.currentTarget)}}><div className="section-title"><div><h2>Record inputs</h2><p>Values follow the model’s fitted input schema.</p></div></div><div className="form-grid">{schema.features.map((f:AnyRecord)=><label className="field-label" key={f.name}>{featureLabel(f.name)}<input name={f.name} type={f.categorical?"text":"number"} step={f.categorical?undefined:"any"} required/></label>)}</div><button className="button primary" disabled={busy}>{busy?<LoaderCircle size={15} className="spin"/>:"Run prediction"}</button></form>:<Empty icon={ScanHeart} title="No fitted model is available." body="Upload a dataset, configure its target, and train a model before making predictions."/>}{error&&<ErrorBox error={error} />}{predictions[0]&&<PredictionCard row={predictions[0]} explanation={explanation?.individual} mapping={predictionMapping}/>}<p className="disclaimer"><ShieldCheck size={14}/> Research output only · not medical advice, a diagnosis, or a measure of clinical certainty.</p></>;
    if (page === "batch") return <><Heading eyebrow="BATCH PREDICTION" title={<>Run predictions for a <em>CSV batch.</em></>} text="Upload a separate CSV with the fitted model’s feature columns. No target column is needed."/><div className="upload-panel" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();const file=e.dataTransfer.files[0];if(file)uploadBatch(file)}}><Files size={25}/><h2>Choose an inference CSV</h2><p>Predictions run against the currently fitted model.</p><label className="button primary">Choose CSV<input type="file" accept=".csv,text/csv" onChange={e=>e.target.files?.[0]&&uploadBatch(e.target.files[0])}/></label><small>No target column required</small></div>{busy&&<div className="inline-status"><LoaderCircle className="spin" size={15}/>Checking columns and generating predictions…</div>}{error&&<ErrorBox error={error} />}{batchResult&&<div className="panel"><div className="section-title"><div><h2>{batchResult.summary.rows} records processed</h2><p>{batchResult.summary.predicted_positive} predicted positive · mean model probability {(batchResult.summary.mean_ensemble_probability*100).toFixed(1)}%</p></div><button className="button secondary" onClick={()=>downloadCsv(batchResult.results_csv)}>Download results <ArrowRight size={14}/></button></div><Table columns={batchResult.columns||[]} rows={(batchResult.rows||[]).slice(0,30)}/><small className="subtle">First 30 rows shown. {batchResult.disclaimer}</small></div>}</>;
    if (page === "method") return <><Heading eyebrow="ENSEMBLE ARCHITECTURE" title={<>How the <em>ensemble works.</em></>} text="Each training row receives predictions from models that did not train on it. Those out-of-fold predictions teach the final learner."/><div className="architecture">{([["Dataset","User selected features and target",Database],["Preprocessing","Imputation, encoding and scaling fit within folds",Settings2],["Stratified K-Fold","Preserve class balance where possible",Workflow],["Base learners","Logistic · Forest · XGBoost · SVM · KNN · Gradient Boosting",FlaskConical],["Out-of-fold predictions","Each row receives an out-of-fold model output",Activity],["Meta-learner","Logistic Regression combines the outputs",Sparkles],["Calibration","Sigmoid calibration when supported by the data",Activity],["Final prediction","Evaluated against held-out data",HeartPulse]] as [string,string,typeof Database][]).map(([title,description,Icon],i)=><div className="architecture-item" key={String(title)}><span className="arch-number">{String(i+1).padStart(2,"0")}</span><span className="arch-icon"><Icon size={17}/></span><div><b>{String(title)}</b><p>{String(description)}</p></div>{i<7&&<ArrowDown className="arch-down" size={15}/>}</div>)}</div><div className="formula"><span>MATHEMATICAL SKETCH</span><p>For each fold k, base learner m predicts p<sub>m,k</sub> on the held-out fold. The meta-learner g is fit on the out-of-fold matrix Z, then combines base predictions for unseen records: P(y=1|x)=g(p₁(x), …, pₘ(x)).</p></div></>;
    if (page === "explain") return <><Heading eyebrow="EXPLAINABLE AI" title={<>What influenced <em>this model?</em></>} text="Global permutation importance shows how held-out ROC-AUC changes when a feature is shuffled. It describes model behavior, not cause."/>{explanation?.feature_importance?<div className="panel"><div className="section-title"><div><h2>Global feature importance</h2><p>{explanation.method}</p></div></div>{explanation.feature_importance.map((x:AnyRecord)=><div className="importance-row" key={x.feature}><span>{x.feature}</span><div><i style={{width:`${Math.max(1,Math.min(100,Math.abs(x.importance_mean)*800))}%`}}/></div><b>{fmt(x.importance_mean)}</b></div>)}<p className="subtle">{explanation.note}</p></div>:<Empty icon={ScanSearch} title="No explanation available yet" body="Train a model to calculate permutation importance on held-out data."/>}<div className="notice"><Info size={17}/><div><b>These are model explanations, not clinical causes.</b><span>Individual SHAP explanations are attempted for compatible fitted pipelines and may be unavailable for some schemas.</span></div></div></>;
    if (page === "history") return <><Heading eyebrow="EXPERIMENT HISTORY" title={<>Review your <em>experiments.</em></>} text="Completed training runs appear here with their dataset, split, folds, and actual evaluation metrics."/>{experiments.length?<div className="history-grid">{experiments.map(x=><article className="panel" key={x.experiment_id}><span className="status-chip">{x.status} · {x.created_at}</span><h2>Experiment {x.experiment_id}</h2><p>Dataset {x.dataset_id} · {x.train_rows} train / {x.test_rows} test · {x.folds} folds</p><details className="details"><summary>Configuration and metrics</summary><pre>{JSON.stringify({metrics:x.metrics,positive_labels:x.positive_labels,features:x.feature_columns},null,2)}</pre></details></article>)}</div>:<Empty icon={History} title="No training runs yet" body="Completed experiments will be recorded here."/>}</>;
    return <><Heading eyebrow="ABOUT HEARTSHIELD" title={<>About <em>HeartShield.</em></>} text="HeartShield is an academic demonstration of stacked machine learning for heart disease datasets."/><div className="about-grid"><article className="panel"><span className="about-icon"><BookOpenText size={18}/></span><h2>The research question</h2><p>Can combining complementary classifiers improve predictive performance, stability, and probability quality compared with individual models?</p></article><article className="panel"><span className="about-icon"><ShieldCheck size={18}/></span><h2>What this is not</h2><p>This project is not a medical device and has not been clinically validated. Outputs describe model behavior on data; they do not establish a person’s health status.</p></article></div><div className="notice"><Info size={17}/><div><b>Keep the human context in view.</b><span>Dataset composition, label quality, and evaluation design shape what a model can learn. A probability is not a guarantee, and an association is not a cause.</span></div></div><div className="panel stack-note"><b>Implementation note</b><p>This workspace keeps the interactive client in Next.js and the training and inference service in FastAPI. The API currently keeps the uploaded dataset in process memory; upload it again after restarting the backend.</p></div></>;
  };

  return <div className="app-shell"><aside className="sidebar"><a className="brand" href="#"><span className="brand-mark"><HeartPulse size={19}/></span><span>heartshield<small>RESEARCH WORKSPACE</small></span></a><div className="side-label">WORKSPACE</div><nav aria-label="Main navigation">{NAV.map(item=>{const Icon=item.icon;return <button key={item.id} className={`nav-item ${page===item.id?"active":""}`} aria-label={item.label} title={item.label} aria-current={page===item.id?"page":undefined} onClick={()=>setPage(item.id)}><Icon size={17}/>{item.label}</button>})}</nav><div className="side-bottom"><span className={health?.status==="ok"?"online-dot":"offline-dot"}/>{health?.status==="ok"?"API connected":"Local research workspace"}<button onClick={()=>setApiModal(true)} aria-label="Configure API"><Settings2 size={16}/></button></div></aside><main className="main"><header className="topbar"><div className="crumb">HeartShield <ChevronRight size={13}/><b>{pageTitle}</b></div></header><motion.div key={page} className="content" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}} transition={{duration:.2}}>{pageBody()}</motion.div><footer className="footer"><span>HeartShield <i>· Academic research interface</i></span><span>For research and demonstration only</span></footer></main>{apiModal&&<div className="modal-backdrop" role="presentation" onClick={()=>setApiModal(false)}><div className="modal" role="dialog" aria-modal="true" aria-labelledby="api-heading" onClick={e=>e.stopPropagation()}><button className="modal-close" onClick={()=>setApiModal(false)}><X size={16}/></button><span className="about-icon"><Settings2 size={17}/></span><h2 id="api-heading">Connect to the HeartShield API</h2><p>Use the address where your FastAPI service is running.</p><label className="field-label">API base address<input value={apiAddress} onChange={e=>setApiAddress(e.target.value)} placeholder="http://localhost:8000"/></label><button className="button primary" onClick={saveApi}>Save connection <ArrowRight size={14}/></button></div></div>}</div>;
}

function Heading({eyebrow,title,text}:{eyebrow:string;title:ReactNode;text:string}){return <><div className="eyebrow"><span/>{eyebrow}</div><h1>{title}</h1><p className="lede">{text}</p></>}
function Stat({icon:Icon,label,value,note}:{icon?:typeof Database;label:string;value:ReactNode;note?:string}){return <article className="stat-card"><div><span>{label}</span>{Icon&&<Icon size={16}/>}</div><strong>{value||"—"}</strong>{note&&<small>{note}</small>}</article>}
function Step({num,icon:Icon,title,text,onClick}:{num:string;icon:typeof Database;title:string;text:string;onClick:()=>void}){return <button className="step-card" onClick={onClick}><span className="step-num">{num}</span><i><Icon size={17}/></i><b>{title}</b><span>{text}</span><small>Explore <ArrowRight size={12}/></small></button>}
function ChartCard({rows,metric,setMetric}:{rows:AnyRecord[];metric:string;setMetric:(v:string)=>void}){const labels:Record<string,string>={roc_auc:"ROC-AUC",recall_sensitivity:"Sensitivity",specificity:"Specificity",brier_score:"Brier score"};const data=rows.map(r=>({name:r.name,value:r[metric]})).filter(r=>typeof r.value==="number");return <div className="chart-card"><div className="chart-heading"><div><b>Model comparison</b><p>Values calculated from held-out test predictions.</p></div><select aria-label="Select metric" value={metric} onChange={e=>setMetric(e.target.value)}>{Object.entries(labels).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></div>{data.length?<div className="chart-area"><ResponsiveContainer width="100%" height={245}><BarChart data={data} margin={{top:8,right:14,bottom:38,left:0}}><CartesianGrid stroke="#e1e9e4" vertical={false}/><XAxis dataKey="name" angle={-20} textAnchor="end" interval={0} tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><YAxis domain={[0,1]} tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:"#ffffff",border:"1px solid #dce6df",borderRadius:8,color:"#2e4036"}} formatter={(v:any)=>[Number(v).toFixed(3),labels[metric]]}/><Bar dataKey="value" radius={[5,5,0,0]}>{data.map((_,i)=><Cell key={i} fill={COLORS[i%COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer></div>:<Empty title="Nothing to chart yet" body="Train a model to compare its real evaluation scores."/>}</div>}
function ClassDistribution({distribution}:{distribution:Record<string,number>}){const data=Object.entries(distribution).map(([label,count])=>({label,count}));return <div className="chart-card"><div className="chart-heading"><div><b>Target distribution</b><p>Observed labels from the selected target column.</p></div></div><ResponsiveContainer width="100%" height={175}><BarChart data={data} margin={{top:10,right:15,bottom:4,left:0}}><CartesianGrid stroke="#e1e9e4" vertical={false}/><XAxis dataKey="label" tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><YAxis tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:"#ffffff",border:"1px solid #dce6df",borderRadius:8,color:"#2e4036"}}/><Bar dataKey="count" name="Records" radius={[5,5,0,0]}>{data.map((_,i)=><Cell key={i} fill={COLORS[i%COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer></div>}
function CorrelationMatrix({data}:{data?:{columns:string[];values:(number|null)[][]}}){if(!data?.columns?.length)return null;return <div className="chart-card"><div className="chart-heading"><div><b>Feature correlations</b><p>Pearson correlation · first {data.columns.length} numeric features. Association is not causation.</p></div></div><div className="correlation-wrap"><div className="correlation-grid" style={{gridTemplateColumns:`100px repeat(${data.columns.length},minmax(35px,1fr))`}}><span/>{data.columns.map(c=><span className="correlation-head" key={c} title={c}>{c}</span>)}{data.columns.map((row,i)=><FragmentRow key={row} label={row} values={data.values[i]||[]} columns={data.columns}/>)}</div></div></div>}
function FragmentRow({label,values,columns}:{label:string;values:(number|null)[];columns:string[]}){return <><span className="correlation-head" title={label}>{label}</span>{columns.map((c,i)=>{const v=values[i];const alpha=v==null?0:0.12+Math.abs(v)*.66;return <span key={c} className="correlation-cell" title={`${label} × ${c}: ${v==null?"unavailable":v.toFixed(2)}`} style={{background:v==null?"#edf2ee":v>=0?`rgba(62,145,101,${alpha})`:`rgba(117,98,189,${alpha})`}}>{v==null?"—":v.toFixed(1)}</span>})}</>}
function CurveChart({rows,kind,title}:{rows:AnyRecord[];kind:"roc_curve"|"pr_curve"|"calibration_curve";title:string}){const series=rows.filter(r=>r[kind]);const chart=useMemo(()=>{const xs=Array.from({length:51},(_,i)=>i/50);const points:AnyRecord[]=xs.map(x=>({x}));series.forEach((r,index)=>{const c=r[kind];let pairs:[number,number][];if(kind==="roc_curve")pairs=c.fpr.map((x:number,i:number)=>[x,c.tpr[i]]);else if(kind==="pr_curve")pairs=c.recall.map((x:number,i:number)=>[x,c.precision[i]]);else pairs=c.predicted_probability.map((x:number,i:number)=>[x,c.observed_fraction[i]]);pairs=pairs.filter(p=>Number.isFinite(p[0])&&Number.isFinite(p[1])).sort((a,b)=>a[0]-b[0]);points.forEach((point,i)=>{const x=xs[i];if(!pairs.length)return;let high=pairs.findIndex(p=>p[0]>=x);if(high<0)high=pairs.length-1;const low=Math.max(0,high-1),a=pairs[low],b=pairs[high];const y=b[0]===a[0]?a[1]:a[1]+((x-a[0])/(b[0]-a[0]))*(b[1]-a[1]);point[r.name]=Math.max(0,Math.min(1,y));});});return points},[rows,kind]);const xLabel=kind==="roc_curve"?"False positive rate":kind==="pr_curve"?"Recall":"Mean predicted probability";const yLabel=kind==="roc_curve"?"True positive rate":kind==="pr_curve"?"Precision":"Observed positive fraction";return <div className="chart-card curve-card"><div className="chart-heading"><div><b>{title}</b><p>Calculated from held-out test predictions.</p></div></div>{series.length?<><ResponsiveContainer width="100%" height={225}><LineChart data={chart} margin={{top:12,right:14,bottom:4,left:0}}><CartesianGrid stroke="#e1e9e4" strokeDasharray="3 4"/><XAxis dataKey="x" type="number" domain={[0,1]} tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><YAxis domain={[0,1]} tick={{fill:"#78877f",fontSize:10}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:"#ffffff",border:"1px solid #dce6df",borderRadius:8,color:"#2e4036"}} labelFormatter={v=>`${xLabel}: ${Number(v).toFixed(2)}`} formatter={(v:any,name:any)=>[Number(v).toFixed(3),String(name)]}/>{series.map((r,i)=><Line key={r.name} type="linear" dataKey={r.name} stroke={COLORS[i%COLORS.length]} strokeWidth={2} dot={false} connectNulls isAnimationActive={false}/>)}</LineChart></ResponsiveContainer><div className="curve-legend">{series.map((r,i)=><span key={r.name}><i style={{background:COLORS[i%COLORS.length]}}/>{r.name}</span>)}<small>x: {xLabel} · y: {yLabel}</small></div></>:<Empty title="Curve unavailable" body="This model did not return held-out probabilities for this plot."/>}</div>}
function Table({columns,rows}:{columns:string[];rows:AnyRecord[]}){return <div className="table-wrap"><table><thead><tr>{columns.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{columns.map(c=><td key={c}>{r[c]===null||r[c]===undefined?"—":String(r[c])}</td>)}</tr>)}</tbody></table></div>}
function Confusion({rows,name}:{rows:AnyRecord[];name:string}){const m=rows.find(x=>x.name===name)?.confusion_matrix;if(!m)return <p className="subtle">Confusion matrix is not available for this model.</p>;return <div className="confusion"><span/><span>Predicted 0</span><span>Predicted 1</span><b>Actual 0</b><strong>{m[0][0]}</strong><strong>{m[0][1]}</strong><b>Actual 1</b><strong>{m[1][0]}</strong><strong>{m[1][1]}</strong><small>Counts from the held-out test set.</small></div>}
function MetricBrief({title,text}:{title:string;text:string}){return <article className="metric-brief"><span>✳</span><b>{title}</b><p>{text}</p></article>}
function PredictionCard({row,explanation,mapping}:{row:AnyRecord;explanation?:AnyRecord;mapping?:AnyRecord|null}){const p=row["Calibrated ensemble probability"]??row["Stacked Ensemble probability"];const label=String(row["Predicted class"]);return <section className="prediction-result"><span>MODEL PROBABILITY · RESEARCH ONLY</span><strong>{(p*100).toFixed(1)}%</strong><p>Predicted binary class {label} · dataset label(s): {(mapping?.[label]||[]).join(", ")||"mapping unavailable"}</p><div className="prob-list">{Object.entries(row).filter(([k])=>k.includes("probability")).map(([k,v])=><div key={k}><span>{k}</span><b>{(Number(v)*100).toFixed(1)}%</b></div>)}</div>{explanation?.explanation&&<details className="details" open><summary>SHAP contributions</summary>{explanation.explanation.map((x:AnyRecord)=><div className="importance-row" key={x.feature}><span>{x.feature} = {String(x.value)}</span><div><i style={{width:`${Math.min(100,Math.abs(x.shap_value)*300)}%`}}/></div><b>{x.shap_value>0?"+":""}{x.shap_value.toFixed(4)}</b></div>)}</details>}<p className="subtle">{explanation?.explanation_status||"Explanation unavailable"} · {explanation?.note}</p></section>}










