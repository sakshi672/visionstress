import { useEffect, useMemo, useState } from 'react';

type Metrics = { map50_95: number | null; map50: number | null; precision: number | null; recall: number | null };
type ClassImpact = { baseline: number | null; stressed: number | null; count: number };
type Run = { job_id: number; dataset_id: number; dataset: string; model_id: number; model: string; model_digest: string; cohort: string; stress: string; severity: number; image_count: number; baseline: Metrics; stressed: Metrics; per_class: Record<string, ClassImpact> };

function number(value: number | null | undefined) { return value == null ? 'undefined' : value.toFixed(3); }
function delta(run: Run) { const before = run.baseline.map50_95, after = run.stressed.map50_95; return before == null || after == null ? null : after - before; }

export default function AnalyticsPanel({ projectId, jobs }: { projectId: number | null; jobs: { id: number; status: string }[] }) {
  const [runs, setRuns] = useState<Run[]>([]);
  const [dataset, setDataset] = useState('');
  const [model, setModel] = useState('');
  const [stress, setStress] = useState('');
  const [cohort, setCohort] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => { setDataset(''); setModel(''); setStress(''); setCohort(''); }, [projectId]);

  useEffect(() => {
    if (!projectId) { setRuns([]); return; }
    let current = true;
    setLoading(true);
    fetch(`/api/analytics?project_id=${projectId}`).then(async response => {
      if (!response.ok) throw new Error('Could not load measured analytics');
      return response.json();
    }).then(body => { if (current) { setRuns(body.runs || []); setError(''); } }).catch(cause => { if (current) setError(cause.message); }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [projectId, jobs]);

  const datasets = useMemo(() => [...new Map(runs.map(run => [run.dataset_id, run.dataset])).entries()], [runs]);
  const activeDataset = dataset || String(runs[0]?.dataset_id || '');
  const datasetRuns = runs.filter(run => String(run.dataset_id) === activeDataset);
  const models = [...new Map(datasetRuns.map(run => [run.model_id, run.model])).entries()];
  const activeModel = model || String(datasetRuns[0]?.model_id || '');
  const stresses = [...new Set(datasetRuns.map(run => run.stress))].sort();
  const filtered = datasetRuns.filter(run => String(run.model_id) === activeModel && (!stress || run.stress === stress));
  const latest = filtered[0];
  const worst = filtered.filter(run => delta(run) != null).sort((a, b) => (delta(a) || 0) - (delta(b) || 0))[0];
  const trend = new Map<string, Run>();
  for (const run of filtered) { const key = `${run.stress}:${run.severity}`; if (!trend.has(key)) trend.set(key, run); }
  const conditionNames = [...new Set(filtered.map(run => run.stress))].sort();
  const classRows = latest ? Object.entries(latest.per_class).map(([name, value]) => ({ name, ...value, change: value.baseline == null || value.stressed == null ? null : value.stressed - value.baseline })).sort((a, b) => (a.change ?? 1) - (b.change ?? 1)) : [];
  const comparisonRuns = datasetRuns.filter(run => !stress || run.stress === stress);
  const cohorts = new Map<string, Run[]>();
  for (const run of comparisonRuns) cohorts.set(run.cohort, [...(cohorts.get(run.cohort) || []), run]);
  const comparable = [...cohorts.entries()].filter(([, group]) => new Set(group.map(run => run.model_digest)).size > 1);
  const chosen = comparable.find(([key]) => key === cohort) || comparable[0];
  const uniqueModels = new Map<string, Run>();
  for (const run of chosen?.[1] || []) if (!uniqueModels.has(run.model_digest)) uniqueModels.set(run.model_digest, run);

  return <section id="analytics" className="section"><div className="section-heading"><div><span className="eyebrow">ANALYZE</span><h2>Robustness overview</h2></div></div>
    <div className="panel"><p>These values come from completed evaluation jobs. Filters keep trends within one dataset and model; model comparisons require the same dataset, image IDs, stress, severity, seed, and inference settings.</p>
      <div className="analytics-filters"><div><label htmlFor="analytics-dataset">Dataset</label><select id="analytics-dataset" value={activeDataset} onChange={event => { setDataset(event.target.value); setModel(''); setCohort(''); }}>{datasets.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></div><div><label htmlFor="analytics-model">Model for trends</label><select id="analytics-model" value={activeModel} onChange={event => setModel(event.target.value)}>{models.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></div><div><label htmlFor="analytics-stress">Condition</label><select id="analytics-stress" value={stress} onChange={event => { setStress(event.target.value); setCohort(''); }}><option value="">All conditions</option>{stresses.map(name => <option key={name} value={name}>{name}</option>)}</select></div></div>
      {loading && <p role="status">Loading measured runs…</p>}{error && <p role="alert" className="error-text">{error}</p>}
      {!loading && !runs.length && <p>No completed evaluations yet.</p>}
      {latest && <div className="analytics-summary"><div className="metric"><span>Completed runs in view</span><strong>{filtered.length}</strong></div><div className="metric"><span>Latest stressed mAP@0.5:0.95</span><strong>{number(latest.stressed.map50_95)}</strong><small>Run #{latest.job_id} · {latest.image_count} images</small></div><div className="metric"><span>Largest measured drop</span><strong>{worst ? number(delta(worst)) : 'undefined'}</strong><small>{worst ? `${worst.stress} severity ${worst.severity} · run #${worst.job_id}` : 'No defined comparison'}</small></div></div>}
      {conditionNames.length > 0 && <><h3 className="analytics-title">Metric trends by condition and severity</h3><div className="table-scroll"><table className="data-table"><thead><tr><th>Condition</th>{[1, 2, 3, 4, 5].map(level => <th key={level}>Severity {level}</th>)}</tr></thead><tbody>{conditionNames.map(name => <tr key={name}><th>{name}</th>{[1, 2, 3, 4, 5].map(level => { const run = trend.get(`${name}:${level}`); const value = run?.stressed.map50_95; return <td key={level} style={value == null ? undefined : { background: `linear-gradient(90deg, #1d6b53 ${Math.max(0, Math.min(100, value * 100))}%, #182a3c 0)` }}>{run ? <a href={`#results`} title={`Run #${run.job_id}, ${run.image_count} images`}>{number(value)}</a> : '—'}</td>; })}</tr>)}</tbody></table></div><p className="form-footnote">Cells show the latest completed run for each condition and severity under the selected filters. Hover for run IDs.</p></>}
      <h3 className="analytics-title">Model version comparison</h3>{comparable.length ? <><label htmlFor="comparison-cohort">Matched evaluation</label><select id="comparison-cohort" value={chosen?.[0] || ''} onChange={event => setCohort(event.target.value)}>{comparable.map(([key, group]) => <option key={key} value={key}>{group[0].stress} severity {group[0].severity} · {group[0].image_count} images · cohort {key}</option>)}</select><div className="table-scroll"><table className="data-table"><thead><tr><th>Approved model</th><th>Stressed mAP@0.5:0.95</th><th>Change vs own baseline</th><th>Run</th></tr></thead><tbody>{[...uniqueModels.values()].map(run => <tr key={run.model_digest}><th>{run.model}</th><td>{number(run.stressed.map50_95)}</td><td>{number(delta(run))}</td><td>#{run.job_id}</td></tr>)}</tbody></table></div></> : <p>No matched runs across two model versions yet. Run the same evaluation with another approved model to compare them.</p>}
      <h3 className="analytics-title">Per-class impact {latest ? `· run #${latest.job_id}` : ''}</h3>{classRows.length ? <div className="table-scroll"><table className="data-table"><thead><tr><th>Class</th><th>Examples</th><th>Baseline AP</th><th>Stressed AP</th><th>Change</th></tr></thead><tbody>{classRows.map(row => <tr key={row.name}><th>{row.name}</th><td>{row.count}</td><td>{number(row.baseline)}</td><td>{number(row.stressed)}</td><td>{number(row.change)}</td></tr>)}</tbody></table></div> : <p>Select a completed run to see per-class AP.</p>}
    </div>
  </section>;
}
