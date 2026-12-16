import { useEffect, useState } from 'react';

type Failure = { image_id: number; score: number; cluster_id: number; cluster_size: number; repeatability: { failure_runs: number; evaluated_runs: number; fraction: number | null; conditions: string[] }; baseline: { false_negatives: number; false_positives: number; localization_failures: number }; stressed: { false_negatives: number; false_positives: number; localization_failures: number }; original_artifact?: string; stressed_artifact?: string };
type Explorer = { failures: Failure[]; clusters: { id: number; image_ids: number[]; size: number }[]; visual_method: string; limited_to_recent_jobs: number };
type Job = { id: number; status: string; spec: { dataset_id: number } };

export default function FailureExplorer({ job }: { job: Job | null }) {
  const [data, setData] = useState<Explorer | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [cluster, setCluster] = useState('');
  const [repeatableOnly, setRepeatableOnly] = useState(false);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  useEffect(() => {
    setData(null); setSelectedId(null); setCluster('');
    if (!job || job.status !== 'completed') return;
    let current = true; setLoading(true);
    fetch(`/api/jobs/${job.id}/failures`).then(async response => {
      if (!response.ok) throw new Error((await response.json()).detail || 'Could not load failure evidence');
      return response.json();
    }).then(value => { if (current) { setData(value); setError(''); } }).catch(cause => { if (current) setError(cause.message); }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [job?.id, job?.status]);
  const shown = (data?.failures || []).filter(item => (!cluster || String(item.cluster_id) === cluster) && (!repeatableOnly || (item.repeatability.fraction || 0) >= 0.5));
  const selected = shown.find(item => item.image_id === selectedId) || shown[0];

  return <section id="explorer" className="section"><div className="section-heading"><div><span className="eyebrow">INSPECT</span><h2>Failure explorer</h2></div></div><div className="panel"><p>Select a completed run in Results. Repeatability counts how often an image produced a new failure across up to 200 recent completed jobs on the same dataset. Clusters group visually similar original images using a 64-bit difference hash.</p>
    {!job && <p>Select an evaluation job to explore its cases.</p>}{job && job.status !== 'completed' && <p>This job must complete before failure analysis is available.</p>}{loading && <p role="status">Loading failure evidence…</p>}{error && <p role="alert" className="error-text">{error}</p>}
    {data && <><div className="analytics-filters"><div><label htmlFor="failure-cluster">Visual cluster</label><select id="failure-cluster" value={cluster} onChange={event => setCluster(event.target.value)}><option value="">All clusters</option>{data.clusters.map(item => <option value={item.id} key={item.id}>Cluster {item.id} · {item.size} image{item.size === 1 ? '' : 's'}</option>)}</select></div><label className="filter-checkbox"><input type="checkbox" checked={repeatableOnly} onChange={event => setRepeatableOnly(event.target.checked)}/> Seen in at least half of evaluated runs</label></div>
      {data.failures.length === 0 ? <p>No new failures were ranked in this run.</p> : <div className="explorer-layout"><div className="explorer-list">{shown.map(item => <button key={item.image_id} className={selected?.image_id === item.image_id ? 'job active' : 'job'} onClick={() => setSelectedId(item.image_id)}><span><strong>Image {item.image_id}</strong><small>Impact {item.score} · cluster {item.cluster_id}</small></span><span>{item.repeatability.failure_runs}/{item.repeatability.evaluated_runs} runs</span></button>)}{!shown.length && <p>No cases match these filters.</p>}</div><div className="explorer-detail">{selected && <><h3>Image {selected.image_id}</h3><p>New misses: {Math.max(0, selected.stressed.false_negatives - selected.baseline.false_negatives)} · new false detections: {Math.max(0, selected.stressed.false_positives - selected.baseline.false_positives)} · new localization failures: {Math.max(0, selected.stressed.localization_failures - selected.baseline.localization_failures)}</p><p>Repeated in {selected.repeatability.failure_runs} of {selected.repeatability.evaluated_runs} evaluated runs. Conditions: {selected.repeatability.conditions.join(', ') || 'none'}.</p><div className="image-pair"><div><span>Original</span><img src={selected.original_artifact ? `/api/jobs/${job?.id}/artifacts/${selected.original_artifact}` : `/api/datasets/${job?.spec.dataset_id}/samples/${selected.image_id}`} alt={`Original image ${selected.image_id}`}/></div>{selected.stressed_artifact && <div><span>Stressed</span><img src={`/api/jobs/${job?.id}/artifacts/${selected.stressed_artifact}`} alt={`Stressed image ${selected.image_id} with predictions`}/></div>}</div>{!selected.stressed_artifact && <p>Annotated comparison is unavailable for this older run; inspect its saved prediction and transform artifacts.</p>}<a href={`/api/jobs/${job?.id}/artifacts/transform_parameters.json`} target="_blank" rel="noreferrer">View exact transform parameters</a></>}</div></div>}
      <p className="form-footnote">Visual clusters indicate similar image appearance, not a proven shared failure cause. Analysis uses the most recent {data.limited_to_recent_jobs} completed jobs.</p></>}
  </div></section>;
}
