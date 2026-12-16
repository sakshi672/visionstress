import { useState } from 'react';
import type { FormEvent } from 'react';

export default function ModelSettingsForm({ projectId, onRegistered }: { projectId: number | null; onRegistered: () => Promise<void> }) {
  const [checkpoint, setCheckpoint] = useState('yolo11m.pt');
  const [imageSize, setImageSize] = useState(640);
  const [confidence, setConfidence] = useState(0.001);
  const [nmsIou, setNmsIou] = useState(0.7);
  const [maxDetections, setMaxDetections] = useState(300);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  async function register(event: FormEvent) {
    event.preventDefault(); if (!projectId) return;
    setBusy(true); setError(''); setSuccess('');
    try {
      const response = await fetch('/api/models', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project_id: projectId, checkpoint, inference: { image_size: imageSize, confidence, nms_iou: nmsIou, max_detections: maxDetections } }) });
      if (!response.ok) throw new Error((await response.json()).detail || 'Could not register model');
      setSuccess('Model registered with saved inference settings.'); await onRegistered();
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not register model'); }
    finally { setBusy(false); }
  }

  return <section id="model-settings" className="section"><div className="section-heading"><div><span className="eyebrow">CONFIGURE</span><h2>Model inference settings</h2></div></div><div className="panel"><p>Register another approved checkpoint with specific inference settings. Each evaluation saves the model settings in its job, so later registration changes cannot alter a queued run.</p><form onSubmit={register} className="model-settings-form"><div><label htmlFor="advanced-checkpoint">Checkpoint</label><select id="advanced-checkpoint" value={checkpoint} onChange={event => setCheckpoint(event.target.value)}><option>yolo11n.pt</option><option>yolo11s.pt</option><option>yolo11m.pt</option></select></div><div><label htmlFor="image-size">Image size (multiple of 32)</label><input id="image-size" type="number" min="320" max="1280" step="32" value={imageSize} onChange={event => setImageSize(Number(event.target.value))}/></div><div><label htmlFor="model-confidence">Inference confidence</label><input id="model-confidence" type="number" min="0.0001" max="0.25" step="0.0001" value={confidence} onChange={event => setConfidence(Number(event.target.value))}/></div><div><label htmlFor="nms-iou">NMS IoU</label><input id="nms-iou" type="number" min="0.05" max="1" step="0.01" value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))}/></div><div><label htmlFor="max-detections">Maximum detections</label><input id="max-detections" type="number" min="1" max="1000" value={maxDetections} onChange={event => setMaxDetections(Number(event.target.value))}/></div><button disabled={busy || !projectId}>Register configured model</button></form>{success && <p role="status" className="success-text">{success}</p>}{error && <p role="alert" className="error-text">{error}</p>}</div></section>;
}
