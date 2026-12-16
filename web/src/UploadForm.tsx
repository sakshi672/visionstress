import { useState } from 'react';
import type { FormEvent } from 'react';

export default function UploadForm({ projectId, onUploaded }: { projectId: number | null; onUploaded: () => Promise<void> }) {
  const [name, setName] = useState('Uploaded YOLO dataset');
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  async function upload(event: FormEvent) {
    event.preventDefault(); if (!projectId || !file) return;
    if (file.size > 100 * 1024 * 1024) { setError('ZIP must be 100 MB or smaller'); return; }
    setBusy(true); setError(''); setSuccess('');
    try {
      const response = await fetch(`/api/datasets/upload?project_id=${projectId}&name=${encodeURIComponent(name)}`, { method: 'POST', headers: { 'Content-Type': 'application/zip' }, body: file });
      if (!response.ok) throw new Error((await response.json()).detail || 'Upload failed');
      setSuccess('Dataset validated and registered.'); setFile(null);
      await onUploaded();
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Upload failed'); }
    finally { setBusy(false); }
  }

  return <section id="upload" className="section"><div className="section-heading"><div><span className="eyebrow">INGEST</span><h2>Upload a YOLO dataset</h2></div></div><div className="panel"><p>ZIP layout: classes.json, images/, and matching labels/. The server rejects unsafe paths, links, unexpected files, and oversized or highly compressed archives before registration.</p><form onSubmit={upload} className="upload-form"><div><label htmlFor="upload-name">Dataset name</label><input id="upload-name" value={name} onChange={event => setName(event.target.value)} required/></div><div><label htmlFor="upload-file">YOLO ZIP</label><input id="upload-file" type="file" accept=".zip,application/zip" onChange={event => setFile(event.target.files?.[0] || null)} required/></div><button disabled={busy || !projectId || !file}>{busy ? 'Validating…' : 'Upload and validate'}</button></form>{success && <p role="status" className="success-text">{success}</p>}{error && <p role="alert" className="error-text">{error}</p>}</div></section>;
}
