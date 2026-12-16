import { useEffect, useState } from 'react';
import type { FormEvent } from 'react';

type Project = { id: number; name: string; description: string };

export default function ProjectManager({ project, onChanged, onDeleted }: { project: Project | undefined; onChanged: () => Promise<void>; onDeleted: () => Promise<void> }) {
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => { setName(project?.name || ''); setDescription(project?.description || ''); setError(''); }, [project?.id, project?.name, project?.description]);

  async function update(event: FormEvent) {
    event.preventDefault(); if (!project) return;
    setBusy(true); setError('');
    try {
      const response = await fetch(`/api/projects/${project.id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name, description }) });
      if (!response.ok) throw new Error((await response.json()).detail || 'Could not update project');
      await onChanged();
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not update project'); }
    finally { setBusy(false); }
  }

  async function remove() {
    if (!project || !window.confirm(`Delete project "${project.name}"? This only succeeds when it has no jobs.`)) return;
    setBusy(true); setError('');
    try {
      const response = await fetch(`/api/projects/${project.id}`, { method: 'DELETE' });
      if (!response.ok) throw new Error((await response.json()).detail || 'Could not delete project');
      await onDeleted();
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not delete project'); }
    finally { setBusy(false); }
  }

  return <section id="project-settings" className="section"><div className="section-heading"><div><span className="eyebrow">MANAGE</span><h2>Project settings</h2></div></div><div className="panel"><p>Edit the selected project's name and description. Projects with evaluation jobs are retained to preserve their evidence. Deleting an empty project removes its registrations; local dataset files remain on disk.</p>{project ? <form onSubmit={update} className="project-settings-form"><div><label htmlFor="edit-project-name">Project name</label><input id="edit-project-name" value={name} onChange={event => setName(event.target.value)} required maxLength={120}/></div><div><label htmlFor="edit-project-description">Description</label><input id="edit-project-description" value={description} onChange={event => setDescription(event.target.value)} maxLength={2000}/></div><button disabled={busy}>Save changes</button><button type="button" className="danger-button" onClick={remove} disabled={busy}>Delete project</button></form> : <p>Create a project first.</p>}{error && <p role="alert" className="error-text">{error}</p>}</div></section>;
}
