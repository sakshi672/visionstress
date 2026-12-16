import { afterEach, expect, test, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

test('creates a project and loads its real API-backed workspace', async () => {
  const requests: string[] = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, options?: RequestInit) => {
    requests.push(`${options?.method || 'GET'} ${url}`);
    if (url === '/api/projects' && options?.method === 'POST') return {ok:true,status:201,json:async()=>({id:1,name:'Drone detector',description:''})};
    if (url === '/api/projects') return {ok:true,status:200,json:async()=> requests.some(r=>r==='POST /api/projects') ? [{id:1,name:'Drone detector',description:''}] : []};
    return {ok:true,status:200,json:async()=>[]};
  }));
  render(<App />);
  fireEvent.change(screen.getByLabelText('Create project'), {target:{value:'Drone detector'}});
  fireEvent.click(screen.getByRole('button', {name:'Create'}));
  await waitFor(() => expect(screen.getByRole('option', {name:'Drone detector'})).toBeTruthy());
  expect(requests).toContain('POST /api/projects');
  expect(requests).toContain('GET /api/datasets?project_id=1');
});

test('completes the API-backed create-to-result workflow', async () => {
  let project = false;
  let dataset = false;
  let model = false;
  let job: 'none' | 'queued' | 'completed' = 'none';
  const manifest = { image_count: 1, box_count: 1, classes: ['object'], class_distribution: { object: 1 }, images: [], split: { validation: [1], test: [] } };
  const result = { image_count: 1, warnings: [], failure_examples: [], baseline: { map50_95: 0.5, map50: 0.6, precision: 0.7, recall: 0.8, average_inference_ms: 12 }, stressed: { map50_95: 0.4, map50: 0.5, precision: 0.6, recall: 0.7, average_inference_ms: 13 }, degradation: { map50_95: { absolute: -0.1 }, map50: { absolute: -0.1 }, precision: { absolute: -0.1 }, recall: { absolute: -0.1 } } };
  const spec = { project_id: 1, dataset_id: 1, model_id: 1, stress: 'brightness', severity: 2, seed: 42 };
  const reply = (body: unknown, status = 200) => ({ ok: status < 400, status, json: async () => body });
  vi.stubGlobal('fetch', vi.fn(async (url: string, options?: RequestInit) => {
    if (url === '/api/projects' && options?.method === 'POST') { project = true; return reply({ id: 1, name: 'Detector', description: '' }, 201); }
    if (url === '/api/projects') return reply(project ? [{ id: 1, name: 'Detector', description: '' }] : []);
    if (url === '/api/datasets' && options?.method === 'POST') { dataset = true; return reply({ id: 1, name: 'Tiny', manifest }, 201); }
    if (url === '/api/datasets?project_id=1') return reply(dataset ? [{ id: 1, name: 'Tiny', digest: 'hash', manifest }] : []);
    if (url === '/api/models' && options?.method === 'POST') { model = true; return reply({ id: 1, name: 'yolo11m.pt', classes: ['object'], digest: 'abc123' }, 201); }
    if (url === '/api/models?project_id=1') return reply(model ? [{ id: 1, name: 'yolo11m.pt', classes: ['object'], digest: 'abc123' }] : []);
    if (url === '/api/evaluations' && options?.method === 'POST') { job = 'queued'; return reply({ id: 1, status: 'queued', progress: 0, spec }, 202); }
    if (url === '/api/jobs?project_id=1') return reply(job === 'none' ? [] : [{ id: 1, status: job, progress: job === 'completed' ? 100 : 0, spec }]);
    if (url === '/api/jobs/1') return reply({ id: 1, status: job, progress: job === 'completed' ? 100 : 0, spec, result: job === 'completed' ? result : null });
    if (url === '/api/jobs/1/failures') return reply({ failures: [], clusters: [], visual_method: 'dhash', limited_to_recent_jobs: 200 });
    if (url === '/api/analytics?project_id=1') return reply({ runs: [] });
    if (url === '/api/suites?project_id=1') return reply([]);
    throw new Error(`Unexpected request ${url}`);
  }));
  render(<App />);
  fireEvent.change(screen.getByLabelText('Create project'), { target: { value: 'Detector' } });
  fireEvent.click(screen.getByRole('button', { name: 'Create' }));
  await waitFor(() => expect(screen.getByRole('option', { name: 'Detector' })).toBeTruthy());
  fireEvent.click(screen.getByRole('button', { name: 'Register dataset' }));
  await waitFor(() => expect(screen.getAllByText('Tiny').length).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole('button', { name: 'Register model' }));
  await waitFor(() => expect(screen.getAllByText('yolo11m.pt').length).toBeGreaterThan(0));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Queue evaluation' }).hasAttribute('disabled')).toBe(false));
  fireEvent.click(screen.getByRole('button', { name: 'Queue evaluation' }));
  await waitFor(() => expect(screen.getAllByText('Run #1').length).toBeGreaterThan(0));
  job = 'completed';
  fireEvent.click(screen.getByRole('button', { name: 'Refresh data' }));
  await waitFor(() => expect(screen.getByText('0.400')).toBeTruthy());
  expect((fetch as ReturnType<typeof vi.fn>).mock.calls.some(([url, options]) => url === '/api/evaluations' && options?.method === 'POST')).toBe(true);
});
