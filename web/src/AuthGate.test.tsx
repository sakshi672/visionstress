import { afterEach, expect, test, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import AuthGate from './AuthGate';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

test('signs into a token-protected workspace and signs out', async () => {
  let submitted = '';
  vi.stubGlobal('fetch', vi.fn(async (_url: string, options?: RequestInit) => {
    if (options?.method === 'POST') {
      submitted = JSON.parse(String(options.body)).token;
      return { ok: true, json: async () => ({ required: true, authenticated: true }) };
    }
    if (options?.method === 'DELETE') return { ok: true, json: async () => ({ required: true, authenticated: false }) };
    return { ok: true, json: async () => ({ required: true, authenticated: false }) };
  }));
  render(<AuthGate><p>Workspace ready</p></AuthGate>);
  fireEvent.change(await screen.findByLabelText('Access token'), { target: { value: 'example-secret' } });
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }));
  await screen.findByText('Workspace ready');
  expect(submitted).toBe('example-secret');
  fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
  await waitFor(() => expect(screen.getByLabelText('Access token')).toBeTruthy());
});
