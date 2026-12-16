import { useEffect, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';

type Session = { required: boolean; authenticated: boolean };

export default function AuthGate({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [token, setToken] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function loadSession() {
    setError('');
    try {
      const response = await fetch('/api/session');
      if (!response.ok) throw new Error('Cannot reach the API');
      setSession(await response.json());
    } catch { setError('Cannot reach the API'); }
  }
  useEffect(() => {
    void loadSession();
  }, []);

  async function login(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('');
    try {
      const response = await fetch('/api/session', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token }) });
      if (!response.ok) throw new Error('Invalid access token');
      setToken(''); setSession(await response.json());
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Login failed'); }
    finally { setBusy(false); }
  }

  async function logout() {
    await fetch('/api/session', { method: 'DELETE' });
    setSession({ required: true, authenticated: false });
  }

  if (!session) return <div className="auth-screen" role="status">{error || 'Connecting to VisionStress…'}{error && <button onClick={loadSession}>Retry connection</button>}</div>;
  if (session.required && !session.authenticated) return <div className="auth-screen"><form className="panel auth-card" onSubmit={login}><span className="brand-mark">V</span><h1>VisionStress access</h1><p>Enter the access token configured for this workspace.</p><label htmlFor="access-token">Access token</label><input id="access-token" type="password" value={token} onChange={event => setToken(event.target.value)} autoComplete="current-password" required/><button disabled={busy}>Sign in</button>{error && <p role="alert" className="error-text">{error}</p>}</form></div>;
  return <>{children}{session.required && <button className="sign-out secondary" onClick={logout}>Sign out</button>}</>;
}
