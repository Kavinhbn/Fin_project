import { useState } from 'react'
import { api } from '../../api/client'
import { ApiError } from '../../api/types'
import { PRODUCT_NAME, PRODUCT_TAGLINE } from '../../app/context'
import { Button } from '../../ui/Button'

// ─── Real login (AUTH_MODE=password): the app's first impression, so it gets its own
// deliberate visual treatment rather than reusing a generic form layout. The left panel's
// motif reuses the same line language as ComorbidityGraph (thin strokes, brand colour,
// restrained) instead of a stock gradient/hero image. ───

function Motif() {
  return (
    <svg viewBox="0 0 360 360" aria-hidden className="pointer-events-none absolute inset-0 h-full w-full opacity-[.16]">
      <g stroke="#fff" strokeWidth="1" fill="none">
        <circle cx="180" cy="180" r="70" />
        <circle cx="180" cy="180" r="130" />
        <circle cx="180" cy="180" r="170" strokeDasharray="2 6" />
      </g>
      <g stroke="#fff" strokeWidth="1.5" fill="none" strokeLinecap="round">
        <path d="M60 230 L140 150" />
        <path d="M300 230 L220 150" />
        <path d="M60 130 L300 130" strokeDasharray="4 5" />
      </g>
      <g fill="#fff">
        <circle cx="60" cy="230" r="4" />
        <circle cx="140" cy="150" r="4" />
        <circle cx="300" cy="230" r="4" />
        <circle cx="220" cy="150" r="4" />
        <circle cx="60" cy="130" r="3" />
        <circle cx="300" cy="130" r="3" />
      </g>
    </svg>
  )
}

interface LoginScreenProps {
  onLoggedIn: () => void
}

export function LoginScreen({ onLoggedIn }: LoginScreenProps) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | undefined>()
  const [submitting, setSubmitting] = useState(false)

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(undefined)
    setSubmitting(true)
    try {
      await api.login(email, password)
      onLoggedIn()
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Could not sign in. Check your connection and try again.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="grid h-full min-h-screen grid-cols-1 lg:grid-cols-[1.1fr_1fr]">
      <div className="relative hidden flex-col justify-between overflow-hidden bg-gradient-to-br from-[var(--color-brand)] via-[#094158] to-[#062c3c] p-10 text-white lg:flex">
        <Motif />
        <div className="relative z-10">
          <div className="font-display text-[22px] font-bold tracking-tight text-white">{PRODUCT_NAME}</div>
          <div className="mt-1 text-[13px] text-white/80 font-medium">{PRODUCT_TAGLINE}</div>
        </div>
        <div className="relative z-10 max-w-sm text-[13px] leading-relaxed text-white/90">
          Explainable multi-disease risk estimates with SHAP-grounded explanations, a
          comorbidity cascade view and physician-reviewed notes — every generated claim is
          checked against the model&apos;s own output before it is shown.
        </div>
      </div>

      <div className="flex min-h-screen items-center justify-center bg-[var(--color-bg)] p-6">
        <form onSubmit={(e) => void submit(e)} className="w-full max-w-sm rounded-2xl border border-[var(--color-border)] bg-[var(--color-surface)] p-8 shadow-[var(--shadow-lg)]">
          <div className="mb-1 font-display text-[18px] font-bold text-[var(--color-text-primary)] lg:hidden">{PRODUCT_NAME}</div>
          <h1 className="font-display text-[20px] font-bold text-[var(--color-text-primary)]">Sign in</h1>
          <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Use your clinician, viewer or admin account.</p>

          <div className="mt-6 flex flex-col gap-1.5">
            <label htmlFor="login-email" className="eyebrow">Email</label>
            <input
              id="login-email" type="email" autoComplete="username" required value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="h-9 w-full rounded-[var(--radius-md)] border border-[var(--color-border-strong)] bg-[var(--color-surface)] px-3 text-[13px] text-[var(--color-text-primary)] transition-all duration-150 focus:border-[var(--color-brand)] focus:ring-2 focus:ring-[var(--color-brand)]/20 focus:outline-none"
            />
          </div>

          <div className="mt-4 flex flex-col gap-1.5">
            <label htmlFor="login-password" className="eyebrow">Password</label>
            <input
              id="login-password" type="password" autoComplete="current-password" required value={password}
              onChange={(e) => setPassword(e.target.value)}
              aria-invalid={error ? true : undefined}
              aria-describedby={error ? 'login-error' : undefined}
              className="h-9 w-full rounded-[var(--radius-md)] border border-[var(--color-border-strong)] bg-[var(--color-surface)] px-3 text-[13px] text-[var(--color-text-primary)] transition-all duration-150 focus:border-[var(--color-brand)] focus:ring-2 focus:ring-[var(--color-brand)]/20 focus:outline-none"
            />
          </div>

          {error && (
            <p id="login-error" role="alert" className="mt-3 text-[12px] font-medium text-[var(--color-text-primary)]">
              <span aria-hidden className="mr-1 inline-block h-1.5 w-1.5 rounded-full align-middle" style={{ background: 'var(--color-error)' }} />
              {error}
            </p>
          )}

          <Button type="submit" variant="primary" loading={submitting} className="mt-6 w-full">Sign in</Button>

          <p className="mt-6 text-[11px] text-[var(--color-text-secondary)]">
            Assistive decision-support tool. Requires licensed physician sign-off.
          </p>
        </form>
      </div>
    </div>
  )
}
