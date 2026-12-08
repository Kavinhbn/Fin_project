import { useEffect, useMemo, useState } from 'react'
import { Info, ShieldAlert } from 'lucide-react'
import { api } from '../api/client'
import { ApiError } from '../api/types'
import type { FeatureMode, Me } from '../api/types'
import { AssessScreen } from '../features/assess/AssessScreen'
import { AssessmentsScreen } from '../features/assessments/AssessmentsScreen'
import { AuditScreen } from '../features/audit/AuditScreen'
import { LoginScreen } from '../features/auth/LoginScreen'
import { EvidenceScreen } from '../features/evidence/EvidenceScreen'
import { HelpScreen } from '../features/help/HelpScreen'
import { SettingsScreen } from '../features/settings/SettingsScreen'
import { FeedbackProvider } from '../ui/Feedback'
import { ErrorState } from '../ui/States'
import { TooltipProvider } from '../ui/Tooltip'
import { AppContext, PRODUCT_NAME } from './context'
import type { AppState, Screen } from './context'
import { Sidebar } from './Sidebar'

// A dedicated branded splash for the one moment every viewer sees first - the auth check -
// rather than a generic grey-bar skeleton reused from list-loading states.
function BootSplash() {
  return (
    <div className="flex h-full min-h-screen flex-col items-center justify-center gap-4 bg-[var(--color-bg)]">
      <div className="font-display flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-[var(--color-brand)] to-[#083A50] text-[22px] font-bold text-white shadow-[0_4px_16px_rgba(11,79,108,0.3)] ring-1 ring-white/10">T</div>
      <div className="font-display text-[19px] font-bold tracking-tight text-[var(--color-brand)]">{PRODUCT_NAME}</div>
      <div className="h-1.5 w-44 overflow-hidden rounded-full bg-[var(--color-border)] shadow-inner">
        <div className="h-full w-1/3 rounded-full bg-gradient-to-r from-[var(--color-brand)] to-[#0ea5e9]" style={{ animation: 'boot-sweep 1.1s var(--ease-out) infinite' }} />
      </div>
    </div>
  )
}

// ─── App shell ───
export function App() {
  const [me, setMe] = useState<Me | undefined>()
  const [authMode, setAuthMode] = useState<'dev' | 'iap' | 'password' | 'mock'>('mock')
  const [disclaimer, setDisclaimer] = useState('')
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | undefined>()
  const [needsLogin, setNeedsLogin] = useState(false)
  const [mode, setMode] = useState<FeatureMode>('strict')
  const [screen, setScreen] = useState<Screen>('assess')
  const [openId, setOpenId] = useState<string | null>(null)

  const finishBoot = (m: Me, d: string, n: string | null, authModeNow: typeof authMode) => {
    setMe(m); setDisclaimer(d); setNotice(n); setAuthMode(authModeNow); setNeedsLogin(false)
  }

  const boot = () => {
    setError(undefined)
    api.authConfig()
      .then((auth) => {
        setAuthMode(auth.mode)
        return Promise.all([api.me(), api.disclaimer(), api.notice()])
          .then(([m, d, n]) => finishBoot(m, d, n, auth.mode))
          .catch((e: unknown) => {
            if (auth.mode === 'password' && e instanceof ApiError && e.status === 401) {
              setNeedsLogin(true)
              return
            }
            throw e
          })
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : 'Could not reach the service'))
  }
  useEffect(boot, [])

  const state = useMemo<AppState | undefined>(() => {
    if (!me) return undefined
    return {
      me, setMe, mode, setMode, disclaimer, isMock: api.isMock, authMode, screen,
      go: (s) => { setScreen(s); if (s !== 'assessments') setOpenId(null) },
      openId, openAssessment: (id) => { setOpenId(id); if (id) setScreen('assessments') },
      canWrite: me.role !== 'viewer',
    }
  }, [me, mode, disclaimer, authMode, screen, openId])

  if (error) return <div className="flex h-full items-center justify-center"><ErrorState message={error} onRetry={boot} /></div>
  if (needsLogin) {
    return (
      <LoginScreen onLoggedIn={() => {
        setNeedsLogin(false)
        boot()
      }} />
    )
  }
  if (!state) return <BootSplash />

  return (
    <AppContext.Provider value={state}>
      <TooltipProvider>
        <FeedbackProvider>
          <div className="flex h-full overflow-hidden">
            <Sidebar />
            <main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
              {(state.isMock || notice) && (
                <div
                  title={state.isMock ? 'Demo data: risks come from a placeholder heuristic and all evidence figures are placeholders. They are not model results.' : (notice ?? undefined)}
                  className="flex items-center gap-2 truncate border-b border-[var(--color-border)] bg-[var(--color-muted-bg)] px-3 py-1 text-[10px] text-[var(--color-text-secondary)] sm:whitespace-normal sm:px-6 sm:py-1.5 sm:text-[11px]"
                >
                  <Info size={13} className="shrink-0 text-[var(--color-text-secondary)]" aria-hidden />
                  <span className="min-w-0">
                    {state.isMock
                      ? 'Demo data: risks come from a placeholder heuristic and all evidence figures are placeholders. They are not model results.'
                      : notice}
                  </span>
                </div>
              )}
              <div role="note" className="flex items-center gap-2 border-b border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1 text-[10px] font-medium text-[var(--color-text-primary)] sm:px-6 sm:py-1.5 sm:text-[11px]">
                <ShieldAlert size={13} className="shrink-0 text-[var(--color-brand)]" aria-hidden />
                <span>{state.disclaimer}</span>
              </div>
              <div className="flex min-h-0 flex-1 flex-col">
                {state.screen === 'assess' && <AssessScreen />}
                {state.screen === 'assessments' && <AssessmentsScreen />}
                {state.screen === 'evidence' && <EvidenceScreen />}
                {state.screen === 'audit' && <AuditScreen />}
                {state.screen === 'settings' && <SettingsScreen />}
                {state.screen === 'help' && <HelpScreen />}
              </div>
            </main>
          </div>
        </FeedbackProvider>
      </TooltipProvider>
    </AppContext.Provider>
  )
}
