import { Loader2 } from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { cx } from './cx'

// ─── Button ───
type Variant = 'primary' | 'secondary' | 'ghost' | 'danger'
type Size = 'sm' | 'md'

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant
  size?: Size
  loading?: boolean
  icon?: ReactNode
}

const VARIANT: Record<Variant, string> = {
  primary: 'bg-gradient-to-r from-[var(--color-brand)] to-[#0c5c7d] text-white hover:brightness-105 active:scale-[.98] border border-transparent shadow-[0_1px_3px_rgba(11,79,108,0.25)]',
  secondary: 'bg-[var(--color-surface)] text-[var(--color-text-primary)] border border-[var(--color-border-strong)] hover:bg-[var(--color-surface-2)] hover:border-[var(--color-brand)]/40 shadow-[0_1px_2px_rgba(0,0,0,0.03)]',
  ghost: 'bg-transparent text-[var(--color-text-secondary)] border border-transparent hover:bg-[var(--color-bg)] hover:text-[var(--color-text-primary)]',
  danger: 'bg-[var(--color-surface)] text-[var(--color-error)] border border-[var(--color-error)] hover:bg-[var(--color-error-bg)] shadow-[0_1px_2px_rgba(239,68,68,0.06)]',
}
const SIZE: Record<Size, string> = { sm: 'h-8 px-3 text-[12px]', md: 'h-9 px-4 text-[13px]' }

export function Button({ variant = 'secondary', size = 'md', loading = false, icon, children, className, disabled, ...rest }: ButtonProps) {
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      className={cx(
        'inline-flex items-center justify-center gap-2 rounded-[var(--radius-md)] font-semibold select-none cursor-pointer',
        'transition-all duration-150 ease-[var(--ease-out)] active:scale-[.97]',
        'disabled:opacity-50 disabled:pointer-events-none disabled:cursor-not-allowed',
        VARIANT[variant], SIZE[size], className,
      )}
    >
      {loading ? <Loader2 size={14} className="spin" aria-hidden /> : icon}
      {children}
    </button>
  )
}
