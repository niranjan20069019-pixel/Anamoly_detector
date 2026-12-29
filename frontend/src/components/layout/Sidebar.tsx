import { Link, useLocation } from 'react-router-dom'
import {
  LayoutDashboard, Upload, Activity, ShieldAlert,
  Bot, X, TrendingUp, Home, Radio,
} from 'lucide-react'
import { cn } from '@/lib/utils'

const navItems = [
  { path: '/',          label: 'Home',      icon: Home },
  { path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/upload',    label: 'Upload Dataset', icon: Upload },
  { path: '/chart',     label: 'Charts',    icon: TrendingUp },
  { path: '/analysis',  label: 'Analysis',  icon: Activity },
  { path: '/anomalies', label: 'Anomalies', icon: ShieldAlert },
  { path: '/models',    label: 'Models',    icon: Bot },
  { path: '/live',      label: 'Live Monitor', icon: Radio },
]

interface SidebarProps {
  isOpen: boolean
  onClose: () => void
}

export function Sidebar({ isOpen, onClose }: SidebarProps) {
  const location = useLocation()
  if (!isOpen) return null

  return (
    <>
      <div
        className="fixed inset-0 z-40 bg-black/60 md:hidden"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside className="fixed left-0 top-0 bottom-0 z-50 w-64 flex flex-col bg-sidebar border-r border-border">
        <div className="flex items-center justify-between px-4 h-14 border-b border-border">
          <Link to="/" className="flex items-center gap-2 font-bold text-sm" onClick={onClose}>
            <span className="w-6 h-6 rounded-md bg-electric flex items-center justify-center text-white text-[10px] font-black">TS</span>
            <span className="text-foreground">TSAD</span>
          </Link>
          <button onClick={onClose} className="p-1.5 text-muted-foreground hover:text-foreground rounded-md hover:bg-secondary" aria-label="Close">
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-0.5 overflow-y-auto">
          {navItems.map((item) => {
            const Icon = item.icon
            const isActive =
              item.path === '/'
                ? location.pathname === '/'
                : location.pathname.startsWith(item.path)
            return (
              <Link
                key={item.path}
                to={item.path}
                onClick={onClose}
                className={cn(
                  'flex items-center gap-3 px-3 py-2.5 rounded-sm text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-electric text-primary-foreground'
                    : 'text-muted-foreground hover:bg-secondary hover:text-foreground',
                )}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {item.label}
              </Link>
            )
          })}
        </nav>

        <div className="p-4 border-t border-border">
          <p className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wider">
            Time Series Anomaly Detector
          </p>
          <p className="text-xs text-muted-foreground mt-0.5">v2.0.0 · 6 models</p>
        </div>
      </aside>
    </>
  )
}
