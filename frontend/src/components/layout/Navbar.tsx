import { Link, useLocation } from 'react-router-dom'
import {
  LayoutDashboard, Upload, Activity, ShieldAlert,
  Bot, Menu, Bell, TrendingUp, Home, Radio,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { useEffect, useState } from 'react'
import { api } from '@/services/api'
import { useLive } from '@/features/live/store'

const navItems = [
  { path: '/',          label: 'Home',     icon: Home },
  { path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/upload',    label: 'Upload',   icon: Upload },
  { path: '/chart',     label: 'Charts',   icon: TrendingUp },
  { path: '/analysis',  label: 'Analysis', icon: Activity },
  { path: '/anomalies', label: 'Anomalies', icon: ShieldAlert },
  { path: '/models',    label: 'Models',   icon: Bot },
  { path: '/live',      label: 'Live Monitor', icon: Radio },
]

interface NavbarProps {
  onMenuClick?: () => void
}

export function Navbar({ onMenuClick }: NavbarProps) {
  const location = useLocation()
  const activeAlerts = useLive().alerts.filter((a) => a.endedAt === null).length
  const [online, setOnline] = useState<boolean | null>(null)

  useEffect(() => {
    const check = () => api.healthCheck().then(() => setOnline(true), () => setOnline(false))
    check()
    const id = window.setInterval(check, 10000)
    return () => window.clearInterval(id)
  }, [])

  return (
    <header className="fixed top-0 left-0 right-0 h-14 bg-background/90 backdrop-blur-md border-b border-border z-40">
      <div className="flex items-center justify-between px-4 h-full max-w-screen-2xl mx-auto">
        {/* Left: hamburger + brand */}
        <div className="flex items-center gap-3">
          <button
            onClick={onMenuClick}
            className="md:hidden p-2 text-muted-foreground hover:text-foreground rounded-md"
            aria-label="Toggle menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          <Link to="/" className="flex items-center gap-2 font-bold text-base tracking-tight">
            <span className="w-7 h-7 rounded-lg bg-blue-600 flex items-center justify-center text-white text-xs font-black">
              TS
            </span>
            <span className="text-foreground">TSAD</span>
          </Link>
        </div>

        {/* Centre: nav links */}
        <nav className="hidden md:flex items-center gap-0.5">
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
                title={item.label}
                aria-label={item.label}
                className={cn(
                  'flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-all',
                  isActive
                    ? 'bg-blue-600 text-white shadow-sm shadow-blue-500/30'
                    : 'text-muted-foreground hover:bg-accent hover:text-foreground',
                )}
              >
                <Icon className="w-3.5 h-3.5" />
                <span className="hidden xl:inline whitespace-nowrap">{item.label}</span>
              </Link>
            )
          })}
        </nav>

        {/* Right: status */}
        <div className="flex items-center gap-2">
          <Button asChild variant="ghost" size="icon" className="relative h-8 w-8">
            <Link to="/live" aria-label={`${activeAlerts} active live alerts`}>
              <Bell className="w-4 h-4" />
              {activeAlerts > 0 && (
                <span className="absolute -top-0.5 -right-0.5 min-w-4 h-4 px-1 rounded-full bg-red-600 text-white text-[10px] leading-4 text-center">
                  {activeAlerts}
                </span>
              )}
            </Link>
          </Button>
          <span
            className={cn(
              'text-[10px] font-medium tracking-wider uppercase px-2 py-0.5 rounded-full border whitespace-nowrap',
              online === false
                ? 'text-red-600 border-red-500/40 bg-red-500/10'
                : online
                  ? 'text-emerald-600 border-emerald-500/40 bg-emerald-500/10'
                  : 'text-muted-foreground border-border',
            )}
          >
            {online === null ? 'Checking' : online ? 'API online' : 'API offline'}
          </span>
        </div>
      </div>
    </header>
  )
}
