import { Link, useLocation } from 'react-router-dom'
import {
  LayoutDashboard, Upload, Activity, ShieldAlert,
  Bot, Menu, Bell, TrendingUp, Home,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

const navItems = [
  { path: '/',          label: 'Home',     icon: Home },
  { path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/upload',    label: 'Upload',   icon: Upload },
  { path: '/chart',     label: 'Charts',   icon: TrendingUp },
  { path: '/analysis',  label: 'Analysis', icon: Activity },
  { path: '/anomalies', label: 'Anomalies', icon: ShieldAlert },
  { path: '/models',    label: 'Models',   icon: Bot },
]

interface NavbarProps {
  onMenuClick?: () => void
}

export function Navbar({ onMenuClick }: NavbarProps) {
  const location = useLocation()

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
                className={cn(
                  'flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-all',
                  isActive
                    ? 'bg-blue-600 text-white shadow-sm shadow-blue-500/30'
                    : 'text-muted-foreground hover:bg-accent hover:text-foreground',
                )}
              >
                <Icon className="w-3.5 h-3.5" />
                {item.label}
              </Link>
            )
          })}
        </nav>

        {/* Right: status */}
        <div className="flex items-center gap-2">
          <Button variant="ghost" size="icon" className="hidden md:flex h-8 w-8">
            <Bell className="w-4 h-4" />
          </Button>
          <span className="text-[10px] font-medium text-emerald-600 tracking-wider uppercase px-2 py-0.5 rounded-full bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800">
            Online
          </span>
        </div>
      </div>
    </header>
  )
}
