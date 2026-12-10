import { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import {
  LayoutDashboard,
  Upload,
  Activity,
  ShieldAlert,
  Bot,
  ChevronLeft,
} from 'lucide-react'

const navItems = [
  { path: '/', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/upload', label: 'Upload Dataset', icon: Upload },
  { path: '/analysis', label: 'Analysis', icon: Activity },
  { path: '/anomalies', label: 'Anomalies', icon: ShieldAlert },
  { path: '/models', label: 'Models', icon: Bot },
]

interface NavItemProps {
  path: string
  label: string
  icon: React.ElementType
  isActive: boolean
}

function NavItem({ path, label, icon: Icon, isActive }: NavItemProps) {
  return (
    <Link
      to={path}
      className={`
        flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-all
        ${isActive ? 'bg-blue-600/10 text-blue-600 border-r-2 border-blue-600' : 'text-muted-foreground hover:bg-accent hover:text-foreground'}
      `}
    >
      <Icon className={cnIcon(isActive ? 'text-blue-600' : 'text-gray-400', 'w-5 h-5')} />
      {label}
    </Link>
  )
}

function cnIcon(...classes: (string | undefined | null | boolean)[]) {
  return classes.filter(Boolean).join(' ')
}

export function Sidebar() {
  const location = useLocation()
  const [isCollapsed, setIsCollapsed] = useState(false)

  return (
    <aside
      className={`
        fixed left-0 top-16 bottom-0 z-40 flex flex-col transition-all duration-300
        border-r border-border bg-background/50 backdrop-blur-md
        ${isCollapsed ? 'w-16 md:translate-x-0' : 'w-64 md:translate-x-0'}
      `}
    >
      <div className="flex items-center justify-between p-4 border-b border-border">
        <span className="font-bold text-lg tracking-tight text-blue-600">
          {isCollapsed ? 'T' : 'TSAD'}
        </span>
        <button
          onClick={() => setIsCollapsed((prev) => !prev)}
          className="md:hidden p-1.5 text-muted-foreground hover:text-foreground"
          aria-label="Toggle sidebar"
        >
          <ChevronLeft className={`w-5 h-5 ${isCollapsed ? 'rotate-180' : ''}`} />
        </button>
      </div>

      {!isCollapsed && (
        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {navItems.map((item) => {
            const Icon = item.icon
            return (
              <NavItem
                key={item.path}
                path={item.path}
                label={item.label}
                icon={Icon}
                isActive={location.pathname === item.path}
              />
            )
          })}
        </nav>
      )}

      <div className="p-4 border-t border-border">
        <div className="text-[10px] font-medium text-muted-foreground tracking-wider uppercase mb-3">
          Time Series Anomaly Detector
        </div>
        <div className="text-xs text-muted-foreground">v1.0.0</div>
      </div>
    </aside>
  )
}
