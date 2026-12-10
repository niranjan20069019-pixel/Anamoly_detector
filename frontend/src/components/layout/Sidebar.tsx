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
      className={`flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-colors ${
        isActive
          ? 'bg-blue-50 text-blue-700'
          : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900'
      }`}
    >
      <Icon className={`w-5 h-5 ${isActive ? 'text-blue-600' : 'text-gray-400'}`} />
      {label}
    </Link>
  )
}

export function Sidebar() {
  const location = useLocation()
  const [isCollapsed, setIsCollapsed] = useState(false)

  return (
    <aside className="fixed left-0 top-16 bottom-0 w-64 bg-white border-r border-gray-200 transition-all duration-300 md:translate-x-0 z-40">
      <div className="flex items-center justify-between p-4 border-b border-gray-200">
        <span className="font-bold text-lg tracking-tight">
          TSAD
        </span>
        <button
          onClick={() => setIsCollapsed((prev) => !prev)}
          className="md:hidden p-1.5 text-gray-400 hover:text-gray-600"
          aria-label="Toggle sidebar"
        >
          <ChevronLeft className={`w-5 h-5 ${isCollapsed ? 'rotate-180' : ''}`} />
        </button>
      </div>

      <nav className="p-3 space-y-1">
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

      <div className="mt-auto p-4 border-t border-gray-200">
        <div className="text-xs text-gray-500 font-medium mb-3">
          Time Series Anomaly Detector v1.0.0
        </div>
      </div>
    </aside>
  )
}
