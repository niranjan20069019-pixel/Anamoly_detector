import { useState } from 'react'
import { useLocation } from 'react-router-dom'
import { cn } from '@/lib/utils'
import { Sidebar } from './Sidebar'
import { Navbar } from './Navbar'

export interface AppLayoutProps {
  children: React.ReactNode
}

export function AppLayout({ children }: AppLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false)

  // The Live Monitor is the only dark page; the rest of the app is unchanged.
  const isLive = useLocation().pathname.startsWith('/live')

  return (
    <div className={cn('min-h-screen bg-background text-foreground selection:bg-blue-500/30', isLive && 'dark live-theme')}>
      <Navbar onMenuClick={() => setSidebarOpen((prev) => !prev)} />
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      {/* top padding clears the 56px navbar at every breakpoint */}
      <main className="p-4 pt-[72px] md:p-6 md:pt-20 lg:p-8 lg:pt-[88px]">
        {children}
      </main>
    </div>
  )
}
