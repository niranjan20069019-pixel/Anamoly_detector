import { useState } from 'react'
import { Sidebar } from './Sidebar'
import { Navbar } from './Navbar'

export interface AppLayoutProps {
  children: React.ReactNode
}

export function AppLayout({ children }: AppLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false)

  return (
    <div className="min-h-screen bg-background text-foreground selection:bg-blue-500/30">
      <Navbar onMenuClick={() => setSidebarOpen((prev) => !prev)} />
      <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />
      {/* pt-14 to clear the 56px navbar */}
      <main className="pt-14 p-4 md:p-6 lg:p-8">
        {children}
      </main>
    </div>
  )
}
