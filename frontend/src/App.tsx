import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { AppLayout } from '@/components/layout/AppLayout'
import { LandingPage } from '@/pages/LandingPage'
import { DashboardPage } from '@/pages/DashboardPage'
import { UploadPage } from '@/pages/UploadPage'
import { AnalysisPage } from '@/pages/AnalysisPage'
import { AnomaliesPage } from '@/pages/AnomaliesPage'
import { ModelsPage } from '@/pages/ModelsPage'
import { ChartPage } from '@/pages/ChartPage'
import { LiveMonitorPage } from '@/pages/LiveMonitorPage'

export default function App() {
  return (
    <BrowserRouter>
      <AppLayout>
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/analysis" element={<AnalysisPage />} />
          <Route path="/analysis/:runId" element={<AnalysisPage />} />
          <Route path="/anomalies" element={<AnomaliesPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/chart" element={<ChartPage />} />
          <Route path="/live" element={<LiveMonitorPage />} />
        </Routes>
      </AppLayout>
    </BrowserRouter>
  )
}
