import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { AppLayout } from '@/components/layout/AppLayout'
import { DashboardPage } from '@/pages/DashboardPage'
import { UploadPage } from '@/pages/UploadPage'
import { AnalysisPage } from '@/pages/AnalysisPage'
import { AnomaliesPage } from '@/pages/AnomaliesPage'
import { ModelsPage } from '@/pages/ModelsPage'

export default function App() {
  return (
    <BrowserRouter>
      <AppLayout>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/analysis" element={<AnalysisPage />} />
          <Route path="/analysis/:runId" element={<AnalysisPage />} />
          <Route path="/anomalies" element={<AnomaliesPage />} />
          <Route path="/models" element={<ModelsPage />} />
        </Routes>
      </AppLayout>
    </BrowserRouter>
  )
}
