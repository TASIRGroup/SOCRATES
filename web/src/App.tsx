import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import MonitorPage from '@/pages/MonitorPage';

// The instrument owns the viewport: each workspace scrolls its own regions, so the
// page itself never travels while a judgment is being timed.
function Layout() {
    return (<div className="h-screen overflow-hidden bg-[color:var(--paper)]">
      <main className="h-full min-w-0 overflow-hidden">
        <Routes>
          <Route path="/monitor" element={<MonitorPage />}/>
          <Route path="*" element={<Navigate to="/monitor" replace/>}/>
        </Routes>
      </main>
    </div>);
}

export default function App() {
    return (<Router>
      <Layout />
    </Router>);
}
