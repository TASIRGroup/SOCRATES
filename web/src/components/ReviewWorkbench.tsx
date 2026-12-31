import { useEffect } from 'react';
import { Database, Play } from 'lucide-react';
import { useMonitorStore, type WorkspaceView } from '@/stores/monitorStore';
import RandomInspectionWorkspace from '@/components/RandomInspectionWorkspace';

// The two measurement protocols share one shell. The active view is carried in the URL
// so a session reopens at the workspace it was left in.
const WORKSPACE_VIEWS = [
    { id: 'run', label: 'Interactive review', icon: Play, index: '01' },
    { id: 'random', label: 'Step timing', icon: Database, index: '02' },
] as const;

function TopBar() {
    const wsConnected = useMonitorStore(s => s.wsConnected);
    const activeWorkspaceView = useMonitorStore(s => s.activeWorkspaceView);
    const setActiveWorkspaceView = useMonitorStore(s => s.setActiveWorkspaceView);
    const changeView = (view: WorkspaceView) => {
        setActiveWorkspaceView(view);
        const url = new URL(window.location.href);
        url.searchParams.set('view', view);
        url.searchParams.delete('review');
        window.history.replaceState(null, '', url.toString());
    };
    return <header className="atlas-topbar">
      <div className="atlas-brand">
        <div className="atlas-mark">S</div>
        <div>
          <div className="atlas-wordmark">SOCRATES</div>
          <div className="atlas-kicker">GUI failure localization</div>
        </div>
      </div>
      <nav className="atlas-nav" aria-label="SOCRATES workspace">
        {WORKSPACE_VIEWS.map(view => {
            const Icon = view.icon;
            return <button key={view.id} aria-label={view.label} onClick={() => changeView(view.id)} className={`atlas-nav-link ${activeWorkspaceView === view.id ? 'active' : ''}`}>
              <span className="atlas-nav-index">{view.index}</span>
              <Icon size={15} aria-hidden/>
              {view.label}
            </button>;
        })}
      </nav>
      <div className="atlas-service">
        <span className={`atlas-dot ${wsConnected ? 'is-good' : ''}`}/>
        {wsConnected ? 'Service connected' : 'Service offline'}
      </div>
    </header>;
}

export default function ReviewWorkbench() {
    const activeWorkspaceView = useMonitorStore(s => s.activeWorkspaceView);
    useEffect(() => {
        const sync = () => {
            const view = new URLSearchParams(window.location.search).get('view');
            useMonitorStore.getState().setActiveWorkspaceView(view === 'random' ? 'random' : 'run');
        };
        sync();
        window.addEventListener('popstate', sync);
        let stopped = false;
        const check = async () => {
            try {
                const response = await fetch('/api/health');
                if (!stopped)
                    useMonitorStore.setState({ wsConnected: response.ok });
            }
            catch {
                if (!stopped)
                    useMonitorStore.setState({ wsConnected: false });
            }
        };
        void check();
        const timer = window.setInterval(check, 30000);
        return () => { stopped = true; window.clearInterval(timer); window.removeEventListener('popstate', sync); };
    }, []);
    return <div className="atlas-root h-screen overflow-hidden">
      <div className="atlas-shell">
        <TopBar/>
        <div className="atlas-content">
          {activeWorkspaceView === 'run' && <RandomInspectionWorkspace key="interactive" studyMode="interactive"/>}
          {activeWorkspaceView === 'random' && <RandomInspectionWorkspace key="timing" studyMode="timing"/>}
        </div>
      </div>
    </div>;
}
