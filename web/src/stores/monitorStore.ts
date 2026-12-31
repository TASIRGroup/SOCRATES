import { create } from 'zustand';

export type WorkspaceView = 'run' | 'random';

type MonitorState = {
    wsConnected: boolean;
    activeWorkspaceView: WorkspaceView;
    setActiveWorkspaceView: (view: WorkspaceView) => void;
};

// Which measurement protocol is on screen, and whether the review service is reachable.
export const useMonitorStore = create<MonitorState>(set => ({
    wsConnected: false,
    activeWorkspaceView: 'run',
    setActiveWorkspaceView: view => set({ activeWorkspaceView: view }),
}));
