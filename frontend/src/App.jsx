import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import ChatPanel from './components/ChatPanel';
import SummaryPanel from './components/SummaryPanel';
import RagPanel from './components/RagPanel';
import { healthAPI } from './services/api';

function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [folders, setFolders] = useState([]);
  const [activeFolder, setActiveFolder] = useState(null);
  const [backendStatus, setBackendStatus] = useState('loading');

  useEffect(() => {
    checkBackend();
  }, []);

  const checkBackend = async () => {
    try {
      const result = await healthAPI.checkStatus();
      setBackendStatus(result.status === 'running' ? 'online' : 'offline');
    } catch {
      setBackendStatus('offline');
    }
  };

  const handleTabChange = (tabId) => {
    setActiveTab(tabId);
  };

  const handleFolderSelect = (folder) => {
    setActiveFolder(folder);
  };

  const renderPanel = () => {
    switch (activeTab) {
      case 'chat':
        return <ChatPanel />;
      case 'summary':
        return <SummaryPanel />;
      case 'rag':
        return <RagPanel />;
      default:
        return <ChatPanel />;
    }
  };

  return (
    <div className="h-screen flex overflow-hidden">
      {/* Sidebar */}
      <Sidebar
        activeTab={activeTab}
        onTabChange={handleTabChange}
        folders={folders}
        onFoldersChange={setFolders}
        activeFolder={activeFolder}
        onFolderSelect={handleFolderSelect}
      />

      {/* Main Content */}
      <div className="flex-1 flex flex-col overflow-hidden">
        {/* Status Bar */}
        <div className="h-10 bg-white/5 border-b border-white/10 flex items-center justify-between px-4">
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <div className={`w-2 h-2 rounded-full ${backendStatus === 'online' ? 'bg-green-400' : backendStatus === 'loading' ? 'bg-yellow-400 animate-pulse' : 'bg-red-400'}`} />
              <span className="text-white/60 text-sm">
                {backendStatus === 'online' ? '后端服务在线' : backendStatus === 'loading' ? '连接中...' : '后端服务离线'}
              </span>
            </div>
            {backendStatus === 'offline' && (
              <button
                onClick={checkBackend}
                className="text-primary-400 text-sm hover:text-primary-300"
              >
                重新连接
              </button>
            )}
          </div>
          <div className="text-white/40 text-sm">
            SciTruth Agent v1.0
          </div>
        </div>

        {/* Panel */}
        <div className="flex-1 overflow-hidden">
          {renderPanel()}
        </div>
      </div>
    </div>
  );
}

export default App;
