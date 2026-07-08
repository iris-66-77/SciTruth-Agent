import { useState, useEffect } from 'react';
import { FolderPlus, Folder, FileText, Search, BookOpen, Settings, ChevronDown, ChevronRight, Trash2, Edit2, Download } from 'lucide-react';
import { folderAPI } from '../services/api';
const Sidebar = ({ activeTab, onTabChange, folders, onFoldersChange, activeFolder, onFolderSelect }) => {
 const [showFolderMenu, setShowFolderMenu] = useState(null);
 const [newFolderName, setNewFolderName] = useState('');
 const [showNewFolderInput, setShowNewFolderInput] = useState(false);
 const [renamingFolder, setRenamingFolder] = useState(null);
 const [renameValue, setRenameValue] = useState('');
 useEffect(() => {
 loadFolders();
 }, []);
 const loadFolders = async () => {
 try {
 const result = await folderAPI.getAllFolders();
 onFoldersChange(result.folders || []);
 }
 catch (error) {
 console.error('Failed to load folders:', error);
 }
 };
 const handleCreateFolder = async () => {
 if (!newFolderName.trim())
 return;
 try {
 await folderAPI.createFolder(newFolderName.trim());
 setNewFolderName('');
 setShowNewFolderInput(false);
 loadFolders();
 }
 catch (error) {
 alert('创建文件夹失败: ' + error.response?.data?.detail || error.message);
 }
 };
 const handleRenameFolder = async (folderId, name) => {
 if (!name.trim())
 return;
 try {
 await folderAPI.updateFolder(folderId, name.trim());
 setRenamingFolder(null);
 setRenameValue('');
 loadFolders();
 }
 catch (error) {
 alert('重命名失败: ' + error.response?.data?.detail || error.message);
 }
 };
 const handleDeleteFolder = async (folderId) => {
 if (!confirm('确定要删除此文件夹吗？其中的会话将移至"未分类"。'))
 return;
 try {
 await folderAPI.deleteFolder(folderId);
 loadFolders();
 }
 catch (error) {
 alert('删除失败: ' + error.response?.data?.detail || error.message);
 }
 };
 const tabs = [
 { id: 'chat', label: '事实核查', icon: Search },
 { id: 'summary', label: '论文总结', icon: FileText },
 { id: 'rag', label: '文档问答', icon: BookOpen },
 ];
 return (<div className="w-72 bg-white/5 backdrop-blur-lg border-r border-white/10 flex flex-col h-full">
 {/* Logo */}
 <div className="p-6 border-b border-white/10">
 <div className="flex items-center gap-3">
 <div className="w-10 h-10 bg-gradient-to-br from-primary-500 to-accent-500 rounded-xl flex items-center justify-center">
 <Search className="w-5 h-5 text-white"/>
 </div>
 <div>
 <h1 className="text-xl font-bold text-white">SciTruth</h1>
 <p className="text-xs text-white/50">学术事实核查</p>
 </div>
 </div>
 </div>

 {/* Navigation Tabs */}
 <div className="p-4 space-y-2">
 {tabs.map((tab) => {
 const Icon = tab.icon;
 return (<button key={tab.id} onClick={() => onTabChange(tab.id)} className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-300 ${activeTab === tab.id
 ? 'bg-gradient-to-r from-primary-500/20 to-accent-500/20 text-white border border-primary-500/30'
 : 'text-white/70 hover:text-white hover:bg-white/5'}`}>
 <Icon className="w-5 h-5"/>
 <span className="font-medium">{tab.label}</span>
 </button>);
 })}
 </div>

 {/* Folders Section */}
 <div className="flex-1 flex flex-col">
 <div className="p-4 pb-2">
 <div className="flex items-center justify-between">
 <h2 className="text-sm font-semibold text-white/70">文件夹</h2>
 <button onClick={() => setShowNewFolderInput(true)} className="p-1.5 rounded-lg hover:bg-white/10 transition-colors">
 <FolderPlus className="w-4 h-4 text-white/70 hover:text-white"/>
 </button>
 </div>
 </div>

 {/* New Folder Input */}
 {showNewFolderInput && (<div className="px-4 pb-2 animate-fadeIn">
 <div className="flex gap-2">
 <input type="text" value={newFolderName} onChange={(e) => setNewFolderName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && handleCreateFolder()} placeholder="文件夹名称" className="flex-1 px-3 py-2 bg-white/5 border border-white/20 rounded-lg text-white text-sm placeholder-white/50 focus:outline-none focus:border-primary-500" autoFocus/>
 <button onClick={() => {
 handleCreateFolder();
 }} className="px-3 py-2 bg-primary-500 text-white rounded-lg hover:bg-primary-600 transition-colors">
 <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
 <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 6v6m0 0v6m0-6h6m-6 0H6"/>
 </svg>
 </button>
 <button onClick={() => setShowNewFolderInput(false)} className="px-3 py-2 bg-white/10 text-white rounded-lg hover:bg-white/20 transition-colors">
 <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
 <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12"/>
 </svg>
 </button>
 </div>
 </div>)}

 {/* Folders List */}
 <div className="flex-1 overflow-y-auto px-4 pb-4 space-y-1">
 {folders.map((folder) => (<div key={folder.id} className="relative">
 {renamingFolder === folder.id ? (<div className="flex items-center gap-2 px-3 py-2 bg-white/10 rounded-lg">
 <Folder className="w-4 h-4 text-primary-400 flex-shrink-0"/>
 <input type="text" value={renameValue || folder.name} onChange={(e) => setRenameValue(e.target.value)} onKeyDown={(e) => {
 if (e.key === 'Enter') {
 handleRenameFolder(folder.id, renameValue || folder.name);
 }
 else if (e.key === 'Escape') {
 setRenamingFolder(null);
 setRenameValue('');
 }
 }} className="flex-1 bg-transparent text-white text-sm focus:outline-none" autoFocus/>
 </div>) : (<div className="flex items-center justify-between px-3 py-2 rounded-lg cursor-pointer transition-all duration-200 hover:bg-white/5" onClick={() => onFolderSelect(folder)}>
 <div className="flex items-center gap-2">
 <ChevronRight className="w-3 h-3 text-white/40"/>
 <Folder className={`w-4 h-4 flex-shrink-0 ${folder.name === '未分类' ? 'text-white/40' : 'text-primary-400'}`}/>
 <span className={`text-sm ${folder.name === '未分类' ? 'text-white/50' : 'text-white/80'}`}>
 {folder.name}
 </span>
 {folder.session_count > 0 && (<span className="ml-auto text-xs text-white/40">
 {folder.session_count}
 </span>)}
 </div>

 {/* Folder Actions */}
 <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
 <button onClick={(e) => {
 e.stopPropagation();
 setRenamingFolder(folder.id);
 }} className="p-1 rounded hover:bg-white/10" disabled={folder.name === '未分类'}>
 <Edit2 className="w-3.5 h-3.5 text-white/50 hover:text-white"/>
 </button>
 <button onClick={(e) => {
 e.stopPropagation();
 setShowFolderMenu(showFolderMenu === folder.id ? null : folder.id);
 }} className="p-1 rounded hover:bg-white/10" disabled={folder.name === '未分类'}>
 <ChevronDown className="w-3.5 h-3.5 text-white/50 hover:text-white"/>
 </button>
 </div>

 {/* Dropdown Menu */}
 {showFolderMenu === folder.id && (<div className="absolute right-0 top-full mt-1 w-36 bg-white/10 backdrop-blur-lg rounded-lg border border-white/10 shadow-xl py-1 z-10">
 <button onClick={() => {
 handleDeleteFolder(folder.id);
 setShowFolderMenu(null);
 }} className="w-full flex items-center gap-2 px-3 py-2 text-sm text-white/70 hover:bg-white/10 hover:text-white">
 <Trash2 className="w-3.5 h-3.5"/>
 删除
 </button>
 <button onClick={() => {
 folderAPI.exportFolder(folder.id).then((result) => {
 if (result.success) {
 const blob = new Blob([result.content], { type: 'text/markdown' });
 const url = URL.createObjectURL(blob);
 const a = document.createElement('a');
 a.href = url;
 a.download = `${folder.name}.md`;
 a.click();
 URL.revokeObjectURL(url);
 }
 });
 setShowFolderMenu(null);
 }} className="w-full flex items-center gap-2 px-3 py-2 text-sm text-white/70 hover:bg-white/10 hover:text-white">
 <Download className="w-3.5 h-3.5"/>
 导出
 </button>
 </div>)}
 </div>)}
 </div>))}
 </div>
 </div>

 {/* Settings */}
 <div className="p-4 border-t border-white/10">
 <button className="w-full flex items-center gap-3 px-4 py-3 rounded-xl text-white/70 hover:text-white hover:bg-white/5 transition-all duration-300">
 <Settings className="w-5 h-5"/>
 <span className="font-medium">设置</span>
 </button>
 </div>
 </div>);
};
export default Sidebar;
