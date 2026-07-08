import { useState } from 'react';
import { BookOpen, Upload, Loader2, Send, Trash2, FileText, File } from 'lucide-react';
import { ragAPI } from '../services/api';
const RagPanel = () => {
 const [question, setQuestion] = useState('');
 const [isLoading, setIsLoading] = useState(false);
 const [answer, setAnswer] = useState(null);
 const [documents, setDocuments] = useState([]);
 const [uploading, setUploading] = useState(false);
 const [uploadProgress, setUploadProgress] = useState(0);
 const [error, setError] = useState(null);
 const loadDocuments = async () => {
 try {
 const response = await ragAPI.listDocuments();
 setDocuments(response.documents || []);
 }
 catch (err) {
 console.error('Failed to load documents:', err);
 }
 };
 useState(() => {
 loadDocuments();
 }, []);
 const handleAsk = async () => {
 if (!question.trim() || isLoading)
 return;
 setIsLoading(true);
 setError(null);
 setAnswer(null);
 try {
 const response = await ragAPI.askQuestion(question);
 setAnswer(response);
 }
 catch (err) {
 setError(err.response?.data?.error || err.message || '问答失败');
 }
 finally {
 setIsLoading(false);
 }
 };
 const handleFileUpload = async (e) => {
 const file = e.target.files?.[0];
 if (!file)
 return;
 setUploading(true);
 setUploadProgress(0);
 try {
 const formData = new FormData();
 formData.append('file', file);
 const response = await ragAPI.addDocument(formData);
 if (response.success) {
 loadDocuments();
 alert('文件上传成功');
 }
 }
 catch (err) {
 alert('上传失败: ' + (err.response?.data?.detail || err.message));
 }
 finally {
 setUploading(false);
 setUploadProgress(100);
 }
 };
 const handleDeleteDocument = async (docId) => {
 if (!confirm('确定要删除此文档吗？'))
 return;
 try {
 await ragAPI.deleteDocument(docId);
 loadDocuments();
 }
 catch (err) {
 alert('删除失败: ' + (err.response?.data?.detail || err.message));
 }
 };
 return (<div className="flex-1 flex flex-col h-full">
 {/* Header */}
 <div className="p-6 border-b border-white/10">
 <h2 className="text-xl font-bold text-white">文档问答</h2>
 <p className="text-white/50 text-sm mt-1">上传文档后，可以向Agent提问获取针对性回答</p>
 </div>

 <div className="flex-1 flex">
 {/* Left Panel - Documents */}
 <div className="w-80 border-r border-white/10 flex flex-col">
 <div className="p-4 border-b border-white/10">
 <div className="flex items-center justify-between mb-4">
 <h3 className="text-sm font-semibold text-white">文档库</h3>
 <span className="text-white/50 text-xs">{documents.length} 个文档</span>
 </div>
 
 {/* Upload Button */}
 <label className="flex items-center justify-center gap-2 px-4 py-2 bg-white/10 border border-dashed border-white/30 rounded-xl cursor-pointer hover:bg-white/15 transition-colors">
 <Upload className="w-4 h-4 text-white/70"/>
 <span className="text-white/70 text-sm">上传文档</span>
 <input type="file" onChange={handleFileUpload} className="hidden" accept=".txt,.md,.json"/>
 </label>

 {uploading && (<div className="mt-3">
 <div className="flex items-center justify-between text-sm mb-1">
 <span className="text-white/70">上传中...</span>
 <span className="text-white/70">{uploadProgress}%</span>
 </div>
 <div className="h-1 bg-white/10 rounded-full overflow-hidden">
 <div className="h-full bg-gradient-to-r from-primary-500 to-accent-500 transition-all duration-300" style={{ width: `${uploadProgress}%` }}/>
 </div>
 </div>)}
 </div>

 {/* Documents List */}
 <div className="flex-1 overflow-y-auto p-4 space-y-2">
 {documents.length === 0 ? (<div className="text-center py-8">
 <FileText className="w-10 h-10 text-white/30 mx-auto mb-2"/>
 <p className="text-white/50 text-sm">暂无文档</p>
 </div>) : (documents.map((doc) => (<div key={doc.id} className="flex items-center justify-between p-3 bg-white/5 rounded-xl hover:bg-white/10 transition-colors">
 <div className="flex items-center gap-2">
 <File className="w-4 h-4 text-primary-400"/>
 <span className="text-white text-sm truncate max-w-[150px]">{doc.filename}</span>
 </div>
 <button onClick={() => handleDeleteDocument(doc.id)} className="p-1.5 rounded hover:bg-red-500/20 transition-colors">
 <Trash2 className="w-3.5 h-3.5 text-red-400"/>
 </button>
 </div>)))}
 </div>
 </div>

 {/* Right Panel - Q&A */}
 <div className="flex-1 flex flex-col">
 {/* Question Input */}
 <div className="p-6 border-b border-white/10">
 <div className="card">
 <div className="flex items-center gap-3 mb-4">
 <BookOpen className="w-6 h-6 text-primary-400"/>
 <h3 className="text-lg font-semibold text-white">向文档提问</h3>
 </div>
 <textarea value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="输入您的问题，例如：文档中提到的主要观点是什么？..." className="w-full px-4 py-3 bg-white/5 border border-white/20 rounded-xl text-white placeholder-white/50 focus:outline-none focus:border-primary-500 focus:ring-2 focus:ring-primary-500/20 transition-all duration-300 resize-none mb-4" rows={2}/>
 <button onClick={handleAsk} disabled={isLoading || !question.trim()} className={`w-full py-3 rounded-xl font-semibold transition-all duration-300 flex items-center justify-center gap-2 ${isLoading
 ? 'bg-white/10 text-white/50 cursor-not-allowed'
 : 'bg-gradient-to-r from-primary-500 to-accent-500 text-white hover:from-primary-600 hover:to-accent-600 transform hover:scale-[1.02]'}`}>
 {isLoading ? (<><Loader2 className="w-5 h-5 animate-spin"/>
 <span>思考中...</span></>) : (<>
 <Send className="w-5 h-5"/>
 <span>提问</span>
 </>)}
 </button>
 </div>
 </div>

 {/* Answer */}
 <div className="flex-1 overflow-y-auto p-6">
 {error && (<div className="bg-red-500/20 border border-red-500/30 p-4 rounded-xl">
 <p className="text-red-400">{error}</p>
 </div>)}

 {answer && (<div className="space-y-4">
 <div className="card">
 <h3 className="text-lg font-semibold text-white mb-3">回答</h3>
 <div className="text-white/80 whitespace-pre-line">{answer.answer || answer.result}</div>
 </div>

 {answer.sources && answer.sources.length > 0 && (<div className="card">
 <h3 className="text-lg font-semibold text-white mb-3">参考来源</h3>
 <div className="space-y-2">
 {answer.sources.map((source, idx) => (<div key={idx} className="bg-white/5 rounded-lg p-3">
 <p className="text-white/60 text-sm">{source}</p>
 </div>))}
 </div>
 </div>)}
 </div>)}

 {!answer && !error && (<div className="flex flex-col items-center justify-center h-full text-center">
 <div className="w-24 h-24 bg-gradient-to-br from-primary-500/20 to-accent-500/20 rounded-full flex items-center justify-center mb-6 animate-float">
 <BookOpen className="w-12 h-12 text-primary-400"/>
 </div>
 <h3 className="text-xl font-semibold text-white mb-2">文档问答</h3>
 <p className="text-white/50 max-w-md">
 先上传文档到文档库，然后向Agent提问获取针对性回答
 </p>
 </div>)}
 </div>
 </div>
 </div>
 </div>);
};
export default RagPanel;
