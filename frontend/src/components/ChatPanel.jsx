import { useState, useRef, useEffect } from 'react';
import { Send, MessageCircle, CheckCircle, XCircle, AlertCircle, Loader2, Filter } from 'lucide-react';
import { chatAPI } from '../services/api';
const ChatPanel = () => {
 const [messages, setMessages] = useState([]);
 const [inputValue, setInputValue] = useState('');
 const [isLoading, setIsLoading] = useState(false);
 const [filterJournals, setFilterJournals] = useState(false);
 const messagesEndRef = useRef(null);
 const sessionId = useRef(() => {
 const existing = localStorage.getItem('scitruth_session_id');
 if (existing)
 return existing;
 const newId = 'session_' + Date.now().toString(36) + Math.random().toString(36).substr(2);
 localStorage.setItem('scitruth_session_id', newId);
 return newId;
 })();
 useEffect(() => {
 messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
 }, [messages]);
 const handleSend = async () => {
 if (!inputValue.trim() || isLoading)
 return;
 const userMessage = {
 id: Date.now(),
 type: 'user',
 content: inputValue.trim(),
 timestamp: new Date().toLocaleTimeString(),
 };
 setMessages(prev => [...prev, userMessage]);
 setInputValue('');
 setIsLoading(true);
 try {
 const result = await chatAPI.sendMessage(sessionId, userMessage.content, filterJournals);
 const botMessage = {
 id: Date.now() + 1,
 type: 'bot',
 content: result,
 timestamp: new Date().toLocaleTimeString(),
 };
 setMessages(prev => [...prev, botMessage]);
 }
 catch (error) {
 const errorMessage = {
 id: Date.now() + 1,
 type: 'error',
 content: error.response?.data?.error || error.message || '请求失败',
 timestamp: new Date().toLocaleTimeString(),
 };
 setMessages(prev => [...prev, errorMessage]);
 }
 finally {
 setIsLoading(false);
 }
 };
 const handleKeyPress = (e) => {
 if (e.key === 'Enter' && !e.shiftKey) {
 e.preventDefault();
 handleSend();
 }
 };
 const renderMessage = (message) => {
 if (message.type === 'user') {
 return (<div key={message.id} className="flex justify-end mb-4 animate-fadeIn">
 <div className="max-w-3xl">
 <div className="bg-gradient-to-r from-primary-500 to-accent-500 text-white p-4 rounded-2xl rounded-br-md shadow-lg">
 <p className="text-sm opacity-70 mb-1">{message.timestamp}</p>
 <p className="text-white">{message.content}</p>
 </div>
 </div>
 </div>);
 }
 if (message.type === 'error') {
 return (<div key={message.id} className="flex justify-center mb-4 animate-fadeIn">
 <div className="max-w-2xl bg-red-500/20 border border-red-500/30 p-4 rounded-xl">
 <div className="flex items-center gap-2 mb-2">
 <XCircle className="w-5 h-5 text-red-400"/>
 <span className="text-red-400 font-medium">错误</span>
 </div>
 <p className="text-white/80">{message.content}</p>
 </div>
 </div>);
 }
 const content = message.content;
 const hasError = content.error;
 return (<div key={message.id} className="flex justify-start mb-6 animate-fadeIn">
 <div className="max-w-4xl w-full">
 <div className="flex items-center gap-2 mb-2">
 <div className="w-8 h-8 bg-gradient-to-br from-primary-500 to-accent-500 rounded-full flex items-center justify-center">
 <MessageCircle className="w-4 h-4 text-white"/>
 </div>
 <span className="text-white font-medium">SciTruth</span>
 <span className="text-white/40 text-sm">{message.timestamp}</span>
 {hasError ? (<XCircle className="w-4 h-4 text-red-400"/>) : (<CheckCircle className="w-4 h-4 text-green-400"/>)}
 </div>
 
 {hasError ? (<div className="bg-red-500/20 border border-red-500/30 p-4 rounded-xl">
 <p className="text-red-400">{content.error}</p>
 </div>) : (<div className="space-y-4">
 {/* Verification Result */}
 {content.verification_result && (<div className="card">
 <div className="flex items-center gap-2 mb-3">
 {content.verification_result === 'true' ? (<CheckCircle className="w-5 h-5 text-green-400"/>) : content.verification_result === 'false' ? (<XCircle className="w-5 h-5 text-red-400"/>) : (<AlertCircle className="w-5 h-5 text-yellow-400"/>)}
 <h3 className="text-lg font-semibold text-white">
 {content.verification_result === 'true' ? '✅ 说法属实' :
 content.verification_result === 'false' ? '❌ 说法不实' : '⚠️ 证据不足'}
 </h3>
 </div>
 <p className="text-white/80">{content.summary || content.explanation}</p>
 </div>)}

 {/* Key Points */}
 {content.key_points && content.key_points.length > 0 && (<div className="card">
 <h3 className="text-lg font-semibold text-white mb-3">📌 关键要点</h3>
 <ul className="space-y-2">
 {content.key_points.map((point, idx) => (<li key={idx} className="flex items-start gap-2 text-white/80">
 <span className="text-primary-400 mt-1">•</span>
 <span>{point}</span>
 </li>))}
 </ul>
 </div>)}

 {/* Evidence */}
 {content.evidence && content.evidence.length > 0 && (<div className="card">
 <h3 className="text-lg font-semibold text-white mb-3">📊 证据来源</h3>
 <div className="space-y-3">
 {content.evidence.map((item, idx) => (<div key={idx} className="bg-white/5 rounded-xl p-3">
 <p className="text-white font-medium text-sm">{item.source}</p>
 <p className="text-white/60 text-xs mt-1">{item.content}</p>
 </div>))}
 </div>
 </div>)}

 {/* Recommendations */}
 {content.recommendations && content.recommendations.length > 0 && (<div className="card">
 <h3 className="text-lg font-semibold text-white mb-3">📚 推荐阅读</h3>
 <div className="space-y-3">
 {content.recommendations.map((rec, idx) => (<div key={idx} className="bg-white/5 rounded-xl p-3">
 <a href={rec.link} target="_blank" rel="noopener noreferrer" className="text-primary-400 hover:text-primary-300 font-medium text-sm block">
 {rec.title}
 </a>
 <div className="flex items-center gap-2 mt-1">
 <span className="text-white/50 text-xs">
 {rec.relevance?.startsWith('知网') ? '🇨🇳 知网' : '🇺🇸 PubMed'}
 </span>
 </div>
 </div>))}
 </div>
 </div>)}
 </div>)}
 </div>
 </div>);
 };
 return (<div className="flex-1 flex flex-col h-full">
 {/* Header */}
 <div className="p-6 border-b border-white/10">
 <h2 className="text-xl font-bold text-white">事实核查</h2>
 <p className="text-white/50 text-sm mt-1">输入您想要验证的说法，系统将自动检索学术文献进行验证</p>
 </div>

 {/* Messages */}
 <div className="flex-1 overflow-y-auto p-6 space-y-2">
 {messages.length === 0 ? (<div className="flex flex-col items-center justify-center h-full text-center">
 <div className="w-24 h-24 bg-gradient-to-br from-primary-500/20 to-accent-500/20 rounded-full flex items-center justify-center mb-6 animate-float">
 <MessageCircle className="w-12 h-12 text-primary-400"/>
 </div>
 <h3 className="text-xl font-semibold text-white mb-2">欢迎使用 SciTruth</h3>
 <p className="text-white/50 max-w-md">
 输入您想要验证的说法，我将为您检索学术文献并提供事实核查结果。
 </p>
 <div className="mt-6 flex flex-wrap gap-2 justify-center">
 <span className="px-3 py-1 bg-white/10 text-white/70 text-sm rounded-full">维生素C能预防感冒吗？</span>
 <span className="px-3 py-1 bg-white/10 text-white/70 text-sm rounded-full">转基因食品是否安全？</span>
 <span className="px-3 py-1 bg-white/10 text-white/70 text-sm rounded-full">疫苗会导致自闭症吗？</span>
 </div>
 </div>) : (messages.map(renderMessage))}
 <div ref={messagesEndRef}/>
 </div>

 {/* Input */}
 <div className="p-6 border-t border-white/10">
 <div className="flex items-center gap-3 mb-3">
 <label className="flex items-center gap-2 text-white/70 text-sm cursor-pointer">
 <Filter className="w-4 h-4"/>
 <input type="checkbox" checked={filterJournals} onChange={(e) => setFilterJournals(e.target.checked)} className="w-4 h-4 rounded border-white/30 bg-white/10 text-primary-500 focus:ring-primary-500"/>
 <span>过滤核心期刊</span>
 </label>
 </div>
 <div className="flex gap-3">
 <div className="flex-1 relative">
 <textarea value={inputValue} onChange={(e) => setInputValue(e.target.value)} onKeyPress={handleKeyPress} placeholder="输入您想要验证的说法..." className="w-full px-4 py-3 bg-white/5 border border-white/20 rounded-xl text-white placeholder-white/50 focus:outline-none focus:border-primary-500 focus:ring-2 focus:ring-primary-500/20 transition-all duration-300 resize-none" rows={2}/>
 </div>
 <button onClick={handleSend} disabled={isLoading || !inputValue.trim()} className={`px-6 py-3 rounded-xl font-semibold transition-all duration-300 flex items-center gap-2 ${isLoading
 ? 'bg-white/10 text-white/50 cursor-not-allowed'
 : 'bg-gradient-to-r from-primary-500 to-accent-500 text-white hover:from-primary-600 hover:to-accent-600 transform hover:scale-105'}`}>
 {isLoading ? (<Loader2 className="w-5 h-5 animate-spin"/>) : (<Send className="w-5 h-5"/>)}
 </button>
 </div>
 </div>
 </div>);
};
export default ChatPanel;
