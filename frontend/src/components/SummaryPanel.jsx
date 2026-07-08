import { useState } from 'react';
import { FileText, Loader2, CheckCircle, BookOpen, Users, Target, Lightbulb } from 'lucide-react';
import { summaryAPI } from '../services/api';
const SummaryPanel = () => {
 const [query, setQuery] = useState('');
 const [isLoading, setIsLoading] = useState(false);
 const [result, setResult] = useState(null);
 const [error, setError] = useState(null);
 const handleSummarize = async () => {
 if (!query.trim() || isLoading)
 return;
 setIsLoading(true);
 setError(null);
 setResult(null);
 try {
 const response = await summaryAPI.summarizeByQuery(query, 10);
 setResult(response);
 }
 catch (err) {
 setError(err.response?.data?.error || err.message || '总结失败');
 }
 finally {
 setIsLoading(false);
 }
 };
 const parseSummary = (text) => {
 if (!text)
 return [];
 const sections = [];
 const sectionRegex = /### (.+?)\n([\s\S]*?)(?=\n### |$)/g;
 let match;
 while ((match = sectionRegex.exec(text)) !== null) {
 sections.push({
 title: match[1].trim(),
 content: match[2].trim(),
 });
 }
 return sections.length > 0 ? sections : [{ title: '总结', content: text }];
 };
 return (<div className="flex-1 flex flex-col h-full">
 {/* Header */}
 <div className="p-6 border-b border-white/10">
 <h2 className="text-xl font-bold text-white">论文总结</h2>
 <p className="text-white/50 text-sm mt-1">输入研究问题，系统将检索多篇学术论文并进行智能总结</p>
 </div>

 {/* Input Section */}
 <div className="p-6">
 <div className="card">
 <div className="flex items-center gap-3 mb-4">
 <FileText className="w-6 h-6 text-primary-400"/>
 <h3 className="text-lg font-semibold text-white">研究问题</h3>
 </div>
 <textarea value={query} onChange={(e) => setQuery(e.target.value)} placeholder="输入您的研究问题，例如：维生素C对新冠治疗效果的研究现状..." className="w-full px-4 py-3 bg-white/5 border border-white/20 rounded-xl text-white placeholder-white/50 focus:outline-none focus:border-primary-500 focus:ring-2 focus:ring-primary-500/20 transition-all duration-300 resize-none mb-4" rows={3}/>
 <button onClick={handleSummarize} disabled={isLoading || !query.trim()} className={`w-full py-3 rounded-xl font-semibold transition-all duration-300 flex items-center justify-center gap-2 ${isLoading
 ? 'bg-white/10 text-white/50 cursor-not-allowed'
 : 'bg-gradient-to-r from-primary-500 to-accent-500 text-white hover:from-primary-600 hover:to-accent-600 transform hover:scale-[1.02]'}`}>
 {isLoading ? (<><Loader2 className="w-5 h-5 animate-spin"/>
 <span>检索中...</span></>) : (<>
 <FileText className="w-5 h-5"/>
 <span>开始总结</span>
 </>)}
 </button>
 </div>
 </div>

 {/* Results Section */}
 {error && (<div className="px-6 mb-4">
 <div className="bg-red-500/20 border border-red-500/30 p-4 rounded-xl">
 <p className="text-red-400">{error}</p>
 </div>
 </div>)}

 {result && result.success && (<div className="flex-1 overflow-y-auto px-6 pb-6 space-y-4">
 {/* Summary Stats */}
 <div className="card">
 <div className="grid grid-cols-3 gap-4">
 <div className="text-center">
 <div className="text-2xl font-bold text-primary-400">{result.paper_count}</div>
 <div className="text-white/50 text-sm">论文数量</div>
 </div>
 <div className="text-center">
 <div className="text-2xl font-bold text-accent-400">智能分析</div>
 <div className="text-white/50 text-sm">分析方式</div>
 </div>
 <div className="text-center">
 <div className="text-2xl font-bold text-green-400">✅</div>
 <div className="text-white/50 text-sm">分析完成</div>
 </div>
 </div>
 </div>

 {/* Summary Content */}
 {parseSummary(result.summary).map((section, idx) => {
 const getIcon = () => {
 const title = section.title;
 if (title.includes('共识'))
 return <Users className="w-5 h-5"/>;
 if (title.includes('争议'))
 return <Target className="w-5 h-5"/>;
 if (title.includes('空白'))
 return <Lightbulb className="w-5 h-5"/>;
 return <FileText className="w-5 h-5"/>;
 };
 const getColor = () => {
 const title = section.title;
 if (title.includes('共识'))
 return 'text-green-400';
 if (title.includes('争议'))
 return 'text-yellow-400';
 if (title.includes('空白'))
 return 'text-blue-400';
 return 'text-primary-400';
 };
 return (<div key={idx} className="card">
 <div className="flex items-center gap-3 mb-3">
 <div className={`${getColor()}`}>
 {getIcon()}
 </div>
 <h3 className="text-lg font-semibold text-white">{section.title}</h3>
 </div>
 <div className="text-white/80 whitespace-pre-line">{section.content}</div>
 </div>);
 })}

 {/* Source Papers */}
 {result.all_papers && result.all_papers.length > 0 && (<div className="card">
 <div className="flex items-center gap-3 mb-3">
 <BookOpen className="w-5 h-5 text-primary-400"/>
 <h3 className="text-lg font-semibold text-white">参考论文</h3>
 </div>
 <div className="space-y-3">
 {result.all_papers.map((paper, idx) => (<div key={idx} className="bg-white/5 rounded-xl p-3">
 <p className="text-white font-medium text-sm">{paper.title}</p>
 <div className="flex items-center gap-3 mt-1">
 <span className="text-white/50 text-xs">{paper.source}</span>
 {paper.year && <span className="text-white/50 text-xs">• {paper.year}</span>}
 </div>
 {paper.abstract && (<p className="text-white/60 text-xs mt-2 line-clamp-2">{paper.abstract}</p>)}
 </div>))}
 </div>
 </div>)}
 </div>)}

 {/* Empty State */}
 {!result && !error && (<div className="flex-1 flex items-center justify-center">
 <div className="text-center">
 <div className="w-24 h-24 bg-gradient-to-br from-primary-500/20 to-accent-500/20 rounded-full flex items-center justify-center mb-6 animate-float">
 <FileText className="w-12 h-12 text-primary-400"/>
 </div>
 <h3 className="text-xl font-semibold text-white mb-2">论文智能总结</h3>
 <p className="text-white/50 max-w-md">
 输入研究问题，系统将自动检索多篇学术论文，分析共识性结论、争议性观点和研究空白
 </p>
 </div>
 </div>)}
 </div>);
};
export default SummaryPanel;
