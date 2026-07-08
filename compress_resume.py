import sys, io, copy, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from docx import Document
from docx.shared import Pt, Emu, RGBColor, Cm
from docx.oxml.ns import qn

# 备份
shutil.copy2('ai实习生简历_已更新.docx', 'ai实习生简历_backup_v3.docx')

doc = Document('ai实习生简历_已更新.docx')

FONT_NAME = 'Calibri'
FONT_SIZE = Pt(10.5)
SUBTITLE_SIZE = Pt(9.5)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x59, 0x59, 0x59)
INDENT = Emu(179705)

def clear_runs(p):
    for run in p.runs:
        run._element.getparent().remove(run._element)

def make_bullet(p, label, body):
    clear_runs(p)
    r0 = p.add_run(label)
    r0.bold = True
    r0.font.color.rgb = BLUE
    r0.font.size = FONT_SIZE
    r0.font.name = FONT_NAME
    r1 = p.add_run(body)
    r1.font.color.rgb = DARK
    r1.font.size = FONT_SIZE
    r1.font.name = FONT_NAME

def make_skill_line(p, label, body):
    clear_runs(p)
    r0 = p.add_run(label)
    r0.bold = True
    r0.font.color.rgb = DARK
    r0.font.size = FONT_SIZE
    r0.font.name = FONT_NAME
    r1 = p.add_run(body)
    r1.font.color.rgb = DARK
    r1.font.size = FONT_SIZE
    r1.font.name = FONT_NAME

# ═══════════════════════════════════════════════════
# 1. 缩小页边距 (1.4cm → 1.0cm)
# ═══════════════════════════════════════════════════
sec = doc.sections[0]
sec.top_margin = Cm(1.0)
sec.bottom_margin = Cm(1.0)
sec.left_margin = Cm(1.3)
sec.right_margin = Cm(1.3)

# ═══════════════════════════════════════════════════
# 2. 缩小分节标题间距 (段落 0,6,13,29,36)
# ═══════════════════════════════════════════════════
for i in [0, 6, 13, 29, 36]:
    pf = doc.paragraphs[i].paragraph_format
    pf.space_before = Pt(4)   # 原50800 EMU≈4pt → 3pt
    pf.space_after = Pt(1)    # 原25400 EMU≈2pt → 1pt
    pf.line_spacing = 1.1

# ═══════════════════════════════════════════════════
# 3. 缩小项目标题间距 (段落 14, 21)
# ═══════════════════════════════════════════════════
for i in [14, 21]:
    pf = doc.paragraphs[i].paragraph_format
    pf.space_before = Pt(3)   # 原38100 EMU≈3pt
    pf.space_after = Pt(0)
    pf.line_spacing = 1.1     # 原1.15 → 1.1

# ═══════════════════════════════════════════════════
# 4. 缩小副标题间距 (段落 15, 22)
# ═══════════════════════════════════════════════════
for i in [15, 22]:
    pf = doc.paragraphs[i].paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(1)    # 原12700 EMU≈1pt
    pf.line_spacing = 1.1     # 原1.15 → 1.1

# ═══════════════════════════════════════════════════
# 5. 所有bullet段落行距微调 1.18 → 1.12
# ═══════════════════════════════════════════════════
for i in [2,3,4,5, 9,10,11,12, 16,17,18,19,20, 23,24,25,26,27,28, 30,31,32,33,34,35, 38,39]:
    pf = doc.paragraphs[i].paragraph_format
    pf.line_spacing = 1.12

# ═══════════════════════════════════════════════════
# 6. 精简实习经历 (段落 10, 11 缩短)
# ═══════════════════════════════════════════════════

# [10] 前端 → 缩短
make_bullet(doc.paragraphs[10], '• 前端：', 
    '基于 Vue3 + Element UI 开发登录认证模块，实现 AES 加密 + JWT Token 管理；封装 10+ 全局工具函数被项目组复用。')

# [11] 后端 → 缩短
make_bullet(doc.paragraphs[11], '• 后端：',
    '基于 Spring Boot + MyBatis 实现用户登录与角色 CRUD 接口，对接 MySQL 完成全链路操作，Postman 自动化测试覆盖核心场景。')

# ═══════════════════════════════════════════════════
# 7. 精简 SciTruth Agent 项目 (段落 16-20)
# ═══════════════════════════════════════════════════

# [16] 项目简介 → 精简
make_bullet(doc.paragraphs[16], '• 项目简介：',
    '面向中文谣言鉴别场景的 AI Agent 系统，用户输入疑似谣言说法后，Agent 自主调度辟谣库、PubMed、知网等多源工具交叉验证，输出含判定结论与权威证据的结构化报告。')

# [17] ReAct引擎 → 精简
make_bullet(doc.paragraphs[17], '• ReAct 引擎：',
    '设计 Thought → Action → Observation 循环架构，集成 DeepSeek API 实现 LLM 深度推理，同时内置规则引擎快速通道（零 LLM 调用）；双模式切换，API 不可用时自动降级。')

# [18] 三级混合检索 → 精简
make_bullet(doc.paragraphs[18], '• 三级混合检索：',
    '设计精确匹配 → BM25 倒排索引初筛（jieba 分词）→ Sentence-BERT 语义重排序（768 维）三级管道；SBERT 未加载时自动降级为纯 BM25，记忆召回从 ~200ms 降至 <5ms。')

# [19] 多源并行 → 精简
make_bullet(doc.paragraphs[19], '• 并行证据收集：',
    '使用 asyncio.gather 实现 PubMed / CNKI / Web 三路搜索并行执行，配合 FIRST_COMPLETED 策略流式返回；辟谣库命中时短路跳过网络搜索，端到端从 60s 优化至 2.5s。')

# [20] 性能优化 → 精简
make_bullet(doc.paragraphs[20], '• 工程优化：',
    '将 5 个搜索工具重写为自包含模块（超时 30s×3 → 8s×1）；全局单例避免重复加载 400MB SBERT；基于 SQLite 实现语义缓存，重复查询 <125ms 返回完整证据。')

# ═══════════════════════════════════════════════════
# 8. 精简 ContractBuddy 项目 (段落 23-28)
# ═══════════════════════════════════════════════════

# [23] 项目简介 → 精简
make_bullet(doc.paragraphs[23], '• 项目简介：',
    '面向 C 端用户的合同风险识别工具，支持文本 / 拍照 OCR / 文件上传三种输入，自动识别霸王条款、检索法律依据并生成对线话术，覆盖 6 大类 18 种风险模式。')

# [24] RAG → 精简
make_bullet(doc.paragraphs[24], '• RAG 检索增强：',
    '构建分层法律知识库（4 类合同 × 多部法规），结合向量检索 + 关键词规则双路召回，自动引用民法典第 497 条等具体条款。')

# [25] ReAct → 精简
make_bullet(doc.paragraphs[25], '• ReAct 推理：',
    '设计 Thought → Action → Observation 三步推理链，集成 DeepSeek API 驱动决策，平均 3-5 轮迭代定位风险点；推理轨迹可记录、可回溯。')

# [26] 多模态 → 精简
make_bullet(doc.paragraphs[26], '• 多模态处理：',
    '集成 Tesseract OCR + 阿里云 OSS，实现"拍照 → 浏览器端 OCR → 实时分析"闭环，端到端延迟 <8s。')

# [27] 自进化反馈 → 合并到工程落地，删除此段落内容（设为空段不现实，改为合并）
# 将[27]改为精简版
make_bullet(doc.paragraphs[27], '• 自进化反馈：',
    '设计用户反馈通道，将标注结果回流至检索与提示工程，持续优化分析策略。')

# [28] 工程落地 → 精简
make_bullet(doc.paragraphs[28], '• 工程落地：',
    '基于 Node.js + Express 前后端分离架构，前端实时高亮风险条款；通过 Prompt Engineering 优化 DeepSeek 输出格式，法律建议可读性提升 40%。')

# ═══════════════════════════════════════════════════
# 9. 精简技能栏 (段落 31 缩短)
# ═══════════════════════════════════════════════════

make_skill_line(doc.paragraphs[31], 'AI / 大模型：',
    'AI Agent 开发（ReAct / RAG）、Prompt Engineering、DeepSeek API 集成、Sentence-BERT 语义检索、jieba 分词、asyncio 异步编程')

# ═══════════════════════════════════════════════════
# 10. 精简自我评价 (段落 38, 39)
# ═══════════════════════════════════════════════════

make_bullet(doc.paragraphs[38], '• AI 实战导向：',
    '自学 AI Agent、RAG、Prompt Engineering 等大模型应用技术，已主导开发 2 个完整 AI 项目，关注技术与业务结合。')

make_bullet(doc.paragraphs[39], '• 执行力与协作：',
    '金融科技公司实习经验，熟悉企业级开发流程与代码规范；目标导向、乐于在 Code Review 中快速成长。')

# 保存
doc.save('resume_temp.docx')
print('简历已压缩完成！')
print('优化项:')
print('  - 页边距: 1.4cm → 1.0cm(上下), 1.6cm → 1.3cm(左右)')
print('  - 分节标题间距缩小')
print('  - 项目标题行距 1.15 → 1.1')
print('  - bullet行距 1.18 → 1.12')
print('  - 实习经历 bullet 精简 ~30%')
print('  - SciTruth 5个bullet精简 ~25%')
print('  - ContractBuddy 6个bullet精简 ~25%')
print('  - 技能栏精简')
print('  - 备份: ai实习生简历_backup_v3.docx')
