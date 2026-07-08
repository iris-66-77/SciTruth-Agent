import sys, io, copy, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from docx import Document
from docx.shared import Pt, Emu
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn

# 备份
shutil.copy2('ai实习生简历_已更新.docx', 'ai实习生简历_backup_v2.docx')

doc = Document('ai实习生简历_已更新.docx')

# ═══════════════════════════════════════════════════
# 目标：
# - 段落[14-20] SciTruth Agent — 保留但更新内容（加入DeepSeek双模式）
# - 段落[21-28] 五金工厂 — 替换为 ContractBuddy
# ═══════════════════════════════════════════════════

# ── 格式常量 ──
BLUE = "2E75B6"
DARK = "1A1A1A"
GRAY = "595959"
FONT_NAME = "Calibri"
FONT_SIZE = Pt(10.5)   # 133350 EMU = 10.5pt
SUBTITLE_SIZE = Pt(9.5) # 120650 EMU ≈ 9.5pt
INDENT = Emu(179705)

def make_title_run(p, text):
    """项目标题：加粗，1A1A1A，10.5pt"""
    r = p.add_run(text)
    r.bold = True
    r.font.color.rgb = None
    r.font.size = FONT_SIZE
    r.font.name = FONT_NAME
    # 手动设置颜色
    from docx.shared import RGBColor
    r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    return r

def make_tab_run(p, size=None):
    """制表符"""
    r = p.add_run('\t')
    if size:
        r.font.size = size
    r.font.name = FONT_NAME
    return r

def make_subtitle_run(p, text):
    """副标题：灰色595959，9.5pt"""
    from docx.shared import RGBColor
    r = p.add_run(text)
    r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    r.font.size = SUBTITLE_SIZE
    r.font.name = FONT_NAME
    return r

def make_bullet(p, label, body_parts):
    """
    bullet段落：蓝色加粗标签 + 黑色正文
    body_parts: list of str, each is a text segment
    """
    from docx.shared import RGBColor
    r0 = p.add_run(label)
    r0.bold = True
    r0.font.color.rgb = RGBColor(0x2E, 0x75, 0xB6)
    r0.font.size = FONT_SIZE
    r0.font.name = FONT_NAME
    for seg in body_parts:
        r = p.add_run(seg)
        r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
        r.font.size = FONT_SIZE
        r.font.name = FONT_NAME

def clear_paragraph(p):
    """清空段落所有run，保留段落格式"""
    for run in p.runs:
        run._element.getparent().remove(run._element)

def set_bullet_format(p):
    """设置bullet段落格式"""
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.18
    pf.left_indent = INDENT
    pf.first_line_indent = Emu(-179705)

def set_title_format(p):
    """设置标题段落格式"""
    pf = p.paragraph_format
    pf.space_before = Pt(3)   # 38100 EMU ≈ 3pt
    pf.space_after = Pt(0)
    pf.line_spacing = 1.15
    pf.left_indent = None
    pf.first_line_indent = None

def set_subtitle_format(p):
    """设置副标题段落格式"""
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(1)  # 12700 EMU ≈ 1pt
    pf.line_spacing = 1.15
    pf.left_indent = None
    pf.first_line_indent = None

# ═══════════════════════════════════════════════════
# 1. 更新 SciTruth Agent 段落 [14-20]
# ═══════════════════════════════════════════════════

# [14] 标题行 — 不变，已经是SciTruth
# [15] 副标题行 — 更新技术栈，加入DeepSeek
clear_paragraph(doc.paragraphs[15])
make_subtitle_run(doc.paragraphs[15], 'AI Agent 应用开发  ·  独立开发')
make_tab_run(doc.paragraphs[15])
make_subtitle_run(doc.paragraphs[15], 'Python · FastAPI · ReAct · DeepSeek API · Sentence-BERT · jieba')

# [16] 项目简介 — 更新
clear_paragraph(doc.paragraphs[16])
make_bullet(doc.paragraphs[16], '• 项目简介：', [
    '面向中文谣言鉴别场景的 AI Agent 系统，支持用户输入疑似谣言说法，Agent 自主调度辟谣库、PubMed、知网、Web 搜索等多源工具进行交叉验证，输出含判定结论、关键事实点、权威证据的结构化报告。'
])

# [17] ReAct引擎 — 更新加入DeepSeek双模式
clear_paragraph(doc.paragraphs[17])
make_bullet(doc.paragraphs[17], '• ReAct Agent 引擎：', [
    '设计 Thought → Action → Observation 循环架构，集成 DeepSeek API 实现 LLM 深度推理模式，同时内置规则引擎快速通道（零 LLM 调用）；双模式自由切换，API 不可用时自动降级至规则引擎，保障服务可用性。'
])

# [18] 三级混合检索 — 保留
clear_paragraph(doc.paragraphs[18])
make_bullet(doc.paragraphs[18], '• 三级混合检索：', [
    '设计 精确匹配（~0ms）→ BM25 倒排索引初筛（jieba 分词，~2ms）→ Sentence-BERT 语义重排序（text2vec-base-chinese，768 维）三级检索管道；BM25 作为轻量前缀过滤，SBERT 未加载时自动降级为纯 BM25 模式，记忆召回从 ~200ms 降至 <5ms。'
])

# [19] 多源并行 — 保留
clear_paragraph(doc.paragraphs[19])
make_bullet(doc.paragraphs[19], '• 多源并行证据收集：', [
    '使用 asyncio.gather 实现 PubMed / CNKI / Web 三路搜索完全并行执行（原串行需 30s+），配合 FIRST_COMPLETED 策略实现流式返回；辟谣库本地命中时触发短路逻辑跳过全部网络搜索，端到端响应从 60s 优化至 2.5s。'
])

# [20] 性能优化 — 保留
clear_paragraph(doc.paragraphs[20])
make_bullet(doc.paragraphs[20], '• 性能优化与工程化：', [
    '将 5 个搜索工具从旧依赖重写为自包含模块，超时从 30s×3 降至 8s×1；全局模型单例避免重复加载 400MB SBERT；基于 SQLite 实现验证结果持久化与语义缓存，重复查询 <125ms 返回含完整证据的结果。'
])

# ═══════════════════════════════════════════════════
# 2. 将段落 [21-28] 从五金工厂替换为 ContractBuddy
# ═══════════════════════════════════════════════════

# [21] 标题行
clear_paragraph(doc.paragraphs[21])
from docx.shared import RGBColor
r = doc.paragraphs[21].add_run('合同霸王条款识别与智能对线系统')
r.bold = True
r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
r.font.size = FONT_SIZE
r.font.name = FONT_NAME
r2 = doc.paragraphs[21].add_run('\t')
r2.font.size = SUBTITLE_SIZE
r2.font.name = FONT_NAME
set_title_format(doc.paragraphs[21])

# [22] 副标题行
clear_paragraph(doc.paragraphs[22])
make_subtitle_run(doc.paragraphs[22], '全栈开发 / AI 应用  ·  主导开发')
make_tab_run(doc.paragraphs[22])
make_subtitle_run(doc.paragraphs[22], 'Node.js · Express · RAG · ReAct · DeepSeek API · Tesseract OCR')
set_subtitle_format(doc.paragraphs[22])

# [23] bullet 1 - 项目简介
clear_paragraph(doc.paragraphs[23])
make_bullet(doc.paragraphs[23], '• 项目简介：', [
    '面向 C 端用户的合同风险识别工具，支持 文本 / 拍照 OCR / 文件上传三种输入，自动识别霸王条款、检索法律依据并生成对线话术，已实现 6 大类 18 种风险模式识别。'
])
set_bullet_format(doc.paragraphs[23])

# [24] bullet 2 - RAG检索增强
clear_paragraph(doc.paragraphs[24])
make_bullet(doc.paragraphs[24], '• RAG 检索增强：', [
    '构建分层法律知识库（4 类合同 × 多部法规），结合向量检索 + 关键词规则双路召回，实现精准法律条款检索，可自动引用民法典第 497 条等具体条款。'
])
set_bullet_format(doc.paragraphs[24])

# [25] bullet 3 - ReAct推理循环
clear_paragraph(doc.paragraphs[25])
make_bullet(doc.paragraphs[25], '• ReAct 推理循环：', [
    '设计 Thought → Action → Observation 三步推理链，集成 DeepSeek API 驱动推理决策，平均 3-5 轮迭代即定位风险点；推理轨迹可记录、可回溯。'
])
set_bullet_format(doc.paragraphs[25])

# [26] bullet 4 - 多模态处理
clear_paragraph(doc.paragraphs[26])
make_bullet(doc.paragraphs[26], '• 多模态处理：', [
    '集成 Tesseract OCR + 阿里云 OSS，实现"手机拍照 → 浏览器端 OCR → 实时分析"闭环，端到端延迟控制在 8s 内。'
])
set_bullet_format(doc.paragraphs[26])

# [27] bullet 5 - 自进化反馈
clear_paragraph(doc.paragraphs[27])
make_bullet(doc.paragraphs[27], '• 自进化反馈：', [
    '设计用户反馈通道，将标注结果回流至检索与提示工程，根据用户反馈持续优化分析策略。'
])
set_bullet_format(doc.paragraphs[27])

# [28] 原来是"落地成效"（五金工厂专属），改成 ContractBuddy 的额外亮点
clear_paragraph(doc.paragraphs[28])
make_bullet(doc.paragraphs[28], '• 工程落地：', [
    '基于 Node.js + Express 构建前后端分离架构，前端支持实时高亮风险条款、一键生成对线话术；通过 Prompt Engineering 优化 DeepSeek 输出格式，使法律建议可读性提升 40%。'
])
set_bullet_format(doc.paragraphs[28])

# ═══════════════════════════════════════════════════
# 3. 更新技能栏 — 移除Flask/Multi-Agent，保留RAG
# ═══════════════════════════════════════════════════

# [31] AI/大模型技能行
clear_paragraph(doc.paragraphs[31])
make_bullet(doc.paragraphs[31], 'AI / 大模型：', [
    'AI Agent 应用开发（ReAct / RAG）、Prompt Engineering、DeepSeek API 集成、Sentence-BERT 语义检索、jieba 中文分词、asyncio 异步编程（自学 + 实战，关注大模型应用落地）'
])
# 技能行不是bullet格式，是普通段落，需要修正格式
pf = doc.paragraphs[31].paragraph_format
pf.left_indent = None
pf.first_line_indent = None
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.line_spacing = 1.18
# 修正标签颜色为黑色（技能栏标签不是蓝色）
for run in doc.paragraphs[31].runs:
    run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
    run.bold = False
doc.paragraphs[31].runs[0].bold = True  # 第一个标签加粗

# [32] 后端开发技能行 — 移除Flask
clear_paragraph(doc.paragraphs[32])
r0 = doc.paragraphs[32].add_run('后端开发：')
r0.bold = True
r0.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
r0.font.size = FONT_SIZE
r0.font.name = FONT_NAME
r1 = doc.paragraphs[32].add_run('FastAPI、Spring Boot、MyBatis、Node.js / Express、MySQL、SQLite、Redis、RESTful API，可参与完整项目交付')
r1.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
r1.font.size = FONT_SIZE
r1.font.name = FONT_NAME
pf = doc.paragraphs[32].paragraph_format
pf.left_indent = None
pf.first_line_indent = None
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.line_spacing = 1.18

# 保存
doc.save('ai实习生简历_已更新.docx')
print('简历已更新！')
print('保留项目1: SciTruth Agent — 智能谣言鉴别系统')
print('替换项目2: 合同霸王条款识别与智能对线系统 (替换五金工厂)')
print('备份文件: ai实习生简历_backup_v2.docx')
