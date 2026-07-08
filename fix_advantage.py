import sys, io, shutil, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from docx import Document
from docx.shared import Pt, Emu, RGBColor
from docx.oxml.ns import qn

src = 'C:/Users/denghaoyun/Desktop/ai实习生简历.docx'
doc = Document(src)

BLUE = RGBColor(0x2E, 0x75, 0xB6)
DARK = RGBColor(0x1A, 0x1A, 0x1A)

def clear_runs(p):
    for run in p.runs:
        run._element.getparent().remove(run._element)

def make_bullet(p, label, body):
    """与简历其他bullet格式一致：蓝色加粗标签 + 黑色正文"""
    clear_runs(p)
    r0 = p.add_run(label)
    r0.bold = True
    r0.font.color.rgb = BLUE
    r1 = p.add_run(body)
    r1.font.color.rgb = DARK

# ═══════════════════════════════════════
# 段落[0]: 标题 ▎个人优势（简体）
# ═══════════════════════════════════════
p0 = doc.paragraphs[0]
clear_runs(p0)
r = p0.add_run('▎')
r.bold = True
r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
r.font.size = Pt(11.5)  # 146050 EMU ≈ 11.5pt
r2 = p0.add_run('个人优势')
r2.bold = True
r2.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
r2.font.size = Pt(11.5)

# ═══════════════════════════════════════
# 段落[1]: 学术与技术（繁→简）
# ═══════════════════════════════════════
make_bullet(doc.paragraphs[1],
    '• 学术与技术：',
    '以软件工程专业第一的优异成绩奠定坚实理论基础；秉持不断学习理念，自驱学习大模型前沿技术（AI Agent、RAG、Prompt Engineering），并独立完成两项 AI 应用项目，擅长将前沿技术与实际业务场景深度融合，以技术驱动业务创新。'
)

# ═══════════════════════════════════════
# 段落[2]: 执行与协作（繁→简）
# ═══════════════════════════════════════
make_bullet(doc.paragraphs[2],
    '• 执行与协作：',
    '拥有金融科技领域实习经验，熟悉企业级开发全生命周期与严谨代码规范。具备强烈的目标导向思维，视 Code Review 为技术精进的加速器，在协作中快速迭代，持续优化工程质量。'
)

# ═══════════════════════════════════════
# 段落[3]: 综合素质（繁→简）
# ═══════════════════════════════════════
make_bullet(doc.paragraphs[3],
    '• 综合素质：',
    '积极拓展课外边界，曾独立运营校级官方公众号。从内容策划、文案撰写到全链路执行，善于用技术手段提升运营效率。'
)

# 保存到项目目录再复制回桌面
out_temp = 'F:/SciTruth Agent/resume_output.docx'
doc.save(out_temp)
print('个人优势部分已转换为简体中文！')
print(f'临时文件: {out_temp}')
print('请手动将 resume_output.docx 复制回桌面替换原文件')
