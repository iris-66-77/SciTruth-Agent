"""
SciTruth Agent - Streamlit Frontend Application
"""
import streamlit as st
import requests
import uuid

# Backend API URL
API_URL = "http://localhost:8000"

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []

if "rag_messages" not in st.session_state:
    st.session_state.rag_messages = []


def check_backend_status():
    """Check if backend API is running"""
    try:
        response = requests.get(f"{API_URL}/", timeout=2)
        return response.status_code == 200
    except:
        return False


def send_message(message, filter_journals=False):
    """Send message to backend API"""
    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={
                "session_id": st.session_state.session_id,
                "message": message,
                "filter_journals": filter_journals
            },
            timeout=30
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"请求失败: {str(e)}"}


def send_multimodal_message(file, message="", prompt=""):
    """Send multimedia file with optional message to backend API"""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        data = {"message": message}
        
        response = requests.post(
            f"{API_URL}/chat/multimodal",
            files=files,
            data=data,
            timeout=60
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"请求失败: {str(e)}"}


def upload_rag_document(file):
    """Upload document to RAG system"""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        response = requests.post(
            f"{API_URL}/rag/documents/upload",
            files=files,
            timeout=30
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"上传失败: {str(e)}"}


def list_rag_documents():
    """List all uploaded RAG documents"""
    try:
        response = requests.get(f"{API_URL}/rag/documents", timeout=10)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def rag_qa(query, top_k=5):
    """Ask question to RAG system"""
    try:
        response = requests.post(
            f"{API_URL}/rag/qa",
            json={"query": query, "top_k": top_k},
            timeout=30
        )
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"查询失败: {str(e)}"}


def rag_summarize():
    """Summarize all uploaded documents"""
    try:
        response = requests.post(f"{API_URL}/rag/summarize", timeout=30)
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"总结失败: {str(e)}"}


def rag_analyze_hypothesis():
    """Analyze hypotheses from uploaded documents"""
    try:
        response = requests.post(f"{API_URL}/rag/analyze-hypothesis", timeout=30)
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "后端服务未启动，请先运行 python main.py"}
    except requests.exceptions.Timeout:
        return {"error": "请求超时，请稍后重试"}
    except Exception as e:
        return {"error": f"分析失败: {str(e)}"}


def clear_rag_documents():
    """Clear all uploaded RAG documents"""
    try:
        response = requests.delete(f"{API_URL}/rag/documents", timeout=10)
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def display_result(result, user_message):
    """Display multi-angle fact analysis result in UI"""
    if "error" in result:
        st.error(f"❌ {result['error']}")
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"错误: {result['error']}"
        })
    else:
        # Check if result is in new multi-angle format
        if "正面观点" in result and "反面观点/限制条件" in result:
            # New multi-angle format
            display_multi_angle_result(result, user_message)
        else:
            # Legacy format (fallback)
            display_legacy_result(result, user_message)


def display_multi_angle_result(result, user_message):
    """Display new multi-angle analysis format"""
    query = result.get("query", user_message)
    positive_view = result.get("正面观点", {})
    negative_view = result.get("反面观点/限制条件", {})
    conclusion = result.get("综合结论", "")
    confidence = result.get("置信度评估", {})
    recommendations = result.get("推荐阅读", [])
    cnki_urls = result.get("cnki_urls", {})
    total_found = result.get("total_found", 0)
    
    # Build response content for history
    response_content = f"""
### 📊 多角度事实分析

**查询:** {query}

---

#### ✅ 正面观点
{positive_view.get('summary', '无')}

#### ❌ 反面观点/限制条件
{negative_view.get('summary', '无')}

---

#### 📝 综合结论
{conclusion}

#### 🎯 置信度评估
- 整体可信度: {confidence.get('整体可信度', '未知')}
- 共识程度: {confidence.get('共识程度', '未知')}
- 推理说明: {confidence.get('推理说明', '无')}
"""
    
    # Add to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_content,
        "result": result
    })
    
    # Display result
    st.success("✅ 分析完成!")
    
    # Query
    st.markdown(f"### 📋 查询: **{query}**")
    st.markdown("---")
    
    # Positive view
    st.markdown("### ✅ 正面观点")
    st.markdown(f"**总结:** {positive_view.get('summary', '无')}")
    
    positive_evidence = positive_view.get('evidence', [])
    if positive_evidence:
        with st.expander("查看正面证据详情", expanded=False):
            for i, ev in enumerate(positive_evidence, 1):
                st.markdown(f"**证据 {i}** (强度: {ev.get('strength', '未知')})")
                st.markdown(f"- 主张: {ev.get('claim', '')}")
                st.markdown(f"- 来源: {ev.get('source', '')}")
                if ev.get('explanation'):
                    st.markdown(f"- 解释: {ev.get('explanation')}")
                st.markdown("")
    
    st.markdown("---")
    
    # Negative view
    st.markdown("### ❌ 反面观点/限制条件")
    st.markdown(f"**总结:** {negative_view.get('summary', '无')}")
    
    negative_evidence = negative_view.get('evidence', [])
    if negative_evidence:
        with st.expander("查看反面证据详情", expanded=False):
            for i, ev in enumerate(negative_evidence, 1):
                st.markdown(f"**证据 {i}** (强度: {ev.get('strength', '未知')})")
                st.markdown(f"- 主张: {ev.get('claim', '')}")
                st.markdown(f"- 来源: {ev.get('source', '')}")
                if ev.get('explanation'):
                    st.markdown(f"- 解释: {ev.get('explanation')}")
                st.markdown("")
    
    st.markdown("---")
    
    # Conclusion
    st.markdown("### 📝 综合结论")
    st.info(conclusion)
    
    st.markdown("---")
    
    # Confidence assessment
    st.markdown("### 🎯 置信度评估")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        overall = confidence.get('整体可信度', '未知')
        color = "green" if overall == "高" else "orange" if overall == "中" else "red"
        st.markdown(f"**整体可信度:** :{color}[{overall}]")
    
    with col2:
        consensus = confidence.get('共识程度', '未知')
        st.markdown(f"**共识程度:** {consensus}")
    
    with col3:
        reasoning = confidence.get('推理说明', '无')
        st.markdown(f"**推理说明:** {reasoning}")
    
    st.markdown("---")
    
    # Recommendations
    if recommendations:
        st.markdown("### 📚 推荐阅读")
        
        # 手动调整顺序：知网论文优先
        cnki_papers = [p for p in recommendations if p.get('relevance', '').startswith('知网')]
        pubmed_papers = [p for p in recommendations if p.get('link', '').startswith('https://pubmed.ncbi.nlm.nih.gov')]
        other_papers = [p for p in recommendations if not (p.get('relevance', '').startswith('知网') or p.get('link', '').startswith('https://pubmed.ncbi.nlm.nih.gov'))]
        
        # 排序：知网论文 -> PubMed论文 -> 其他来源
        sorted_papers = cnki_papers + pubmed_papers + other_papers
        
        for i, rec in enumerate(sorted_papers, 1):
            with st.container():
                st.markdown(f"**{i}. {rec.get('title', '')}**")
                # 检查是否是PubMed链接
                if rec.get('link', '').startswith('https://pubmed.ncbi.nlm.nih.gov'):
                    st.markdown(f"- 来源: 🇺🇸 PubMed")
                elif rec.get('relevance', '').startswith('知网'):
                    st.markdown(f"- 来源: 🇨🇳 知网")
                else:
                    st.markdown(f"- 来源: {rec.get('source', '')}")
                st.markdown(f"- 链接: [{rec.get('link', '')}]({rec.get('link', '')})")
                st.markdown(f"- 相关性: {rec.get('relevance', '')}")
                st.markdown("")
    
    # CNKI URLs
    if cnki_urls:
        st.markdown("### 🇨🇳 中文数据库搜索")
        st.markdown("点击以下链接在中文数据库中搜索相关论文：")
        col1, col2 = st.columns(2)
        with col1:
            if 'cnki' in cnki_urls:
                st.markdown(f"📖 [知网]({cnki_urls['cnki']})")
            if 'wanfang' in cnki_urls:
                st.markdown(f"📚 [万方]({cnki_urls['wanfang']})")
        with col2:
            if 'cqvip' in cnki_urls:
                st.markdown(f"🔍 [维普]({cnki_urls['cqvip']})")
            if 'baidu_xueshu' in cnki_urls:
                st.markdown(f"🔎 [百度学术]({cnki_urls['baidu_xueshu']})")


def display_legacy_result(result, user_message):
    """Display legacy format result (fallback)"""
    truth = result.get("truth")
    explanation = result.get("explanation", "无说明")
    source = result.get("source", "")
    confidence = result.get("confidence", 0)
    verdict = result.get("verdict", "inconclusive")
    evidence = result.get("evidence", [])
    
    # Determine verdict display
    if truth is True:
        emoji = "✅"
        verdict_text = "真实"
    elif truth is False:
        emoji = "❌"
        verdict_text = "虚假"
    elif verdict == "partially_true":
        emoji = "⚠️"
        verdict_text = "部分真实"
    else:
        emoji = "❓"
        verdict_text = "无法判断"
    
    # Display
    st.success(f"{emoji} 验证完成!")
    st.markdown(f"### {emoji} 结论: **{verdict_text}**")
    st.progress(confidence / 100)
    st.markdown(f"**置信度:** {confidence}%")
    st.markdown(f"**说明:** {explanation}")
    
    if source:
        st.markdown(f"**来源:** [{source}]({source})")


# Page configuration
st.set_page_config(
    page_title="SciTruth Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
    }
    .verdict-true {
        color: #10b981;
    }
    .verdict-false {
        color: #ef4444;
    }
    .verdict-unknown {
        color: #6b7280;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🔬 SciTruth Agent")
st.subheader("科学事实验证助手")
st.markdown("---")

# Check backend status
backend_running = check_backend_status()
if not backend_running:
    st.warning("⚠️ 后端服务未启动，请先运行 `python main.py` 启动后端服务")

# Main tabs
tab1, tab2, tab3 = st.tabs(["📝 事实核查", "📷 上传图片/视频", "📚 RAG文档问答"])

with tab1:
    # Text input form
    st.markdown("### 💬 输入要验证的说法")
    
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_area(
            "请输入要验证的说法",
            placeholder="例如：维生素C能预防新冠...",
            height=100,
            key="user_input_field"
        )
        
        # 期刊筛选选项
        filter_journals = st.checkbox(
            "📚 仅限顶级期刊",
            help="只返回Nature、Lancet、NEJM、JAMA、Cell、Science等知名期刊的论文"
        )
        
        submit_button = st.form_submit_button("🔍 验证", type="primary", use_container_width=True)
        
        if submit_button and user_input:
            if not backend_running:
                st.error("❌ 后端服务未启动，无法验证")
            else:
                # Add user message to history
                st.session_state.messages.append({
                    "role": "user",
                    "content": user_input
                })
                
                # Send request with loading animation
                with st.spinner("🔍 验证中...正在检索多个数据源..." + ("（仅限顶级期刊）" if filter_journals else "")):
                    result = send_message(user_input, filter_journals)
                
                # Display result
                display_result(result, user_input)
    
    # Display chat history
    if st.session_state.messages:
        st.markdown("---")
        st.markdown("### 📜 对话历史")
        
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

with tab2:
    # File upload form
    st.markdown("### 🖼️ 上传图片或视频进行谣言鉴别")
    
    with st.form("file_upload_form", clear_on_submit=True):
        st.markdown("支持格式: JPG, PNG, GIF, MP4, MOV, AVI 等")
        
        uploaded_file = st.file_uploader(
            "选择图片或视频文件",
            type=["jpg", "jpeg", "png", "gif", "bmp", "webp", "mp4", "mov", "avi", "mkv", "webm"],
            help="上传包含谣言信息的图片或视频，系统将自动分析并验证"
        )
        
        file_message = st.text_area(
            "附加说明（可选）",
            placeholder="例如：这个视频里说5G会传播新冠病毒...",
            height=80,
            key="file_message_field"
        )
        
        upload_button = st.form_submit_button("🖼️ 上传并验证", type="primary", use_container_width=True)
        
        if upload_button and uploaded_file is not None:
            if not backend_running:
                st.error("❌ 后端服务未启动，无法验证")
            else:
                # Show file preview
                if uploaded_file.type.startswith('image'):
                    st.image(uploaded_file, caption="上传的图片", width=300)
                else:
                    st.video(uploaded_file)
                    st.info("视频已上传，正在分析...")
                
                # Add user message to history
                file_info = f"📎 上传文件: {uploaded_file.name}"
                if file_message:
                    file_info += f"\n说明: {file_message}"
                
                st.session_state.messages.append({
                    "role": "user",
                    "content": file_info
                })
                
                # Send request with loading animation
                with st.spinner("🖼️ 正在分析文件内容并验证..."):
                    # Reset file position after preview
                    uploaded_file.seek(0)
                    result = send_multimodal_message(uploaded_file, file_message)
                
                # Display result
                display_result(result, file_info)

with tab3:
    # RAG Document QA Interface
    st.markdown("### 📚 RAG文档问答")
    st.markdown("上传您的资料文档，然后向Agent提问")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        # Document upload section
        st.markdown("#### 📤 上传文档")
        st.markdown("支持格式: .txt, .md, .json")
        
        with st.form("rag_upload_form"):
            rag_uploaded_files = st.file_uploader(
                "选择文档文件",
                type=["txt", "md", "json"],
                accept_multiple_files=True,
                help="可以同时上传多个文件"
            )
            upload_button = st.form_submit_button("📥 上传文档")
            
            if upload_button and rag_uploaded_files:
                if not backend_running:
                    st.error("❌ 后端服务未启动")
                else:
                    with st.spinner("正在上传文档..."):
                        success_count = 0
                        for file in rag_uploaded_files:
                            result = upload_rag_document(file)
                            if "error" not in result:
                                success_count += 1
                                st.success(f"✅ {file.name} 上传成功")
                            else:
                                st.error(f"❌ {file.name} 上传失败: {result.get('error', '')}")
                        st.info(f"共上传 {success_count}/{len(rag_uploaded_files)} 个文件")
        
        # List uploaded documents
        st.markdown("#### 📋 已上传文档")
        docs_result = list_rag_documents()
        
        if "error" in docs_result:
            st.warning("无法获取文档列表")
        else:
            docs = docs_result.get("documents", [])
            if docs:
                for doc in docs:
                    file_name = doc["metadata"].get("file_name", "未知")
                    st.markdown(f"- **{file_name}**")
                    st.markdown(f"  - 文档ID: `{doc['id'][:8]}...`")
                    st.markdown(f"  - 分块数: {doc['chunk_count']}")
            else:
                st.info("暂无上传的文档")
        
        # Action buttons
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("📝 总结所有文档"):
                if not backend_running:
                    st.error("❌ 后端服务未启动")
                else:
                    with st.spinner("正在总结..."):
                        result = rag_summarize()
                        if "error" in result:
                            st.error(f"❌ {result['error']}")
                        else:
                            st.session_state.rag_messages.append({
                                "role": "assistant",
                                "content": f"### 📝 文档总结\n\n{result['summary']}"
                            })
        
        with col_b:
            if st.button("🔬 分析研究假设"):
                if not backend_running:
                    st.error("❌ 后端服务未启动")
                else:
                    with st.spinner("正在分析假设..."):
                        result = rag_analyze_hypothesis()
                        if "error" in result:
                            st.error(f"❌ {result['error']}")
                        else:
                            st.session_state.rag_messages.append({
                                "role": "assistant",
                                "content": f"### 🔬 研究假设分析\n\n{result['analysis']}"
                            })
        
        if st.button("🗑️ 清空所有文档", type="secondary"):
            if not backend_running:
                st.error("❌ 后端服务未启动")
            else:
                result = clear_rag_documents()
                if result.get("success"):
                    st.success("✅ 已清空所有文档")
                    st.session_state.rag_messages = []
                else:
                    st.error("❌ 清空失败")
    
    with col2:
        # Q&A section
        st.markdown("#### 💬 向文档提问")
        
        with st.form("rag_qa_form", clear_on_submit=True):
            rag_query = st.text_area(
                "输入您的问题",
                placeholder="例如：维生素C对感冒有什么效果？\n\n或者：总结这几篇实验数据的假设",
                height=100
            )
            submit_qa = st.form_submit_button("🔍 提问", type="primary", use_container_width=True)
            
            if submit_qa and rag_query:
                if not backend_running:
                    st.error("❌ 后端服务未启动")
                else:
                    st.session_state.rag_messages.append({
                        "role": "user",
                        "content": rag_query
                    })
                    
                    with st.spinner("正在检索文档并回答..."):
                        result = rag_qa(rag_query)
                        
                        if "error" in result:
                            st.error(f"❌ {result['error']}")
                            answer_text = f"错误: {result['error']}"
                        else:
                            answer_text = f"### 📖 回答\n\n{result['answer']}"
                            if result.get("sources"):
                                answer_text += "\n\n### 📚 参考来源\n"
                                for source in result["sources"]:
                                    answer_text += f"- {source['file_name']}\n"
                            answer_text += f"\n\n**置信度:** {result.get('confidence', 0)}%"
                        
                        st.session_state.rag_messages.append({
                            "role": "assistant",
                            "content": answer_text
                        })
        
        # Display RAG chat history
        if st.session_state.rag_messages:
            st.markdown("---")
            st.markdown("#### 📜 问答历史")
            
            for msg in st.session_state.rag_messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])


# Sidebar
with st.sidebar:
    st.header("⚙️ 设置")
    
    # Session info
    st.markdown(f"**会话 ID:** `{st.session_state.session_id[:8]}...`")
    st.markdown(f"**对话数:** {len(st.session_state.messages)}")
    
    # Backend status
    st.divider()
    st.header("🔌 后端状态")
    if backend_running:
        st.success("✅ 后端运行中")
        st.markdown(f"地址: `{API_URL}`")
    else:
        st.error("❌ 后端未连接")
        st.markdown("请运行: `python main.py`")
    
    # New session button
    st.divider()
    if st.button("🔄 新建会话", type="secondary"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.rag_messages = []
        st.rerun()
    
    # Clear history button
    if st.button("🗑️ 清空历史"):
        st.session_state.messages = []
        st.session_state.rag_messages = []
        st.rerun()
    
    # Example queries
    st.divider()
    st.header("💡 使用示例")
    
    examples = [
        ("维生素C能预防新冠", "❌"),
        ("5G传播病毒", "❌"),
        ("口罩会导致缺氧", "❌"),
        ("抗生素可以治疗新冠", "❌"),
        ("新冠疫苗有效", "✅"),
    ]
    
    for example, expected in examples:
        col1, col2 = st.columns([4, 1])
        with col1:
            if st.button(example, key=f"example_{example}"):
                st.session_state.messages.append({
                    "role": "user",
                    "content": example
                })
                st.rerun()
        with col2:
            st.markdown(expected)
    
    # Data sources
    st.divider()
    st.header("📊 数据源")
    st.markdown("""
    - 📚 **本地辟谣库** (WHO/CDC权威机构)
    - 🔬 **PubMed API** (学术论文数据库)
    """)
    
    # Instructions
    st.divider()
    st.header("📖 使用说明")
    st.markdown("""
    1. 输入要验证的说法
    2. 点击"验证"按钮
    3. 系统自动检索多个数据源
    4. 显示验证结果和置信度
    """)


if __name__ == "__main__":
    st.info("请在终端运行: `streamlit run app/streamlit_app.py`")