"""
SciTruth Agent - Streamlit Frontend
"""
import streamlit as st
import requests
import uuid

# API endpoint
API_URL = "http://localhost:8000"

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


def send_message(message):
    """Send message to API and get result directly"""
    response = requests.post(
        f"{API_URL}/chat",
        json={
            "session_id": st.session_state.session_id,
            "message": message
        }
    )
    return response.json()


# Page config
st.set_page_config(
    page_title="SciTruth Agent",
    page_icon="🔬",
    layout="wide"
)

# Header
st.title("🔬 SciTruth Agent")
st.subheader("科学事实验证助手")
st.markdown("输入一个说法，我来帮你验证真假！")

# Chat container
chat_container = st.container()

# Display messages
with chat_container:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# User input
if prompt := st.chat_input("请输入要验证的说法..."):
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Display user message immediately
    with chat_container:
        with st.chat_message("user"):
            st.markdown(prompt)
    
    # Send to API and show loading
    with chat_container:
        with st.chat_message("assistant"):
            with st.spinner("🔍 正在检索中...请稍候"):
                result = send_message(prompt)
            
            # Process result
            truth = result.get("truth")
            explanation = result.get("explanation", "")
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
            elif verdict == "error":
                emoji = "🔴"
                verdict_text = "错误"
            else:
                emoji = "❓"
                verdict_text = "无法判断"
            
            # Display result
            st.markdown(f"### {emoji} 结论: **{verdict_text}**")
            st.markdown(f"**置信度:** {confidence}%")
            st.markdown(f"**说明:** {explanation}")
            
            if source:
                st.markdown(f"**来源:** [{source}]({source})")
            
            # Display evidence
            if evidence:
                st.markdown("---")
                st.markdown("**相关证据:**")
                for ev in evidence[:3]:
                    ev_type = ev.get("type", "")
                    if ev_type == "local_myth":
                        st.markdown(f"- 📚 **本地辟谣库**: {ev.get('claim', '')}")
                        st.markdown(f"  - {ev.get('explanation', '')}")
                    elif ev_type == "pubmed":
                        st.markdown(f"- 🔬 **PubMed**: {ev.get('title', '')[:80]}...")
                        if ev.get("url"):
                            st.markdown(f"  - [查看原文]({ev.get('url')})")
                    elif ev_type == "wikipedia":
                        st.markdown(f"- 📖 **Wikipedia**: {ev.get('title', '')}")
                        if ev.get("url"):
                            st.markdown(f"  - [查看原文]({ev.get('url')})")
            
            # Build response content for history
            response_content = f"""
{emoji} **结论: {verdict_text}**

**置信度:** {confidence}%

**说明:** {explanation}

**来源:** {source if source else '无'}
"""
            
            st.session_state.messages.append({
                "role": "assistant",
                "content": response_content
            })

# Sidebar
with st.sidebar:
    st.header("会话信息")
    st.markdown(f"**会话 ID:** `{st.session_state.session_id[:8]}...`")
    st.markdown(f"**消息数:** {len(st.session_state.messages)}")
    
    if st.button("🔄 新建会话"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    st.header("使用示例")
    examples = [
        "维生素C能预防新冠",
        "5G传播病毒",
        "口罩会导致缺氧",
        "抗生素可以治疗新冠"
    ]
    
    for example in examples:
        if st.button(example):
            st.session_state.messages.append({
                "role": "user",
                "content": example
            })
            st.rerun()

    st.divider()
    
    st.header("数据源")
    st.markdown("""
    - 📚 本地辟谣库
    - 📖 Wikipedia API
    - 🔬 PubMed API
    """)
    
    st.divider()
    
    st.header("API 状态")
    try:
        status = requests.get(f"{API_URL}/").json()
        st.success(f"✅ 后端运行中")
    except:
        st.error("❌ 后端未连接")