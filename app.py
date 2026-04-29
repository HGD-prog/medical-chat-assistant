import os
import json
import streamlit as st

# ====================== 多用户永久记忆 ======================
USER_FILE = "users.json"

def load_users():
    if os.path.exists(USER_FILE):
        with open(USER_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USER_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

users = load_users()

# ====================== 页面 ======================
st.set_page_config(page_title="多用户智能医疗问诊", page_icon="🏥", layout="wide")

st.markdown("""
<style>
.stApp { background: #f5f9ff; }
.card { background:white; padding:20px; border-radius:16px; box-shadow:0 6px 20px rgba(0,0,0,0.07); margin-bottom:20px; }
</style>
""", unsafe_allow_html=True)

# ====================== 侧边栏：多用户系统 ======================
with st.sidebar:
    st.title("👥 多用户永久记忆")

    # 选择用户
    usernames = list(users.keys())
    selected_user = st.selectbox("选择当前用户", ["请选择"] + usernames)

    # 新建用户
    new_username = st.text_input("新建用户姓名")
    if st.button("➕ 创建用户") and new_username:
        if new_username not in users:
            users[new_username] = {
                "age": "",
                "medical_history": "",
                "allergies": ""
            }
            save_users(users)
            st.success(f"已创建用户：{new_username}")
            st.rerun()

    # 显示并编辑当前用户档案
    if selected_user and selected_user != "请选择":
        st.subheader(f"档案：{selected_user}")
        age = st.text_input("年龄", users[selected_user]["age"])
        med_hx = st.text_area("既往病史", users[selected_user]["medical_history"])
        allergy = st.text_input("过敏史", users[selected_user]["allergies"])

        if st.button("💾 保存当前用户档案"):
            users[selected_user] = {
                "age": age,
                "medical_history": med_hx,
                "allergies": allergy
            }
            save_users(users)
            st.success(f"✅ {selected_user} 的档案已永久保存！")

    st.divider()
    st.title("📚 医学知识库")
    from rag_service import rag_system
    uploaded_file = st.file_uploader("上传医学PDF")
    if uploaded_file:
        os.makedirs("pdfs", exist_ok=True)
        path = f"pdfs/{uploaded_file.name}"
        with open(path, "wb") as w:
            w.write(uploaded_file.read())
        rag_system.add_pdf(path)
        st.success("✅ 知识库已载入双引擎RAG")

# ====================== 主界面 ======================
st.markdown("<h1 style='text-align:center'>🏥 多用户智能医疗问诊系统</h1>", unsafe_allow_html=True)
st.markdown("✅ 阿里云API | 双引擎RAG | 多用户永久记忆", unsafe_allow_html=True)
st.warning("⚠️ 本系统仅供健康参考，不替代执业医师诊断")
st.divider()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🧠 智能问诊（带用户记忆）")

    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("请描述症状…")
    if user_input and selected_user and selected_user != "请选择":
        info = (f"患者：{selected_user}，年龄：{users[selected_user]['age']}，"
                f"病史：{users[selected_user]['medical_history']}，"
                f"过敏：{users[selected_user]['allergies']}")
        from rag_service import rag_system
        prompt = rag_system.build_prompt(f"{info}\n问题：{user_input}")

        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.spinner("思考中…"):
            from model_service import medical_text_consult
            reply = medical_text_consult(prompt, st.session_state.chat_history)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.chat_message("assistant").write(reply)
    st.markdown("</div>")

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🖼️ 报告/影像解读")
    img_file = st.file_uploader("上传化验单/CT/报告", type=["jpg","png","jpeg"])
    if img_file:
        os.makedirs("temp", exist_ok=True)
        img_path = f"temp/{img_file.name}"
        with open(img_path, "wb") as w:
            w.write(img_file.read())
        st.image(img_path, width=300)
        question = st.text_input("问题：", "帮我解读这份报告")
        if st.button("🧬 智能分析"):
            from model_service import medical_image_consult
            res = medical_image_consult(img_path, question)
            st.info(res)
            os.remove(img_path)
    st.markdown("</div>")

if st.button("🗑️ 清空对话"):
    st.session_state.chat_history = []
    st.rerun()