
import streamlit as st
from dotenv import load_dotenv, find_dotenv
import os

from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import Chroma

from zhipuai_embedding import ZhipuAIEmbeddings
from zhipuai_llm import ZhipuaiLLM

# 加载环境变量（ZHIPUAI_API_KEY 等）
_ = load_dotenv(find_dotenv())

# -------------------- 初始化向量数据库 --------------------
@st.cache_resource
def get_vectordb():
    embedding = ZhipuAIEmbeddings()
    # 使用绝对路径，你也可以根据实际情况改为相对路径，如 './data_base/vector_db/chroma'
    persist_directory = r'C:\Users\Administrator\llm-universe\data_base\vector_db\chroma'
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding
    )
    return vectordb

# -------------------- 初始化智谱 LLM --------------------
@st.cache_resource
def get_llm():
    return ZhipuaiLLM(
        model="glm-5.2",
        temperature=0,
        api_key=os.environ["ZHIPUAI_API_KEY"]
    )

# -------------------- 不带历史的检索问答链 --------------------
def get_qa_chain(question: str):
    vectordb = get_vectordb()
    llm = get_llm()
    template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答案。
最多使用三句话。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
{context}
问题: {question}
"""
    QA_CHAIN_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    result = qa_chain({"query": question})
    return result["result"]

# -------------------- 带历史记录的检索问答链 --------------------
def get_chat_qa_chain(question: str, memory: ConversationBufferMemory):
    vectordb = get_vectordb()
    llm = get_llm()
    retriever = vectordb.as_retriever()
    qa = ConversationalRetrievalChain.from_llm(
        llm,
        retriever=retriever,
        memory=memory
    )
    result = qa({"question": question})
    return result["answer"]

# -------------------- 普通对话（无检索） --------------------
def get_plain_answer(question: str):
    llm = get_llm()
    return llm.invoke(question)

# -------------------- Streamlit 界面 --------------------
st.title('🦜🔗 动手学大模型应用开发 - 知识库助手')

# 对话模式选择
selected_method = st.radio(
    "你想选择哪种模式进行对话？",
    ["None", "qa_chain", "chat_qa_chain"],
    captions=[
        "不使用检索问答的普通模式",
        "不带历史记录的检索问答模式",
        "带历史记录的检索问答模式"
    ]
)

# 初始化对话历史（仅用于前端展示）
if 'messages' not in st.session_state:
    st.session_state.messages = []

# 当选择带记忆模式时，初始化或获取 memory
if selected_method == "chat_qa_chain":
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 用户输入
if prompt := st.chat_input("请输入你的问题（例如：什么是南瓜书？）"):
    # 保存用户消息并显示
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.spinner("正在思考..."):
        try:
            if selected_method == "None":
                answer = get_plain_answer(prompt)
            elif selected_method == "qa_chain":
                answer = get_qa_chain(prompt)
            elif selected_method == "chat_qa_chain":
                answer = get_chat_qa_chain(prompt, st.session_state.memory)
        except Exception as e:
            answer = f"出错了：{str(e)}"

    # 显示回答并保存
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
