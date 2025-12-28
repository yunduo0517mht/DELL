import streamlit as st
from langchain.document_loaders import PyMuPDFLoader
from openai import embeddings
from streamlit import container

from loadllm import Loadllm
# from streamlit_chat import message
import tempfile
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import ConversationaRetrievalChain
from langchain.text_splitter import RecursiveCharacterTextSplitter

from networks.study.RAG项目 import template, retriever, response
from networks.text_9_修改GAT权重 import output

DB_FAISS_PATH='vectorstore/db_faiss'
class FileIngestor:
    def __init__(self,uploaded_file):
        self.uploaded_file = uploaded_file
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    def handlefileandingest(self):
        with template.NamedTemporaryFile(delete=False) as tmp_file:
            tmp_file.write(self.uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        loader = PyMuPDFLoader(file_path=tmp_file_path)
        pages = loader.load()
        data = self.text_splitter.split_documents(pages)
        embeddings = HuggingFaceEmbeddings(
            model_name = 'bge-large-zh-v1.5',
            model_kwargs={"device":'cuda'},
            encode_kwargs={'normalize_embeddings':True}
        )
        db = FAISS.from_documents(data,embeddings)
        db.save_local(DB_FAISS_PATH)
        llm = Loadllm.load_llm()
        chain = ConversationaRetrievalChain..from_llm(llm=llm,retriever=db.as_retriever())

        def conversational_chat(query):
            retsult = chain({"question":query,
                             "chat_history":st.session_state['history']})
            st.session_state['history'].append((query,retsult["answer"]))
            return retsult["answer"]

        if 'history' not in st.session_state:
            st.session_state['history']=[]
        if 'generated' not in st.session_state:
            st.session_state['generated']=["Hello ! Ask me(yi-chat-6b about "+ self.uploaded_file.name]
        if'past' not in st.session_state:
            st.session_state['past'] = ["Hey !"]
        response_container = st.container()
        container=st.container()
        with container:
            with st.form(key='my_form',clear_on_submit=True):
                user_input = st.text_input("Query:",placeholder = "Talk to PDF data",key ='input')
                submit_button = st.form_submit_button(label='Send')
            if submit_button and user_input:
                output = conversational_chat(user_input)
                st.session_state['past'].append(user_input)
                st.session_state['generation'].append(output)
        if st.session_state['generation']:
            with response_container:
                for i in range(len(st.session_state['generated'])):
                    message(st.session_state["past"][i],is_user=True,
                    key=str(i)+'_user',avatar_style = "big-smile")
                    message(st.session_state["generated"][i],
                    key=str(i), avatar_style="thumbs")




