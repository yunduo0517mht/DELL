import streamlit as st
import PyPDF2
from io import BytesIO

from networks.study.main import model_path

# 设置页面标题
st.title("PDF 文件上传和查看")

# 文件上传功能
uploaded_file = st.file_uploader("选择一个 PDF 文件", type=["pdf"])

if uploaded_file is not None:
    # 读取上传的文件
    # 使用 BytesIO 将文件读取为流
    with BytesIO(uploaded_file.read()) as pdf_file:
        # 创建 PDF 阅读器
        reader = PyPDF2.PdfReader(pdf_file)

        # 显示 PDF 文件的页数
        number_of_pages = len(reader.pages)
        st.write(f"PDF 文件的页数: {number_of_pages}")

        # 显示每一页的文本
        for page_num in range(number_of_pages):
            page = reader.pages[page_num]
            text = page.extract_text()
            st.write(f"--- 页 {page_num + 1} ---")
            st.write(text)

