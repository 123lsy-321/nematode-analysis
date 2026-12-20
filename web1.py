import streamlit as st
import cv2
import numpy as np
import pandas as pd

st.set_page_config(page_title="线虫脂肪含量智能分析", layout="wide")

# ================== 侧边栏参数微调 ==================
with st.sidebar:
    st.header("参数微调")
    thresh_value = st.slider("线虫身体边界阈值 (灰度)", 150, 250, 200)
    st.info("如果透明边缘包不全，请调低该数值。")

# ================== 自定义 CSS 样式 ==================
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    html, body, [class*="css"] {
        font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif;
    }

    /* ===== 封面横幅 ===== */
    .hero-banner {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 45%, #2c5364 100%);
        border-radius: 20px;
        padding: 48px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(15,32,39,0.35);
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        top: -60px; right: -60px;
        width: 240px; height: 240px;
        background: radial-gradient(circle, rgba(64,224,160,0.25), transparent 70%);
        border-radius: 50%;
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        bottom: -80px; left: 30%;
        width: 260px; height: 260px;
        background: radial-gradient(circle, rgba(240,84,84,0.18), transparent 70%);
        border-radius: 50%;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(64,224,160,0.15);
        color: #40e0a0;
        font-size: 13px;
        letter-spacing: 2px;
        padding: 6px 16px;
        border-radius: 20px;
        border: 1px solid rgba(64,224,160,0.4);
        margin-bottom: 16px;
    }
    .hero-banner h1.hero-title {
        color: #ffffff !important;
        font-size: 44px !important;
        font-weight: 800 !important;
        margin: 0 0 14px 0 !important;
        letter-spacing: 1px !important;
        line-height: 1.3 !important;
        text-shadow: 0 2px 8px rgba(0,0,0,0.5) !important;
    }
    .hero-banner p.hero-subtitle {
        color: #eaf2f8 !important;
        font-size: 18px !important;
        margin: 0 !important;
        max-width: 640px !important;
        line-height: 1.8 !important;
        text-shadow: 0 1px 4px rgba(0,0,0,0.4) !important;
    }
    .hero-stats {
        margin-top: 28px;
        display: flex;
        gap: 40px;
    }
    .hero-stat-num {
        color: #5cf3b8;
        font-size: 20px;
        font-weight: 700;
        text-shadow: 0 1px 4px rgba(0,0,0,0.3);
    }
    .hero-stat-label {
        color: #c9d6e2;
        font-size: 14px;
        text-shadow: 0 1px 3px rgba(0,0,0,0.3);
    }

    /* ===== 侧边栏美化 ===== */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f5f7fa 0%, #e8eef5 100%);
    }

    /* ===== 美化“开始分析”按钮 ===== */
    div.stButton > button {
        background: linear-gradient(135deg, #1e4d8f, #2c6fbb);
        color: white;
        border-radius: 30px;
        border: none;
        padding: 12px 40px;
        font-size: 18px;
        font-weight: 600;
        transition: 0.3s;
        display: block;
        margin: 20px auto;
        box-shadow: 0 4px 14px rgba(30,77,143,0.3);
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #153a6b, #1e4d8f);
        box-shadow: 0 6px 20px rgba(30,77,143,0.45);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# ================== 初始化状态 ==================
if 'analyze_clicked' not in st.session_state:
    st.session_state['analyze_clicked'] = False
if 'last_uploaded_file' not in st.session_state:
    st.session_state['last_uploaded_file'] = None

# ================== 页面顶部封面横幅 ==================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">AI · IMAGE ANALYSIS</div>
    <h1 class="hero-title">🧬 线虫脂肪含量智能分析系统</h1>
    <p class="hero-subtitle">
        基于显微图像与计算机视觉算法，自动识别线虫身体轮廓，<br>
        量化脂肪红染区域占比，一键生成可导出的统计报告。
    </p>
    <div class="hero-stats">
        <div>
            <div class="hero-stat-num">🔍 自动轮廓提取</div>
            <div class="hero-stat-label">灰度阈值 + 形态学闭运算</div>
        </div>
        <div>
            <div class="hero-stat-num">🎨 HSV 颜色分割</div>
            <div class="hero-stat-label">精准定位脂肪红染区域</div>
        </div>
        <div>
            <div class="hero-stat-num">📊 批量统计导出</div>
            <div class="hero-stat-label">多图对比 · CSV 一键下载</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# 1. 文件上传组件
uploaded_files = st.file_uploader("📤 请在这里上传线虫显微图片 (支持多选)",
                                  type=['tif', 'tiff', 'jpg', 'jpeg', 'png'],
                                  accept_multiple_files=True,
                                  key="file_uploader")

# 2. 上传完成提示（核心新增逻辑）
if uploaded_files:
    # 如果用户刚上传了文件，或者当前上传的文件跟上次分析的文件不一样
    current_files = [f.name for f in uploaded_files]
    if st.session_state.get('last_uploaded_file') != current_files:
        st.success(f"✅ 文件上传完成！当前已选择 {len(uploaded_files)} 张图片，请点击下方【开始分析】按钮启动分析。")

# 3. 开始分析按钮及校验逻辑
if st.button("🚀 开始分析", key="analyze_btn"):
    if uploaded_files:
        st.session_state['analyze_clicked'] = True
        st.session_state['last_uploaded_file'] = [f.name for f in uploaded_files]
    else:
        # 未上传文件时的提醒
        st.warning("⚠️ 请先上传图片文件，再点击开始分析！")

# ================== 核心计算逻辑 ==================
if uploaded_files and st.session_state['analyze_clicked']:
    current_files = [f.name for f in uploaded_files]

    # 如果用户换了文件，重置状态
    if current_files != st.session_state['last_uploaded_file']:
        st.session_state['analyze_clicked'] = False
        st.info("💡 检测到您更换了图片，请重新点击【开始分析】按钮。")
    else:
        st.markdown("---")
        results_data = []

        with st.spinner('正在分析中，请稍候...'):
            for uploaded_file in uploaded_files:
                file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

                if img is None:
                    results_data.append({
                        "文件名": uploaded_file.name,
                        "身体面积(像素)": 0,
                        "红色面积(像素)": 0,
                        "红色占比(%)": "0%（图片解码失败）"
                    })
                    continue

                # 1. 提取身体掩膜
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, mask_body_raw = cv2.threshold(gray, thresh_value, 255, cv2.THRESH_BINARY_INV)

                kernel = np.ones((7, 7), np.uint8)
                mask_body_closed = cv2.morphologyEx(mask_body_raw, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(mask_body_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if not contours:
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                             caption=f"原图（未检测到线虫，可调低侧边栏阈值重试）: {uploaded_file.name}",
                             width="stretch")
                    results_data.append({
                        "文件名": uploaded_file.name,
                        "身体面积(像素)": 0,
                        "红色面积(像素)": 0,
                        "红色占比(%)": "0%（未检测到线虫）"
                    })
                    continue

                largest_contour = max(contours, key=cv2.contourArea)
                mask_body = np.zeros_like(mask_body_closed)
                cv2.drawContours(mask_body, [largest_contour], -1, 255, -1)

                # 2. 提取红色区域
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                lower1, upper1 = np.array([0, 50, 50]), np.array([10, 255, 255])
                lower2, upper2 = np.array([170, 50, 50]), np.array([180, 255, 255])
                mask_red_raw = cv2.inRange(hsv, lower1, upper1) + cv2.inRange(hsv, lower2, upper2)
                mask_final_red = cv2.bitwise_and(mask_red_raw, mask_red_raw, mask=mask_body)

                pixels_body = np.count_nonzero(mask_body)
                pixels_red = np.count_nonzero(mask_final_red)
                ratio = (pixels_red / pixels_body) * 100 if pixels_body > 0 else 0

                # 3. 可视化
                vis_img = img.copy()
                cv2.drawContours(vis_img, [largest_contour], -1, (0, 255, 0), 2)  # 绿框
                vis_img[mask_final_red > 0] = [0, 0, 255]  # 红色标记
                vis_img_rgb = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)

                results_data.append({
                    "文件名": uploaded_file.name,
                    "身体面积(像素)": pixels_body,
                    "红色面积(像素)": pixels_red,
                    "红色占比(%)": f"{ratio:.2f}%"
                })

                # 4. 原图与处理结果并排对比
                original_img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                col1, col2 = st.columns(2)
                with col1:
                    st.image(original_img_rgb, caption=f"原图: {uploaded_file.name}", width="stretch")
                with col2:
                    st.image(vis_img_rgb, caption=f"处理结果（绿框=身体轮廓，红=脂肪区域）: {uploaded_file.name}", width="stretch")
                st.metric(label=f"{uploaded_file.name} - 红色占比", value=f"{ratio:.2f}%")

        if results_data:
            st.markdown("---")
            st.subheader("📋 数据统计示例")
            df = pd.DataFrame(results_data)
            st.dataframe(df)

            csv_data = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
            st.download_button(
                label="📥 一键下载全部统计数据 (CSV)",
                data=csv_data,
                file_name="area_analysis_results.csv",
                mime="text/csv"
            )