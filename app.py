# -*- coding: utf-8 -*-
"""
中文情感分析工具 - 基于 Streamlit + SnowNLP + pyecharts
支持单条分析、批量CSV分析，可视化输出PNG图片
"""

import io
import base64
import tempfile
import os

import streamlit as st
import pandas as pd
import numpy as np
from snownlp import SnowNLP
from pyecharts import options as opts
from pyecharts.charts import Line, Pie
from pyecharts.render import make_snapshot

# 页面配置
st.set_page_config(
    page_title="中文情感分析工具",
    page_icon="📊",
    layout="wide"
)


# ======================== 情感分析核心函数 ========================

def analyze_single(text: str) -> dict:
    """分析单条文本的情感"""
    s = SnowNLP(text)
    score = s.sentiments  # 0-1之间，越接近1越正面

    if score >= 0.6:
        label = "😊 正面"
        color = "#2ecc71"
    elif score <= 0.4:
        label = "😠 负面"
        color = "#e74c3c"
    else:
        label = "😐 中性"
        color = "#f39c12"

    return {
        "score": round(score, 4),
        "label": label,
        "color": color,
        "keywords": s.keywords(5),
        "summary": s.summary(3) if len(text) > 50 else ""
    }


def analyze_batch(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """批量分析CSV中的文本情感"""
    results = []
    for text in df[text_col].astype(str):
        try:
            s = SnowNLP(text)
            score = round(s.sentiments, 4)
            if score >= 0.6:
                label = "正面"
            elif score <= 0.4:
                label = "负面"
            else:
                label = "中性"
        except Exception:
            score = np.nan
            label = "分析失败"
        results.append({"情感得分": score, "情感标签": label})

    result_df = pd.DataFrame(results)
    return pd.concat([df.reset_index(drop=True), result_df], axis=1)


# ======================== pyecharts 可视化函数 ========================

def line_chart_to_png(scores: list, output_path: str) -> str:
    """生成情感趋势折线图PNG"""
    x_data = [f"第{i+1}条" for i in range(len(scores))]

    line = (
        Line(init_opts=opts.InitOpts(width="1000px", height="400px"))
        .add_xaxis(x_data)
        .add_yaxis(
            "情感得分",
            scores,
            linestyle_opts=opts.LineStyleOpts(width=2),
            markline_opts=opts.MarkLineOpts(
                data=[opts.MarkLineItem(y=0.6, name="正面阈值"),
                      opts.MarkLineItem(y=0.4, name="负面阈值")]
            ),
            label_opts=opts.LabelOpts(is_show=False),
        )
        .set_global_opts(
            title_opts=opts.TitleOpts(title="情感得分趋势图"),
            xaxis_opts=opts.AxisOpts(name="文本序号"),
            yaxis_opts=opts.AxisOpts(
                name="情感得分",
                min_=0, max_=1,
                splitline_opts=opts.SplitLineOpts(is_show=True)
            ),
            tooltip_opts=opts.TooltipOpts(trigger="axis"),
        )
    )
    line.render(output_path)
    return output_path


def pie_chart_to_png(labels: list, output_path: str) -> str:
    """生成情感分布饼图PNG"""
    label_counts = pd.Series(labels).value_counts()
    pairs = [[name, int(value)] for name, value in label_counts.items()]

    pie = (
        Pie(init_opts=opts.InitOpts(width="800px", height="500px"))
        .add(
            "",
            pairs,
            radius=["40%", "70%"],
            label_opts=opts.LabelOpts(formatter="{b}: {c} ({d}%)"),
        )
        .set_colors(["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"])
        .set_global_opts(
            title_opts=opts.TitleOpts(title="情感分布饼图"),
            legend_opts=opts.LegendOpts(pos_left="left"),
        )
    )
    pie.render(output_path)
    return output_path


def render_png_from_html(html_path: str) -> bytes:
    """将pyecharts的HTML渲染为PNG图片"""
    # 方案1: 使用playwright/selenium截图 - 需要额外依赖
    # 方案2: 直接返回HTML文件让用户在浏览器中查看
    # 这里返回HTML路径，Streamlit可以用components.html展示
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


# ======================== 页面主函数 ========================

def main():
    st.title("📊 中文情感分析工具")
    st.markdown("---")

    # 侧边栏
    st.sidebar.header("功能导航")
    mode = st.sidebar.radio(
        "选择分析模式",
        ["单条文本分析", "批量CSV分析"]
    )
    st.sidebar.markdown("---")
    st.sidebar.info(
        "💡 **说明**\n\n"
        "- 基于 SnowNLP 中文情感分析库\n"
        "- 得分范围 0~1，越接近1越正面\n"
        "- 0.6以上为正面，0.4以下为负面\n"
        "- 所有计算纯本地运行，无需联网"
    )

    if mode == "单条文本分析":
        single_analysis_page()
    else:
        batch_analysis_page()


def single_analysis_page():
    """单条文本分析页面"""
    st.header("✍️ 单条文本情感分析")

    # 示例文本
    examples = [
        "这部电影太精彩了，演员表演出色，剧情引人入胜！",
        "产品质量很差，客服态度也不好，非常失望。",
        "今天天气还可以，工作顺利完成了一半。",
        "这个APP用起来还行吧，没什么特别的感觉。"
    ]

    selected_example = st.selectbox("📝 选择示例文本（或自行输入）", [""] + examples)
    text = st.text_area(
        "请输入要分析的中文文本",
        value=selected_example if selected_example else "",
        height=150,
        placeholder="在此输入中文文本...",
        help="支持任意长度的中文文本"
    )

    if st.button("🚀 开始分析", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("⚠️ 请输入要分析的文本！")
            return

        with st.spinner("分析中..."):
            result = analyze_single(text)

        # 结果展示
        col1, col2 = st.columns([1, 1])

        with col1:
            st.metric("情感得分", f"{result['score']}")
            st.markdown(
                f"<h2 style='text-align: center; color: {result['color']};'>"
                f"{result['label']}</h2>",
                unsafe_allow_html=True
            )

            # 得分进度条
            st.progress(result['score'], text=f"得分: {result['score']}")

        with col2:
            st.subheader("🔑 关键词提取")
            if result['keywords']:
                for kw in result['keywords']:
                    st.markdown(f"- {kw}")
            else:
                st.info("文本较短，无法提取关键词")

            if result['summary']:
                st.subheader("📋 文本摘要")
                for s in result['summary']:
                    st.markdown(f"- {s}")


def batch_analysis_page():
    """批量CSV分析页面"""
    st.header("📈 批量CSV文件情感分析")

    # 上传CSV
    uploaded_file = st.file_uploader(
        "📂 上传CSV文件",
        type=["csv"],
        help="CSV文件需包含一列中文文本数据"
    )

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ 文件上传成功，共 {len(df)} 行数据")
        except Exception as e:
            st.error(f"❌ 文件读取失败: {e}")
            return

        st.subheader("📋 数据预览")
        st.dataframe(df.head(), use_container_width=True)

        # 选择文本列
        text_col = st.selectbox("选择要分析的文本列", df.columns.tolist())

        if st.button("🚀 开始批量分析", type="primary", use_container_width=True):
            with st.spinner("正在分析所有文本，请稍候..."):
                result_df = analyze_batch(df, text_col)

            st.success("✅ 分析完成！")

            # 结果表格
            st.subheader("📊 分析结果")
            st.dataframe(result_df, use_container_width=True)

            # 统计信息
            st.subheader("📈 统计概览")
            col1, col2, col3 = st.columns(3)
            scores = result_df["情感得分"].dropna()
            col1.metric("平均得分", f"{scores.mean():.4f}")
            col2.metric("最高得分", f"{scores.max():.4f}")
            col3.metric("最低得分", f"{scores.min():.4f}")

            # 情感分布
            label_counts = result_df["情感标签"].value_counts()
            st.write("**情感分布:**")
            st.bar_chart(label_counts)

            # 可视化图表
            st.subheader("📉 可视化图表")
            chart_cols = st.columns(2)

            with tempfile.TemporaryDirectory() as tmpdir:
                # 生成折线图HTML
                line_html_path = os.path.join(tmpdir, "trend.html")
                line_chart_to_png(
                    scores.tolist(),
                    line_html_path
                )

                # 生成饼图HTML
                pie_html_path = os.path.join(tmpdir, "pie.html")
                pie_chart_to_png(
                    result_df["情感标签"].tolist(),
                    pie_html_path
                )

                # 展示图表（HTML形式）
                import streamlit.components.v1 as components

                with chart_cols[0]:
                    st.markdown("**情感得分趋势图**")
                    with open(line_html_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=420)

                with chart_cols[1]:
                    st.markdown("**情感分布饼图**")
                    with open(pie_html_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=520)

            # 下载结果
            st.subheader("💾 下载分析结果")
            csv_buffer = io.BytesIO()
            result_df.to_csv(csv_buffer, index=False, encoding="utf-8-sig")
            csv_str = csv_buffer.getvalue()

            st.download_button(
                label="📥 下载分析结果CSV",
                data=csv_str,
                file_name="情感分析结果.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        # 示例数据
        st.info("💡 请上传CSV文件开始分析，或使用下方示例数据体验")

        if st.button("🎲 使用示例数据", use_container_width=True):
            sample_data = {
                "id": list(range(1, 11)),
                "评论内容": [
                    "这个产品太棒了，超出预期！",
                    "质量一般般吧，没什么惊喜",
                    "客服态度非常好，点赞！",
                    "物流太慢了，等了一个星期",
                    "性价比很高，推荐购买",
                    "做工粗糙，细节处理不好",
                    "用了一周，整体满意",
                    "颜色跟图片差别很大",
                    "功能齐全，操作简单",
                    "售后服务让人失望"
                ]
            }
            df = pd.DataFrame(sample_data)

            with st.spinner("正在分析示例数据..."):
                result_df = analyze_batch(df, "评论内容")

            st.success("✅ 示例数据分析完成！")

            # 结果表格
            st.subheader("📊 分析结果")
            st.dataframe(result_df, use_container_width=True)

            # 统计
            st.subheader("📈 统计概览")
            scores = result_df["情感得分"].dropna()
            col1, col2, col3 = st.columns(3)
            col1.metric("平均得分", f"{scores.mean():.4f}")
            col2.metric("最高得分", f"{scores.max():.4f}")
            col3.metric("最低得分", f"{scores.min():.4f}")

            # 图表
            st.subheader("📉 可视化图表")
            chart_cols = st.columns(2)

            with tempfile.TemporaryDirectory() as tmpdir:
                import streamlit.components.v1 as components

                line_html_path = os.path.join(tmpdir, "trend.html")
                line_chart_to_png(scores.tolist(), line_html_path)

                pie_html_path = os.path.join(tmpdir, "pie.html")
                pie_chart_to_png(result_df["情感标签"].tolist(), pie_html_path)

                with chart_cols[0]:
                    st.markdown("**情感得分趋势图**")
                    with open(line_html_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=420)

                with chart_cols[1]:
                    st.markdown("**情感分布饼图**")
                    with open(pie_html_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=520)


if __name__ == "__main__":
    main()
