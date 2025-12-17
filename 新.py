import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date
from calendar import monthrange

# ===================== 1. 頁面設定 =====================
st.set_page_config(page_title="全方位績效分析", layout="wide")
st.title("業務績效分析")

try:
    import openpyxl
except ImportError:
    st.error("❌ 缺少套件：openpyxl，請執行 pip install openpyxl")
    st.stop()

# ===================== 2. 工具函式 =====================
def parse_date_robust(v):
    if pd.isna(v): return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime)): return v.date()
    if isinstance(v, date): return v
    s = str(v).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        try: return datetime.strptime(digits[:8], "%Y%m%d").date()
        except: pass
    if len(digits) >= 6:
        try: return datetime.strptime(digits[:6] + "01", "%Y%m%d").date()
        except: pass
    try: return pd.to_datetime(v).date()
    except: return pd.NaT

def int_to_yw(v):
    if pd.isna(v): return (np.nan, np.nan)
    v = int(v)
    return v // 100, v % 100

def weeks_diff(y1, w1, y2, w2):
    if pd.isna(y1) or pd.isna(w1) or pd.isna(y2) or pd.isna(w2): return np.nan
    try:
        d1 = date.fromisocalendar(int(y1), int(w1), 1)
        d2 = date.fromisocalendar(int(y2), int(w2), 1)
        return int((d2 - d1).days // 7)
    except: return np.nan

def iso_year_week(d):
    if pd.isna(d): return (np.nan, np.nan)
    iso = d.isocalendar()
    return (int(iso[0]), int(iso[1]))

def yw_to_int(y, w):
    if pd.isna(y) or pd.isna(w): return np.nan
    try: return int(f"{int(y)}{int(w):02d}")
    except: return np.nan

# ===================== 3. 核心運算 =====================

@st.cache_data
def process_data_final(file, threshold_x_error):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        st.error(f"讀取失敗: {e}")
        st.stop()
        
    colmap = {
        "SALES_NAME": "SALES_NAME",
        "PRODUCT_NAME": "PRODUCT_NAME",
        "AREA_NAME": "AREA_NAME",
        "PP_GROUP_ID": "PP_GROUP_ID",
        "DONE_DATE": "DONE_YEAR_MON" if "DONE_YEAR_MON" in df.columns else "DONE_DATE",
        "BFC_QTY": "BFC_QTY",
        "SHIPMENT_QTY": "SHIPMENT_QTY",
    }
    
    dfn = pd.DataFrame()
    for t, s in colmap.items():
        if s in df.columns: dfn[t] = df[s]
        else: dfn[t] = np.nan
            
    dfn["BFC_QTY"] = pd.to_numeric(dfn["BFC_QTY"], errors="coerce").fillna(0)
    dfn["SHIPMENT_QTY"] = pd.to_numeric(dfn["SHIPMENT_QTY"], errors="coerce")
    dfn["DONE_DATE"] = dfn["DONE_DATE"].apply(parse_date_robust)
    
    done_yw = dfn["DONE_DATE"].apply(iso_year_week)
    dfn["DONE_YW"] = [yw_to_int(y, w) for y, w in done_yw]
    
    df_cleaned = dfn[~dfn["SHIPMENT_QTY"].isna() & ~dfn["DONE_YW"].isna()].copy()
    df_cleaned.sort_values(["DONE_YW", "DONE_DATE"], inplace=True)
    
    GROUP_KEYS = ["SALES_NAME", "PRODUCT_NAME", "AREA_NAME", "PP_GROUP_ID"]
    if df_cleaned["PP_GROUP_ID"].isna().all(): GROUP_KEYS.remove("PP_GROUP_ID")
    
    latest = df_cleaned.drop_duplicates(subset=GROUP_KEYS + ["DONE_YW"], keep="last").copy()
    
    pred = latest["BFC_QTY"].astype(float)
    act = latest["SHIPMENT_QTY"].astype(float)
    latest["ABS_PCT_ERR"] = np.where(act==0, np.nan, (pred-act).abs()/act)
    latest["ACCURACY_SCORE"] = (1 - latest["ABS_PCT_ERR"]).clip(0, 1)

    def calc_metrics(g):
        g = g.sort_values("DONE_YW")
        if g.empty: return pd.Series()

        start_yw = g.iloc[0]["DONE_YW"]
        sy, sw = int_to_yw(start_yw)
        actual_qty = g.iloc[-1]["SHIPMENT_QTY"]
        final_forecast = g.iloc[-1]["BFC_QTY"]
        version_count = len(g)
        
        # 1. 製造指標
        bx = np.nan
        if actual_qty > 0:
            x_mask = g["ABS_PCT_ERR"] <= threshold_x_error
            if x_mask.any():
                f = g.loc[x_mask].iloc[0]
                fy, fw = int_to_yw(f["DONE_YW"])
                bx = weeks_diff(sy, sw, fy, fw)
        
        final_acc_pct = 0.0
        if actual_qty > 0:
            err = abs(final_forecast - actual_qty) / actual_qty
            final_acc_pct = max(0.0, 1.0 - err)

        # 2. 採購指標 (嚴格加權)
        weighted_score = 0.0
        score_breakdown = {"p1":0, "p2":0, "p3":0}
        
        if actual_qty > 0:
            scores = g["ACCURACY_SCORE"].values
            p1 = scores[0:8]
            p2 = scores[8:16]
            p3 = scores[16:]
            
            s1 = np.mean(p1) if len(p1) > 0 else 0.0
            s2 = np.mean(p2) if len(p2) > 0 else 0.0
            s3 = np.mean(p3) if len(p3) > 0 else 0.0
            
            w1, w2, w3 = 0.7, 0.2, 0.1
            weighted_score = (s1 * w1) + (s2 * w2) + (s3 * w3)
            score_breakdown = {"p1":s1, "p2":s2, "p3":s3}

        return pd.Series({
            "實際銷量": actual_qty,
            "最終預測": final_forecast,
            "版本總數": version_count,
            "反應速度X": bx,
            "最終準確率Y": final_acc_pct,
            "加權準確率_採購": weighted_score,
            "P1得分": score_breakdown["p1"],
            "P2得分": score_breakdown["p2"],
            "P3得分": score_breakdown["p3"]
        })

    summary = latest.groupby(GROUP_KEYS, dropna=False).apply(calc_metrics).reset_index()
    return summary, df_cleaned

# ===================== 4. 介面呈現 =====================

uploaded_file = st.file_uploader("📂 請上傳 Excel 檔案", type=['xlsx', 'csv'])

if uploaded_file is not None:
    # 側邊欄設定
    st.sidebar.header("分析視角")
    view_mode = st.sidebar.radio("請選擇模式", ["1. 製造視角 (反應速度)", "2. 採購視角 (加權準確)"])
    
    st.sidebar.markdown("---")
    st.sidebar.header("參數設定")
    
    # 參數設定區 (製造與採購分開設定，但都有 X 和 Y 的門檻)
    if view_mode.startswith("1"):
        cutoff_x = st.sidebar.slider("反應速度門檻 (週)", 4, 20, 8)
        cutoff_y = st.sidebar.slider("最終準確率門檻 (%)", 50, 100, 80) / 100.0
        thr_error = st.sidebar.number_input("誤差認定 (0.2=20%)", 0.05, 0.5, 0.2)
    else:
        cutoff_weighted = st.sidebar.slider("採購加權分數門檻 (%)", 50, 100, 75) / 100.0
        cutoff_y_proc = st.sidebar.slider("最終準確率門檻 (%)", 50, 100, 80) / 100.0
        thr_error = 0.2

    with st.spinner('運算中...'):
        df_res, df_raw = process_data_final(uploaded_file, thr_error)
        
    # 篩選
    st.sidebar.markdown("---")
    st.sidebar.subheader("篩選資料")
    
    all_areas = sorted(df_res["AREA_NAME"].astype(str).unique())
    sel_area = st.sidebar.multiselect("地區", all_areas)
    df_s1 = df_res[df_res["AREA_NAME"].isin(sel_area)] if sel_area else df_res
    
    avail_sales = sorted(df_s1["SALES_NAME"].astype(str).unique())
    sel_sales = st.sidebar.multiselect("業務", avail_sales)
    df_s2 = df_s1[df_s1["SALES_NAME"].isin(sel_sales)] if sel_sales else df_s1
    
    if "PP_GROUP_ID" in df_res.columns:
        avail_groups = sorted(df_s2["PP_GROUP_ID"].astype(str).unique())
        sel_group = st.sidebar.multiselect("產品群組", avail_groups)
        df_s3 = df_s2[df_s2["PP_GROUP_ID"].isin(sel_group)] if sel_group else df_s2
    else: df_s3 = df_s2
        
    avail_prod = sorted(df_s3["PRODUCT_NAME"].astype(str).unique())
    sel_prod = st.sidebar.multiselect("產品", avail_prod)
    df_show = df_s3[df_s3["PRODUCT_NAME"].isin(sel_prod)] if sel_prod else df_s3

    # ================= 視角邏輯與圖表 =================
    
    # 互動容器
    detail_container = st.container()

    if view_mode.startswith("1"):
        # === 製造視角 ===
        st.subheader("🏭 製造視角：反應速度 vs 最終準確率")
        
        # 藍色說明框 (Generic)
        st.info("""
        **📊 圖表定義說明：**
        * **X 軸 (反應速度)**：計算業務花了幾週才將預測誤差縮小到 20% 以內。**越左邊 (週數越少) 代表反應越快**。
        * **Y 軸 (最終準確率)**：計算出貨當下，預測量與實際量的相符程度。**越上面 (100%) 代表越準**。
        * **目標**：落在**左上角** (反應快 + 結果準)。
        """)
        
        def get_quad_mfg(row):
            x, y = row["反應速度X"], row["最終準確率Y"]
            x_pass = (pd.notna(x) and x <= cutoff_x)
            y_pass = (y >= cutoff_y)
            if x_pass and y_pass: return "1.黃金區 (快且準)"
            elif not x_pass and y_pass: return "2.保守區 (慢但準)"
            elif x_pass and not y_pass: return "3.賭徒區 (快但不準)"
            else: return "4.問題區 (慢且不準)"
            
        df_show["所屬象限"] = df_show.apply(get_quad_mfg, axis=1)
        max_x = max(df_show["反應速度X"].max(), 20)
        if pd.isna(max_x): max_x=20
        df_show["Plot_X"] = df_show["反應速度X"].fillna(max_x + 2)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="最終準確率Y", color="所屬象限",
            hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量"],
            color_discrete_map={"1.黃金區 (快且準)": "green", "2.保守區 (慢但準)": "orange", "3.賭徒區 (快但不準)": "purple", "4.問題區 (慢且不準)": "red"},
            labels={"Plot_X": "反應速度 (週)", "最終準確率Y": "最終準確率 (%)"}
        )
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_y, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終準確率 (%) -> 越上越好")

    else:
        # === 採購視角 ===
        st.subheader("🛒 採購視角：初期加權準確度 vs 最終準確率")
        
        # 藍色說明框 (Generic)
        st.info("""
        **📊 圖表定義說明：**
        * **X 軸 (採購加權分數)**：依時間階段給分。前 8 週佔 70% 權重。**越右邊 (分數高) 代表初期越準**。
        * **Y 軸 (最終準確率)**：出貨當下的準確度。**越上面 (100%) 代表最後有達成**。
        * **四象限解讀**：
            * ↗️ **右上 **：初期準 (採購愛)，最後也準 (業績好)。
            * ↖️ **左上 **：初期不準 (庫存風險高)，但最後修準了。
            * ↘️ **右下**：初期很準 (料買了)，最後卻不準 (不出貨)。-> **容易造成呆滯庫存**。
        """)
        
        def get_quad_proc(row):
            w_score = row["加權準確率_採購"]
            f_score = row["最終準確率Y"]
            
            x_pass = (w_score >= cutoff_weighted)
            y_pass = (f_score >= cutoff_y_proc)
            
            if x_pass and y_pass: return "A.  (初期準+最後準)"
            elif not x_pass and y_pass: return "B.  (初期錯+最後準)"
            elif x_pass and not y_pass: return "C.  (初期準+最後錯)"
            else: return "D.  (全錯)"
            
        df_show["評分等級"] = df_show.apply(get_quad_proc, axis=1)
        
        fig = px.scatter(
            df_show, x="加權準確率_採購", y="最終準確率Y", color="評分等級",
            hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量", "版本總數"],
            color_discrete_map={
                "A.  (初期準+最後準)": "green", 
                "B.  (初期錯+最後準)": "orange",
                "C.  (初期準+最後錯)": "red",
                "D.  (全錯)": "gray"
            },
            labels={"加權準確率_採購": "採購加權分數 (前8週權重高)", "最終準確率Y": "出貨準確率"}
        )
        
        # 加上兩條紅虛線
        fig.add_vline(x=cutoff_weighted, line_dash="dash", line_color="red", annotation_text=f"X及格={int(cutoff_weighted*100)}%")
        fig.add_hline(y=cutoff_y_proc, line_dash="dash", line_color="red", annotation_text=f"Y及格={int(cutoff_y_proc*100)}%")
        
        fig.update_xaxes(range=[0, 1.1], tickformat=".0%", title="採購加權分數 (越右越好)")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終出貨準確率 (越上越好)")

    # 顯示圖表
    selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun")
    
    # ================= 點擊後的鑽取分析 (Drill Down) =================
    if selection and len(selection["selection"]["points"]) > 0:
        point_idx = selection["selection"]["points"][0]["point_index"]
        selected_row = df_show.iloc[point_idx]
        
        sel_sales = selected_row["SALES_NAME"]
        sel_prod = selected_row["PRODUCT_NAME"]
        sel_actual = selected_row["實際銷量"]
        
        st.markdown("---")
        st.subheader(f"🔍 深度診斷：{sel_sales} - {sel_prod}")
        
        col1, col2 = st.columns([2, 1])
        
        # 左邊：永遠顯示走勢圖 (對兩個視角都有用)
        with col1:
            history_df = df_raw[
                (df_raw["SALES_NAME"] == sel_sales) & 
                (df_raw["PRODUCT_NAME"] == sel_prod)
            ].copy()
            
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(
                x=history_df["DONE_DATE"], y=history_df["BFC_QTY"],
                mode='lines+markers', name='預測量', line=dict(color='orange', width=3)
            ))
            fig_hist.add_trace(go.Scatter(
                x=history_df["DONE_DATE"], y=[sel_actual]*len(history_df),
                mode='lines', name='實際出貨量', line=dict(color='green', dash='dash')
            ))
            fig_hist.update_layout(title="預測版本演變史", xaxis_title="預測日期", yaxis_title="數量")
            st.plotly_chart(fig_hist, use_container_width=True)
            
        # 右邊：根據視角顯示不同資訊
        with col2:
            if view_mode.startswith("1"):
                # 製造視角：只顯示簡單指標
                st.markdown("### 📊 關鍵指標")
                st.metric("反應速度 (週)", f"{selected_row['反應速度X']:.0f} 週" if pd.notna(selected_row['反應速度X']) else "未達標")
                st.metric("最終準確率", f"{selected_row['最終準確率Y']:.1%}")
                st.info("左圖顯示了該案子每週的預測變化。")
                
            else:
                # 採購視角：顯示詳細成績單
                st.markdown("### 📝 採購評分成績單")
                p1 = selected_row["P1得分"]
                p2 = selected_row["P2得分"]
                p3 = selected_row["P3得分"]
                fw = selected_row["加權準確率_採購"]
                
                st.metric("總加權分數", f"{fw:.1%}")
                st.divider()
                st.write(f"**前 8 週 (權重70%)**: {p1:.1%}")
                st.progress(p1)
                st.write(f"**9~16週 (權重20%)**: {p2:.1%}")
                st.progress(p2)
                st.write(f"**17週後 (權重10%)**: {p3:.1%}")
                st.progress(p3)
                
                if p1 == 0:
                    st.error("⚠️ 前期分數掛蛋！嚴重影響採購備料。")
            
    # 明細表
    st.markdown("---")
    st.subheader("📋 資料明細")
    df_table = df_show.drop(columns=["Plot_X", "所屬象限", "評分等級", "P1得分", "P2得分", "P3得分"], errors="ignore").copy()
    for c in ["最終準確率Y", "加權準確率_採購"]:
        df_table[c] = df_table[c].apply(lambda x: f"{x:.1%}")
    st.dataframe(df_table, use_container_width=True)

else:
    st.info("請上傳 Excel 檔案")