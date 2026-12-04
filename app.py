"""
MFI-O2O — Demo luận văn: Multi-Agent tự động hóa đối soát & phân tích hiệu quả chi phí marketing O2O.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.evaluation import compare_table, per_type
from core.llm import DEFAULT_MODEL, LLMClient
from core.reconciliation import baseline
from core.schemas import ERROR_LABEL_VI
from core.supervisor import load_sample_inputs, run

st.set_page_config(page_title="MFI-O2O Multi-Agent", page_icon="📊", layout="wide")
DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "sample"
if not (SAMPLE / "ground_truth.csv").exists():   # lần chạy đầu trên Streamlit Cloud: tự sinh dữ liệu mẫu (~1 giây)
    from data_gen.generate import generate
    with st.spinner("Đang sinh dữ liệu mẫu lần đầu…"):
        generate(SAMPLE, 42)
DATASETS = {"Dữ liệu mẫu (giả lập 100%, có đáp án)": SAMPLE,
            "Dữ liệu bán thực (ads thật đã ẩn danh + phần còn lại giả lập, có đáp án)": DATA / "semireal"}
DATASETS = {k: v for k, v in DATASETS.items() if (v / "ground_truth.csv").exists()}
ss = st.session_state


def fmt_vnd(x: float) -> str:
    if abs(x) >= 1e9:
        return f"{x/1e9:,.2f} tỷ"
    if abs(x) >= 1e6:
        return f"{x/1e6:,.1f} tr"
    return f"{x:,.0f}đ"


def secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:  # noqa: BLE001
        return os.getenv(name, default)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 📊 MFI-O2O")
    st.caption("Multi-Agent đối soát & phân tích chi phí marketing Online–Offline")
    page = st.radio("Màn hình", ["🏠 Tổng quan", "📊 Bose (BigQuery)", "1️⃣ Dữ liệu đầu vào", "2️⃣ Đối soát", "3️⃣ Hiệu quả O2O",
                                 "4️⃣ Khuyến nghị", "🧪 Đánh giá"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Cấu hình LLM (OpenRouter)**")
    # KHÔNG bao giờ đưa key trong Secrets vào ô nhập (người xem có thể bấm 👁 để đọc)
    secret_key = secret("OPENROUTER_API_KEY")
    if secret_key:
        st.caption("🔐 Đã có key trong Secrets (được ẩn hoàn toàn).")
        own = st.text_input("Dùng key khác (tùy chọn)", value="", type="password")
        key = (own or secret_key).strip()
    else:
        key = st.text_input("API key", value="", type="password",
                            help="Hoặc lưu trong Secrets của Streamlit Cloud để không phải nhập lại.")
    model = st.text_input("Model", value=secret("OPENROUTER_MODEL", DEFAULT_MODEL))
    use_llm = st.toggle("Dùng LLM để suy luận", value=bool(key),
                        help="Tắt: agent dùng bộ suy luận luật dự phòng (chạy offline, không tốn phí).")
    st.caption("Chế độ hiện tại: " + ("🧠 LLM" if use_llm and key else "⚙️ Rule reasoner (offline)"))
    if key and st.button("🔌 Kiểm tra kết nối LLM"):
        import requests
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=30,
                              headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "max_tokens": 5,
                                    "messages": [{"role": "user", "content": "ping"}]})
            if r.ok:
                st.success(f"Kết nối OK (HTTP {r.status_code})")
            else:
                st.error(f"HTTP {r.status_code}: {r.text[:300]}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Lỗi mạng: {str(e)[:300]}")


def make_llm():
    return LLMClient(api_key=key, model=model) if (use_llm and key) else None


def run_pipeline(inputs: dict, label: str, data_dir: Path | None = None):
    llm = make_llm()
    with st.status("Supervisor đang điều phối các agent…", expanded=True) as s:
        st.write("📥 Data Ingestion Agent: đọc & chuẩn hóa dữ liệu")
        res = run(inputs, llm)
        for t in res.get("trace", []):
            st.write(f"✅ {t['node']} — {t['seconds']}s")
        s.update(label="Hoàn tất", state="complete")
    ss["res"], ss["llm_stats"], ss["data_label"] = res, (llm.stats if llm else None), label
    ss["data_dir"] = data_dir
    ss["review"] = {}
    ss.pop("chat", None)


def need_result() -> dict | None:
    if "res" not in ss:
        st.info("Chưa có kết quả. Vào **🏠 Tổng quan** bấm *Chạy với dữ liệu mẫu*, hoặc tải dữ liệu ở **1️⃣ Dữ liệu đầu vào**.")
        return None
    if ss["res"].get("halt_reason"):
        st.error("⛔ Supervisor dừng luồng: " + ss["res"]["halt_reason"])
        return None
    return ss["res"]


# ================================================================== PAGES
if page == "🏠 Tổng quan":
    st.title("Hệ thống Multi-Agent đối soát & phân tích hiệu quả chi phí marketing O2O")
    st.markdown(
        "Demo cho luận văn thạc sĩ MIS — **Mai Xuân An**, ĐH Bách Khoa TP.HCM. "
        "Bối cảnh: thương hiệu tai nghe cao cấp *(đã ẩn danh: BRANDX)* chạy 6 tài khoản quảng cáo "
        "(3 Meta, 1 TikTok, 2 Google), bán online và tại 3 cửa hàng.")
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fillcolor="#EEF2FF"];
 S [label="START", shape=circle, fillcolor="#E5E7EB"]; E [label="END", shape=circle, fillcolor="#E5E7EB"];
 I [label="Data Ingestion Agent\\nCSV/Excel ads · PDF hóa đơn\\nPydantic validate"];
 R [label="Financial Reconciliation Agent\\nPhát hiện → LLM chẩn đoán\\n(self-correction)"];
 A [label="Marketing ROI Analytics Agent\\nKhớp O2O: UTM · Voucher · SĐT"];
 P [label="Supervisor Agent\\nTổng hợp & khuyến nghị"];
 H [label="Human-in-the-Loop\\nhàng chờ duyệt", fillcolor="#FEF3C7"];
 S -> I -> R -> A -> P -> E; I -> H [label="lỗi dữ liệu", style=dashed]; R -> H [label="tin cậy < 0.7", style=dashed]; H -> E;
}""")
    c1, c2 = st.columns([1, 2])
    with c1:
        ds = st.selectbox("Bộ dữ liệu", list(DATASETS))
        if st.button("▶️ Chạy với dữ liệu mẫu", type="primary", width="stretch"):
            run_pipeline(load_sample_inputs(DATASETS[ds]), ds, DATASETS[ds])
    with c2:
        st.caption("Dữ liệu mẫu: 12 tháng (12/2025–11/2026), 7.300 dòng ads, 70 hóa đơn PDF, sao kê, "
                   "đơn online, giao dịch POS, lead — có cài sẵn các lỗi đối soát và bảng đáp án để đo độ chính xác.")
    if "res" in ss and not ss["res"].get("halt_reason"):
        r = ss["res"]; b = r["blended"]; rc = r["recon"]
        st.success(f"Đang xem: **{ss['data_label']}**")
        k = st.columns(5)
        k[0].metric("Tổng chi quảng cáo", fmt_vnd(b["spend"]))
        k[1].metric("ROAS xác minh (O2O)", f"{b['verified_roas']:.2f}")
        k[2].metric("ROAS nền tảng tự báo", f"{b['platform_roas']:.2f}",
                    f"{b['platform_roas']/b['verified_roas']-1:+.0%} so với thực tế", delta_color="inverse")
        k[3].metric("Ca chênh lệch", len(rc))
        k[4].metric("Cần con người duyệt", int(rc["needs_review"].sum()))
        st.markdown(r["summary"])

elif page == "📊 Bose (BigQuery)":
    from core import bq
    from core.bose_page import render
    render(bq, fmt_vnd)

elif page == "1️⃣ Dữ liệu đầu vào":
    st.header("1. Tải dữ liệu & Data Ingestion Agent")
    st.markdown("Tải file export từ nền tảng (header gốc, không cần sửa). Agent tự nhận diện nền tảng, dòng tiêu đề, "
                "ánh xạ cột tiếng Anh/tiếng Việt, chuẩn hóa số & ngày, và báo dòng lỗi. "
                "**Tên file ads = mã tài khoản** (vd. `META_1.csv`).")
    with st.form("upload"):
        a = st.file_uploader("Báo cáo ads (CSV/Excel, nhiều file)", type=["csv", "xlsx", "xls"], accept_multiple_files=True)
        i = st.file_uploader("Hóa đơn nền tảng (PDF, nhiều file)", type=["pdf"], accept_multiple_files=True)
        st.caption("Các bảng dưới đây không bắt buộc — để trống sẽ dùng bảng mẫu giả lập (store/POS/sao kê).")
        cols = st.columns(5)
        extra = {}
        for col, (k, label) in zip(cols, [("bank", "Sao kê"), ("online", "Đơn online"), ("pos", "POS"),
                                          ("leads", "Lead"), ("vouchers", "Voucher")]):
            extra[k] = col.file_uploader(label, type=["csv"], key=f"up_{k}")
        go_btn = st.form_submit_button("▶️ Chạy pipeline với dữ liệu đã tải", type="primary")
    if go_btn:
        if not a:
            st.warning("Cần ít nhất 1 file báo cáo ads.")
        else:
            base_in = load_sample_inputs(SAMPLE)
            inputs = {"ads": [(f.name, f.getvalue()) for f in a],
                      "invoices": [(f.name, f.getvalue()) for f in (i or [])]}
            for k2, f in extra.items():
                inputs[k2] = f.getvalue() if f else base_in[k2]
            inputs["check_payments"] = extra["bank"] is not None
            if not extra["bank"]:
                st.info("Không có sao kê thật → bỏ qua bước khớp thanh toán. Doanh thu O2O dùng bảng mẫu nên ROAS xác minh "
                        "chỉ mang tính minh họa. Muốn đủ luồng, tạo bộ *bán thực* bằng `generate.py --from-ads`.")
            run_pipeline(inputs, "Dữ liệu tải lên")
    if "res" in ss:
        rep = ss["res"].get("ingest_report", {})
        st.subheader("Báo cáo đọc dữ liệu")
        ads_rep = pd.DataFrame([{"File": r["file"], "Nền tảng": r["platform"], "Tài khoản": r["account_id"],
                                 "Dòng header": r["header_row"] + 1, "Dòng vào": r["rows_in"], "Dòng hợp lệ": r["rows_ok"],
                                 "Cột đã ánh xạ": ", ".join(f"{k}→{v}" for k, v in r["mapping"].items()),
                                 "Lỗi": " | ".join(r["errors"][:3])} for r in rep.get("ads", [])])
        st.dataframe(ads_rep, width="stretch", hide_index=True)
        inv_rep = pd.DataFrame(rep.get("invoices", []))
        if not inv_rep.empty:
            c = st.columns(3)
            c[0].metric("Hóa đơn PDF", len(inv_rep))
            c[1].metric("Trích xuất bằng regex / LLM",
                        f"{(inv_rep['method'] == 'regex').sum()} / {(inv_rep['method'] == 'llm').sum()}")
            c[2].metric("Thất bại", int(inv_rep["error"].notna().sum()))
            with st.expander("Hóa đơn đã trích xuất"):
                st.dataframe(ss["res"]["invoices"], width="stretch", hide_index=True)
        if "ads" in ss["res"] and not ss["res"]["ads"].empty:
            with st.expander("Xem 200 dòng ads đã chuẩn hóa"):
                st.dataframe(ss["res"]["ads"].head(200), width="stretch", hide_index=True)

elif page == "2️⃣ Đối soát":
    r = need_result()
    if r:
        st.header("2. Financial Reconciliation Agent")
        rc = r["recon"].copy()
        rc["Trạng thái"] = rc.apply(lambda x: ss["review"].get(x.case_id, "⏳ Chờ duyệt" if x.needs_review else "✅ Tự động"), axis=1)
        k = st.columns(4)
        k[0].metric("Ca luồng chi phí", int((rc.flow == "cost").sum()))
        k[1].metric("Ca luồng doanh thu", int((rc.flow == "revenue").sum()))
        k[2].metric("Tổng tiền chênh (giá trị tuyệt đối)", fmt_vnd(rc["amount_diff"].abs().sum()))
        k[3].metric("Chờ con người duyệt", int((rc["Trạng thái"] == "⏳ Chờ duyệt").sum()))
        c1, c2 = st.columns([1, 1])
        with c1:
            g = rc.groupby("label_vi").size().reset_index(name="Số ca").sort_values("Số ca")
            st.plotly_chart(px.bar(g, x="Số ca", y="label_vi", orientation="h", title="Ca chênh lệch theo nguyên nhân",
                                   labels={"label_vi": ""}), width="stretch")
        with c2:
            src = rc["source"].value_counts().reset_index()
            src.columns = ["Nguồn chẩn đoán", "Số ca"]
            st.plotly_chart(px.pie(src, names="Nguồn chẩn đoán", values="Số ca", hole=.5,
                                   title="Ai chẩn đoán (LLM / tự sửa / luật dự phòng)"), width="stretch")
        f1, f2 = st.columns(2)
        flow = f1.multiselect("Luồng", ["cost", "revenue"], default=["cost", "revenue"])
        only_review = f2.toggle("Chỉ hiện ca cần duyệt")
        view = rc[rc.flow.isin(flow)]
        if only_review:
            view = view[view.needs_review]
        st.dataframe(view[["case_id", "flow", "key", "label_vi", "amount_diff", "confidence", "explanation",
                           "suggested_action", "source", "Trạng thái"]].rename(columns={
            "key": "Đối tượng", "label_vi": "Nguyên nhân", "amount_diff": "Chênh lệch (đ)", "confidence": "Độ tin cậy",
            "explanation": "Giải thích", "suggested_action": "Đề xuất xử lý", "source": "Nguồn"}),
            width="stretch", hide_index=True,
            column_config={"Độ tin cậy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                           "Chênh lệch (đ)": st.column_config.NumberColumn(format="%,.0f")})
        st.subheader("🧑‍💼 Hàng chờ Human-in-the-Loop")
        queue = rc[rc.needs_review]
        if queue.empty:
            st.success("Không có ca nào cần duyệt.")
        for x in queue.itertuples():
            with st.expander(f"{x.case_id} · {x.key} · {x.label_vi} · {x.amount_diff:,.0f}đ · {ss['review'].get(x.case_id, 'chờ duyệt')}"):
                st.write(x.explanation)
                st.caption("Đề xuất: " + x.suggested_action)
                st.json(json.loads(x.evidence))
                b1, b2, b3 = st.columns(3)
                if b1.button("Chấp nhận chẩn đoán", key=f"ok_{x.case_id}"):
                    ss["review"][x.case_id] = "👍 Đã duyệt"; st.rerun()
                if b2.button("Mở ticket với nền tảng", key=f"tk_{x.case_id}"):
                    ss["review"][x.case_id] = "🎫 Đã mở ticket"; st.rerun()
                if b3.button("Bác bỏ", key=f"no_{x.case_id}"):
                    ss["review"][x.case_id] = "👎 Bác bỏ"; st.rerun()
        with st.expander("Bảng đối chiếu chi tiêu báo cáo ↔ hóa đơn theo tháng"):
            rep = r["ads"].groupby(["account_id", "period"])["spend"].sum().rename("Chi tiêu báo cáo")
            inv = r["invoices"].set_index(["account_id", "period"])[["invoice_no", "ad_spend", "adjustment", "subtotal", "total"]]
            t = pd.concat([rep, inv], axis=1).reset_index()
            t["Chênh (subtotal − báo cáo)"] = t["subtotal"] - t["Chi tiêu báo cáo"]
            st.dataframe(t, width="stretch", hide_index=True)

elif page == "3️⃣ Hiệu quả O2O":
    r = need_result()
    if r:
        st.header("3. Marketing ROI Analytics Agent — hiệu quả hợp nhất Online + Offline")
        b, m, tr, sales = r["blended"], r["acc_metrics"], r["trend"], r["sales"]
        k = st.columns(5)
        k[0].metric("Chi quảng cáo", fmt_vnd(b["spend"]))
        k[1].metric("Doanh thu quy về ads", fmt_vnd(b["revenue_attributed"]))
        k[2].metric("…trong đó từ cửa hàng", fmt_vnd(b["offline_attributed"]))
        k[3].metric("ROAS xác minh", f"{b['verified_roas']:.2f}")
        k[4].metric("MER (tổng DT / tổng chi)", f"{b['mer']:.2f}")
        accs = st.multiselect("Tài khoản", sorted(m.account_id), default=sorted(m.account_id))
        mm = m[m.account_id.isin(accs)]
        fig = go.Figure()
        on_r = mm.online_revenue / mm.spend
        fig.add_bar(name="ROAS nền tảng tự báo", x=mm.account_id, y=mm.platform_roas, marker_color="#CBD5E1", offsetgroup="p")
        fig.add_bar(name="ROAS xác minh – online", x=mm.account_id, y=on_r, marker_color="#4F46E5", offsetgroup="v")
        fig.add_bar(name="ROAS xác minh – offline", x=mm.account_id, y=mm.offline_revenue / mm.spend, base=on_r,
                    marker_color="#F59E0B", offsetgroup="v")
        fig.update_layout(barmode="group", title="Nền tảng nói gì vs thực tế sau khi khớp O2O", yaxis_title="ROAS")
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns([2, 1])
        with c1:
            t = tr[tr.account_id.isin(accs)]
            st.plotly_chart(px.line(t, x="period", y="verified_roas", color="account_id", markers=True,
                                    title="ROAS xác minh theo tháng", labels={"period": "", "verified_roas": "ROAS"}),
                            width="stretch")
        with c2:
            mmeth = sales.groupby(["channel_type", "match_method"])["amount"].sum().reset_index()
            st.plotly_chart(px.sunburst(mmeth, path=["channel_type", "match_method"], values="amount",
                                        title="Doanh thu theo cách khớp"), width="stretch")
        st.dataframe(mm[["account_id", "platform", "spend", "online_revenue", "offline_revenue", "verified_roas",
                         "platform_roas", "inflation_gap", "offline_share", "new_customers", "cac", "ctr", "cpc"]],
                     width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%,.0f") for c in
                                    ["spend", "online_revenue", "offline_revenue", "cac", "cpc"]} |
                                   {c: st.column_config.NumberColumn(format="%.2f") for c in ["verified_roas", "platform_roas"]} |
                                   {c: st.column_config.NumberColumn(format="percent") for c in ["inflation_gap", "offline_share", "ctr"]})

elif page == "4️⃣ Khuyến nghị":
    r = need_result()
    if r:
        st.header("4. Supervisor Agent — khuyến nghị cho C-level / Marketer")
        st.markdown(r["summary"])
        recs = pd.DataFrame(r["recs"])
        st.dataframe(recs, width="stretch", hide_index=True,
                     column_config={"change_pct": st.column_config.NumberColumn("Thay đổi %", format="%+d%%"),
                                    "verified_roas": st.column_config.NumberColumn("ROAS xác minh", format="%.2f"),
                                    "platform_roas": st.column_config.NumberColumn("ROAS nền tảng", format="%.2f"),
                                    "trend_3m": st.column_config.NumberColumn("Xu hướng 3 tháng", format="%+.2f")})
        st.subheader("💬 Hỏi đáp trên dữ liệu")
        llm = make_llm()
        if not llm:
            st.info("Nhập OpenRouter API key ở thanh bên và bật LLM để dùng hỏi đáp.")
        else:
            ss.setdefault("chat", [])
            for role, msg in ss["chat"]:
                st.chat_message(role).markdown(msg)
            q = st.chat_input("Ví dụ: Tài khoản nào nên cắt ngân sách và vì sao?")
            if q:
                st.chat_message("user").markdown(q)
                ctx = {"blended": {k2: round(float(v), 2) for k2, v in r["blended"].items()},
                       "accounts": r["acc_metrics"].round(3).to_dict("records"),
                       "monthly": r["trend"][["account_id", "period", "spend", "verified_revenue", "verified_roas"]].round(2).to_dict("records"),
                       "discrepancies": r["recon"][["key", "label_vi", "amount_diff", "confidence", "needs_review"]].to_dict("records"),
                       "recommendations": r["recs"]}
                sys_p = ("Bạn là trợ lý phân tích tài chính-marketing. Chỉ trả lời dựa trên dữ liệu JSON; nếu dữ liệu không có "
                         "thì nói rõ. Trả lời tiếng Việt, ngắn gọn, dẫn số liệu. Tiền tệ VND.\n\nDỮ LIỆU:\n"
                         + json.dumps(ctx, ensure_ascii=False, default=str))
                hist = "\n".join(f"{a}: {b2}" for a, b2 in ss["chat"][-6:])
                try:
                    ans = llm.chat(sys_p, (hist + "\nuser: " + q) if hist else q, temperature=0.2)
                except Exception as e:  # noqa: BLE001
                    ans = f"⚠️ Gọi LLM lỗi: {e}"
                st.chat_message("assistant").markdown(ans)
                ss["chat"] += [("user", q), ("assistant", ans)]

elif page == "🧪 Đánh giá":
    r = need_result()
    if r:
        st.header("🧪 Đánh giá: Multi-Agent vs Pipeline rule-based")
        gt_path = (ss.get("data_dir") or Path("/nonexistent")) / "ground_truth.csv"
        if gt_path.exists():
            gt = pd.read_csv(gt_path)
            base = baseline(r["ads"], r["invoices"], r["bank"], r["pos"])
            ct = compare_table(r["recon"], base, gt)
            st.dataframe(ct, width="stretch", hide_index=True)
            fig = px.bar(ct, x="Mức đánh giá", y="F1", color="Pipeline", barmode="group", text="F1",
                         title="F1-score theo mức đánh giá")
            st.plotly_chart(fig, width="stretch")
            st.caption("Baseline khớp chính xác tuyệt đối: bắt đủ lỗi (recall cao) nhưng báo động giả rất nhiều do chênh "
                       "lệch làm tròn và chuyển khoản thiếu mã; không phân biệt được nguyên nhân.")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Theo từng loại lỗi**")
                pt = per_type(r["recon"], gt)
                pt["Nguyên nhân"] = pt["error_type"].map(ERROR_LABEL_VI)
                st.dataframe(pt[["Nguyên nhân", "số ca đáp án", "agent bắt đúng"]], hide_index=True, width="stretch")
            with c2:
                miss = r["recon"].merge(gt, on=["flow", "key"], suffixes=("_pred", "_gt"))
                miss = miss[miss.error_type_pred != miss.error_type_gt]
                miss = miss[~miss.set_index(["key", "error_type_pred"]).index.isin(list(zip(gt.key, gt.error_type)))]
                st.markdown("**Ca agent phân loại sai**")
                st.dataframe(miss[["key", "error_type_pred", "error_type_gt", "confidence", "needs_review"]],
                             hide_index=True, width="stretch")
        else:
            st.info("Chỉ số chính xác chỉ tính được trên dữ liệu mẫu (có bảng đáp án). Dữ liệu tải lên chỉ hiện chỉ số vận hành.")
        st.subheader("Chỉ số vận hành & độ tin cậy")
        tr = pd.DataFrame(r["trace"])
        k = st.columns(4)
        k[0].metric("Tổng thời gian pipeline", f"{tr['seconds'].sum():.1f}s")
        stats = ss.get("llm_stats")
        rc = r["recon"]
        k[1].metric("Tỷ lệ chuyển người duyệt (HITL)", f"{rc['needs_review'].mean():.0%}" if len(rc) else "0%")
        if stats:
            k[2].metric("Lượt gọi LLM / lỗi", f"{stats.calls} / {stats.failures}")
            k[3].metric("Tự sửa (self-correction)", stats.retries)
            errs = [x["error"] for x in stats.log if not x.get("ok")]
            if errs:
                st.error("LLM lỗi, các ca đã chuyển sang luật dự phòng. Lỗi gần nhất: " + errs[-1])
            st.caption(f"Token: {stats.prompt_tokens:,} vào · {stats.completion_tokens:,} ra · "
                       f"thời gian chờ LLM {stats.seconds:.1f}s · model `{model}`")
        else:
            k[2].metric("Chế độ", "Rule reasoner")
            k[3].metric("Lượt gọi LLM", 0)
        st.dataframe(tr, width="stretch", hide_index=True)
        st.dataframe(rc["source"].value_counts().rename("Số ca").reset_index().rename(columns={"source": "Nguồn chẩn đoán"}),
                     hide_index=True)
