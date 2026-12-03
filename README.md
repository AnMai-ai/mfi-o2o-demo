# MFI-O2O — Demo Multi-Agent đối soát & phân tích hiệu quả chi phí marketing Online–Offline

Demo cho luận văn thạc sĩ MIS (HCMUT): *Ứng dụng kiến trúc Multi-Agent trong tự động hóa đối soát và phân tích hiệu quả chi phí marketing đa nền tảng Online và Offline.*

## Hệ thống làm gì

| Agent | Việc | File |
|---|---|---|
| **Data Ingestion Agent** | Đọc export ads Meta/TikTok/Google (CSV/Excel, header gốc), tự dò dòng tiêu đề, ánh xạ cột EN/VI, kiểm tra bằng Pydantic; đọc hóa đơn PDF (regex → LLM nếu regex thất bại) | `core/ingestion.py` |
| **Financial Reconciliation Agent** | Phát hiện chênh lệch (báo cáo ↔ hóa đơn ↔ sao kê; POS ↔ tiền VietQR) → LLM chẩn đoán nguyên nhân, giải thích, gợi ý xử lý; tự sửa khi JSON sai schema; ca tin cậy thấp → hàng chờ con người duyệt | `core/reconciliation.py` |
| **Marketing ROI Analytics Agent** | Khớp O2O (UTM → voucher → SĐT lead 30 ngày), tính ROAS nền tảng vs ROAS xác minh, MER, CAC, tỷ trọng offline | `core/o2o.py` |
| **Supervisor Agent** | Điều phối bằng LangGraph `StateGraph`, rẽ nhánh Human-in-the-Loop, viết tóm tắt cho C-level | `core/supervisor.py` |
| Baseline rule-based | Khớp chính xác tuyệt đối, để so sánh | `core/reconciliation.py::baseline` |
| Đánh giá | Precision/Recall/F1 mức phát hiện và mức phân loại nguyên nhân so với `ground_truth.csv` | `core/evaluation.py` |

LLM gọi qua **OpenRouter**. Không có key → agent chạy bằng bộ suy luận luật (offline), demo vẫn chạy được.

## Chạy trên máy

```bash
pip install -r requirements.txt
python data_gen/generate.py          # (đã có sẵn data/sample, chỉ chạy lại nếu muốn sinh mới)
streamlit run app.py
```
Key OpenRouter: nhập ở thanh bên, hoặc copy `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml` rồi điền.

## Dùng dữ liệu thật (đã ẩn danh)

Làm **trên máy của bạn**, dữ liệu gốc không rời máy:

1. Đặt file export ads vào `data/raw/ads/`, **đổi tên theo mã tài khoản**: `META_1.csv`, `META_2.csv`, `META_3.csv`, `TT_1.csv`, `GG_1.csv`, `GG_2.csv`.
2. Đặt hóa đơn PDF vào `data/raw/invoices/`.
3. Chạy:
   ```bash
   python tools/anonymize.py ads        # -> data/anon/ads  (tên chiến dịch đổi, tiền × hệ số bí mật K)
   python tools/anonymize.py invoices   # -> data/raw/invoices_extracted.csv  -> MỞ RA KIỂM TRA / ĐIỀN Ô TRỐNG
   python tools/anonymize.py render     # -> data/anon/invoices/*.pdf (hóa đơn ẩn danh)
   python data_gen/generate.py --from-ads data/anon/ads --out data/semireal
   ```
4. Mở app → *Tổng quan* → chọn **Dữ liệu bán thực** → Chạy.

Không commit `data/raw/` và `anon_key.json` (đã nằm trong `.gitignore`).

## Đưa lên Streamlit Community Cloud

1. Tạo tài khoản **github.com** (miễn phí).
2. GitHub → **New repository** → tên `mfi-o2o-demo` → chọn **Private** → Create.
3. Trong repo: **Add file → Upload files** → kéo thả *toàn bộ nội dung* thư mục này (giữ nguyên cấu trúc thư mục) → Commit.
4. Vào **share.streamlit.io** → đăng nhập bằng GitHub → **Create app** → chọn repo, branch `main`, file `app.py` → **Advanced settings → Secrets**, dán:
   ```toml
   OPENROUTER_API_KEY = "sk-or-v1-..."
   OPENROUTER_MODEL = "google/gemini-2.5-flash"
   ```
5. **Deploy**. App từ repo private mặc định chỉ người được mời xem được — vào *Share* để mời email giảng viên, hoặc bật public.

## Ghi chú trung thực cho luận văn
- `data/sample` là dữ liệu **giả lập 100%** (tên thương hiệu BRANDX, hóa đơn ghi rõ *simulated*). Lỗi đối soát được cài có chủ đích, có đáp án.
- Bộ dữ liệu có 2 "ca khó" cố ý (dòng giảm trừ ghi tên lạ; phí ngân hàng không ghi chữ "phí") để thấy giới hạn của agent.
- Kết quả đo ở chế độ rule reasoner và chế độ LLM có thể khác nhau — nên báo cáo cả hai trong Chương 5.
