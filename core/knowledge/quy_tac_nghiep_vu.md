# Cơ sở tri thức: quy tắc nghiệp vụ đối soát marketing Bose

Tệp này là "kiến thức nghề" mà agent đọc khi làm việc (công cụ `doc_quy_tac`).
Nội dung do người làm marketing viết và kiểm duyệt; sửa tệp này là cách "dạy" agent, không cần huấn luyện lại mô hình.

## vai_tro_tai_khoan
- Mỗi tài khoản quảng cáo có một vai trò (account_role). Chỉ các tài khoản bán hàng cho sàn mới tự báo doanh thu sàn:
  - ecom_shopee: Meta CPAS Shopee và Google CPAS Shopee — báo doanh thu đơn Shopee.
  - ecom_lazada: Meta CPAS Lazada — báo doanh thu đơn Lazada.
  - ecom_tiktokshop: TikTok GMV Max — báo doanh thu đơn TikTok Shop.
- Các vai trò social, traffic, awareness không báo doanh thu sàn; hiệu quả của chúng chỉ đo được qua đơn cửa hàng (voucher, SĐT lead).
- Doanh thu nền tảng tự báo là số ghi nhận theo mô hình của nền tảng, không phải doanh thu thật. Doanh thu thật của sàn là GMV trong Seller Center.

## loai_loi
- double_attribution (đếm trùng): từ hai nền tảng trở lên cùng nhận doanh thu cho một sàn trong một ngày; mỗi bên ≤ GMV của ngày đó nhưng cộng lại > GMV. Nguyên nhân: một khách thấy quảng cáo ở cả Meta và Google, cả hai cùng nhận đơn. Xử lý: loại phần trùng khi tính ROAS, chọn một quy tắc phân bổ.
- attribution_lag (lệch ngày): một nền tảng đơn lẻ nhận > GMV của ngày đó, trong khi ngày liền trước hoặc liền sau nền tảng nhận thấp hơn GMV. Nguyên nhân: nền tảng ghi đơn theo ngày click, sàn ghi theo ngày đặt. Dấu hiệu: tổng nhận trong cửa sổ vài ngày vẫn ≤ tổng GMV cửa sổ đó. Xử lý: đối chiếu theo ngày đặt hàng trước khi chốt số.
- view_through_inflation (tính cả đơn chỉ xem): nền tảng nhận gần hết hoặc vượt GMV dù chi tiêu ngày đó rất nhỏ so với bình thường. Nguyên nhân: tính cả đơn của người chỉ xem quảng cáo, không bấm. Xử lý: tắt hoặc giảm cửa sổ view-through khi báo cáo.
- unexplained: không đủ bằng chứng cho ba loại trên. Xử lý: chuyển kế toán kiểm tra thủ công.

## ngay_sale
- Các ngày sale lớn (6.6, 7.7, 8.8, 9.9, 10.10, 11.11, 12.12, Black Friday) có GMV và chi tiêu tăng mạnh; đếm trùng thường xảy ra vào các ngày này vì khách thấy quảng cáo ở nhiều nơi.

## voucher_va_lead
- Mỗi voucher gắn với đúng một chiến dịch và có thời hạn hiệu lực. Cửa hàng được chấp nhận voucher quá hạn tối đa 7 ngày.
- Mã voucher do nhân viên quầy nhập tay nên có thể gõ sai một ký tự hoặc nhầm chữ O và số 0.
- Lead (SĐT khách để lại từ quảng cáo) chỉ được tính cho đơn mua trong vòng 30 ngày sau khi tạo lead.

## nguong_tin_cay
- Độ tin cậy dưới 0,7: không tự kết luận, chuyển người duyệt.
- Kết luận phải nêu bằng chứng cụ thể: số tiền từng nền tảng nhận, GMV, chi tiêu, so sánh với ngày lân cận.
