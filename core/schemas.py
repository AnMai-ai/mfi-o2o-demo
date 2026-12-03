"""Pydantic schemas: chuẩn hóa dữ liệu đầu vào và đầu ra của các agent."""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Platform = Literal["meta", "tiktok", "google", "unknown"]

COST_TYPES = ["CREDIT_ADJUSTMENT", "PERIOD_CUTOFF", "MISSING_INVOICE", "UNEXPLAINED_VARIANCE",
              "DUPLICATE_PAYMENT", "MISSING_PAYMENT", "BANK_FEE"]
REVENUE_TYPES = ["MISSING_SETTLEMENT", "UNRECORDED_SALE", "SETTLEMENT_AMOUNT_MISMATCH"]
ERROR_TYPES = COST_TYPES + REVENUE_TYPES

ERROR_LABEL_VI = {
    "CREDIT_ADJUSTMENT": "Nền tảng hoàn tiền / điều chỉnh tín dụng",
    "PERIOD_CUTOFF": "Lệch kỳ hóa đơn (chi tiêu cuối tháng ghi sang kỳ sau)",
    "MISSING_INVOICE": "Thiếu hóa đơn",
    "UNEXPLAINED_VARIANCE": "Chênh lệch không giải thích được",
    "DUPLICATE_PAYMENT": "Thanh toán trùng",
    "MISSING_PAYMENT": "Hóa đơn chưa thanh toán",
    "BANK_FEE": "Phí ngân hàng / chuyển tiền quốc tế",
    "MISSING_SETTLEMENT": "Giao dịch VietQR chưa thấy tiền về",
    "UNRECORDED_SALE": "Tiền về nhưng không có giao dịch POS",
    "SETTLEMENT_AMOUNT_MISMATCH": "Tiền về lệch số tiền giao dịch",
}


class AdsRecord(BaseModel):
    platform: Platform
    account_id: str
    campaign_name: str
    date: date
    spend: float = Field(ge=0)
    impressions: int = Field(ge=0, default=0)
    clicks: int = Field(ge=0, default=0)
    platform_conv_value: float = Field(ge=0, default=0)


class Invoice(BaseModel):
    invoice_no: str
    account_id: str
    period: str                      # YYYY-MM
    ad_spend: float
    adjustment: float = 0
    subtotal: float
    vat: float = 0
    total: float
    source_file: str = ""
    extraction: Literal["regex", "llm", "manual"] = "regex"

    @field_validator("period")
    @classmethod
    def _period(cls, v: str) -> str:
        y, m = v.split("-")
        assert len(y) == 4 and 1 <= int(m) <= 12, "period phải dạng YYYY-MM"
        return f"{y}-{int(m):02d}"


class BankLine(BaseModel):
    date: date
    description: str
    debit: float = 0
    credit: float = 0
    ref: str = ""


class Discrepancy(BaseModel):
    """Một ca chênh lệch do bước phát hiện tìm ra, kèm bằng chứng cho agent suy luận."""
    case_id: str
    flow: Literal["cost", "revenue"]
    key: str                         # ACCOUNT|YYYY-MM  hoặc txn_id / order_code
    detector: str                    # tên luật phát hiện
    amount_diff: float = 0
    evidence: dict = Field(default_factory=dict)

    @field_validator("evidence", mode="before")
    @classmethod
    def _plain(cls, v):
        """Đổi kiểu numpy/pandas sang kiểu Python thuần để gửi LLM dạng JSON sạch."""
        import json
        return json.loads(json.dumps(v, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    @field_validator("amount_diff", mode="before")
    @classmethod
    def _num(cls, v):
        return float(v)


class Diagnosis(BaseModel):
    """Đầu ra bắt buộc của LLM / agent cho một ca chênh lệch."""
    case_id: str
    error_type: Literal[tuple(ERROR_TYPES)]  # type: ignore[valid-type]
    confidence: float = Field(ge=0, le=1)
    explanation: str
    suggested_action: str = ""
