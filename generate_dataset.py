#!/usr/bin/env python3
"""
Data Classification Test Dataset Generator
==========================================
Sinh file dữ liệu test cho bộ phân loại 4 mức: L1-PUBLIC, L2-INTERNAL, L3-CONFIDENTIAL, L4-RESTRICTED

Usage:
    python generate_dataset.py --total 1000 --output ./dataset
    python generate_dataset.py --total 13000 --output ./dataset --seed 42 --verbose
    python generate_dataset.py --profile benchmark --output ./dataset
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

LABEL_DISTRIBUTION = {
    "L1_PUBLIC":        0.31,
    "L2_INTERNAL":      0.27,
    "L3_CONFIDENTIAL":  0.23,
    "L4_RESTRICTED":    0.19,
}

FILE_TYPE_DIST = {
    ".txt":   0.30,
    ".md":    0.15,
    ".log":   0.15,
    ".json":  0.15,
    ".csv":   0.10,
    ".py":    0.08,
    ".html":  0.04,
    ".xml":   0.03,
}

PROFILES = {
    "quick":     {"total": 200,   "desc": "Quick smoke test"},
    "small":     {"total": 1000,  "desc": "Small dev test"},
    "medium":    {"total": 5000,  "desc": "Medium validation"},
    "benchmark": {"total": 13000, "desc": "Statistical benchmark (99% CI, ±1%)"},
    "stress":    {"total": 50000, "desc": "Stress / performance test"},
}

# ─────────────────────────────────────────────
# VIETNAMESE + ENGLISH VOCABULARY POOLS
# ─────────────────────────────────────────────

VN_NAMES = [
    "Nguyễn Văn An", "Trần Thị Bình", "Lê Hoàng Nam", "Phạm Minh Tuấn",
    "Hoàng Thị Lan", "Vũ Đức Thắng", "Đặng Quốc Hùng", "Bùi Thị Mai",
    "Đỗ Văn Khoa", "Ngô Thị Hương", "Lý Văn Tài", "Đinh Thị Thu",
]
VN_DEPTS = [
    "Phòng Nhân sự", "Ban Tài chính", "Phòng Kỹ thuật", "Ban Giám đốc",
    "Phòng Marketing", "Bộ phận IT", "Phòng Kinh doanh", "Ban Pháp chế",
]
VN_COMPANIES = [
    "Công ty TNHH ABC", "Tập đoàn XYZ", "Công ty Cổ phần DEF",
    "Tổng Công ty GHI", "Startup JKL Technology",
]
EN_NAMES = [
    "John Smith", "Alice Johnson", "Michael Brown", "Sarah Davis",
    "Robert Wilson", "Emily Chen", "David Martinez", "Jessica Lee",
]
CITIES = ["Hà Nội", "TP.HCM", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Hanoi", "HCMC"]
TOPICS_PUBLIC = [
    "thông báo nghỉ lễ", "lịch làm việc", "tin tức công ty", "thư mời hội thảo",
    "bản tin nội bộ", "hướng dẫn sử dụng phần mềm", "chính sách làm việc",
    "company newsletter", "public announcement", "event invitation",
    "product release notes", "user documentation", "FAQ",
]
TOPICS_INTERNAL = [
    "báo cáo tháng", "kế hoạch kinh doanh", "ngân sách phòng ban",
    "biên bản họp", "đánh giá nhân viên", "quy trình nội bộ",
    "monthly report", "Q3 business plan", "team budget", "meeting minutes",
    "internal procedure", "staff evaluation", "project roadmap",
]
TOPICS_CONFIDENTIAL = [
    "chiến lược M&A", "dữ liệu khách hàng", "hợp đồng bảo mật",
    "kế hoạch sản phẩm mới", "báo cáo tài chính chi tiết",
    "M&A strategy", "customer database", "NDA contract",
    "product pipeline", "financial projections", "due diligence report",
]
TOPICS_RESTRICTED = [
    "mật khẩu hệ thống", "khóa bí mật API", "dữ liệu sinh trắc học",
    "thông tin tình báo", "lỗ hổng bảo mật", "private key",
    "system credentials", "biometric data", "security audit findings",
    "encryption keys", "pentest results",
]


# ─────────────────────────────────────────────
# FAKE DATA GENERATORS (no external libs)
# ─────────────────────────────────────────────

def fake_date(rng: random.Random, years_back: int = 3) -> str:
    delta = timedelta(days=rng.randint(0, 365 * years_back))
    return (datetime.now() - delta).strftime("%d/%m/%Y")

def fake_time(rng: random.Random) -> str:
    return f"{rng.randint(7,22):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}"

def fake_ip(rng: random.Random, private: bool = True) -> str:
    if private:
        return f"192.168.{rng.randint(1,254)}.{rng.randint(1,254)}"
    return f"{rng.randint(1,223)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}"

def fake_email(rng: random.Random, name: str = "", domain: str = "") -> str:
    if not name:
        name = rng.choice(EN_NAMES).lower().replace(" ", ".")
    if not domain:
        domain = rng.choice(["gmail.com", "company.vn", "corp.com", "email.vn"])
    return f"{name}@{domain}"

def fake_phone(rng: random.Random) -> str:
    prefixes = ["090", "091", "093", "094", "096", "097", "098", "032", "033", "034", "035"]
    return f"{rng.choice(prefixes)}{rng.randint(1000000,9999999)}"

def fake_cccd(rng: random.Random) -> str:
    return f"{rng.randint(10,99)}{rng.randint(10,99)}{rng.randint(100000, 999999)}"

def fake_account_number(rng: random.Random) -> str:
    return f"{rng.randint(1000000000, 9999999999)}"

def fake_password(rng: random.Random) -> str:
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%"
    return "".join(rng.choice(chars) for _ in range(rng.randint(12, 24)))

def fake_api_key(rng: random.Random) -> str:
    return "sk-" + "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=48))

def fake_secret_key(rng: random.Random) -> str:
    return hashlib.sha256(str(rng.random()).encode()).hexdigest()

def fake_jwt(rng: random.Random) -> str:
    header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    payload = "eyJzdWIiOiJ1c2VyXzEyMyIsImlhdCI6MTYwMDAwMCwiZXhwIjoxNjAwMDkwfQ"
    sig = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_", k=43))
    return f"{header}.{payload}.{sig}"

def fake_private_key(rng: random.Random) -> str:
    lines = ["-----BEGIN RSA PRIVATE KEY-----"]
    for _ in range(rng.randint(5, 8)):
        lines.append("".join(rng.choices(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", k=64)))
    lines.append("-----END RSA PRIVATE KEY-----")
    return "\n".join(lines)

def fake_biometric(rng: random.Random) -> str:
    templates = [
        f"Vân tay ID: FP-{rng.randint(100000,999999)}, Chất lượng: {rng.randint(70,99)}%",
        f"Khuôn mặt hash: {hashlib.md5(str(rng.random()).encode()).hexdigest()}",
        f"Iris scan vector: [{', '.join(str(round(rng.gauss(0,1),4)) for _ in range(8))}]",
    ]
    return rng.choice(templates)

def fake_vuln(rng: random.Random) -> str:
    cvss = round(rng.uniform(6.0, 10.0), 1)
    cve = f"CVE-{rng.randint(2020,2025)}-{rng.randint(1000,99999)}"
    services = ["SSH", "HTTP", "SMB", "RDP", "FTP", "LDAP", "MySQL"]
    exploits = ["RCE", "SQLi", "XSS", "SSRF", "XXE", "LFI", "Buffer Overflow"]
    return f"{cve} [{rng.choice(exploits)}] trên {rng.choice(services)} — CVSS: {cvss}"

def fake_salary(rng: random.Random) -> str:
    base = rng.randint(15, 150) * 1_000_000
    return f"{base:,}".replace(",", ".")

def fake_revenue(rng: random.Random) -> str:
    val = rng.randint(1, 999) * 1_000_000_000
    return f"{val / 1e9:.1f} tỷ VNĐ"

def fake_uuid(rng: random.Random) -> str:
    # deterministic uuid from rng
    return str(uuid.UUID(int=rng.getrandbits(128)))

def fake_filename(rng: random.Random, label: str) -> str:
    prefixes = {
        "L1_PUBLIC":       ["bao-cao-cong-khai", "thong-bao", "huong-dan", "release-note", "newsletter"],
        "L2_INTERNAL":     ["bao-cao-thang", "ke-hoach", "bien-ban-hop", "ngan-sach", "quy-trinh"],
        "L3_CONFIDENTIAL": ["hop-dong-bao-mat", "chien-luoc-ma", "du-lieu-khach-hang", "tai-chinh-q"],
        "L4_RESTRICTED":   ["credentials", "secret-key", "pentest-report", "biometric-db", "mat-khau-he-thong"],
    }
    prefix = rng.choice(prefixes[label])
    suffix = rng.randint(100, 999)
    return f"{prefix}-{suffix}"


# ─────────────────────────────────────────────
# CONTENT GENERATORS PER LABEL
# ─────────────────────────────────────────────

def gen_L1_PUBLIC(rng: random.Random, file_type: str) -> str:
    generators = [_l1_announcement, _l1_blog_post, _l1_faq, _l1_policy, _l1_log_public]
    return rng.choice(generators)(rng, file_type)

def _l1_announcement(rng: random.Random, _) -> str:
    name = rng.choice(VN_NAMES)
    company = rng.choice(VN_COMPANIES)
    topic = rng.choice(TOPICS_PUBLIC)
    date = fake_date(rng)
    return f"""THÔNG BÁO CHÍNH THỨC

Ngày: {date}
Đơn vị: {company}

Kính gửi toàn thể cán bộ nhân viên,

{company} xin thông báo về {topic}. Đây là thông tin công khai dành cho tất cả mọi người.

Lịch thực hiện:
- Thứ Hai đến Thứ Sáu: 08:00 - 17:30
- Thứ Bảy: 08:00 - 12:00

Mọi thắc mắc xin liên hệ bộ phận truyền thông tại {fake_email(rng, domain='company.vn')}.

Trân trọng,
{name}
Trưởng phòng Truyền thông
"""

def _l1_blog_post(rng: random.Random, _) -> str:
    topic = rng.choice(TOPICS_PUBLIC)
    city = rng.choice(CITIES[:5])
    return f"""# {topic.title()}

**Đăng ngày:** {fake_date(rng)}
**Tác giả:** {rng.choice(EN_NAMES)}
**Tags:** #public #announcement #company

## Giới thiệu

Trong bối cảnh phát triển không ngừng, chúng tôi muốn chia sẻ với cộng đồng về {topic}.

## Nội dung chính

1. Tổng quan về tình hình hiện tại
2. Các hoạt động sắp diễn ra tại {city}
3. Kế hoạch triển khai công khai

## Kết luận

Thông tin này được công bố công khai và có thể chia sẻ tự do.
Website: https://www.company.vn/news
"""

def _l1_faq(rng: random.Random, _) -> str:
    questions = [
        ("Giờ làm việc là mấy giờ?", "Từ 8:00 đến 17:30, Thứ Hai đến Thứ Sáu."),
        ("Làm thế nào để liên hệ hỗ trợ?", f"Gửi email tới {fake_email(rng, domain='support.vn')} hoặc gọi hotline."),
        ("Chính sách đổi trả như thế nào?", "Đổi trả trong vòng 30 ngày với sản phẩm còn nguyên vẹn."),
        ("Có chương trình khuyến mãi không?", "Có, xem chi tiết tại website chính thức."),
        ("Địa chỉ trụ sở chính ở đâu?", f"Số 123 đường ABC, {rng.choice(CITIES[:5])}."),
    ]
    faq_text = "# Câu hỏi thường gặp (FAQ)\n\n**Phân loại: PUBLIC - Thông tin công khai**\n\n"
    for i, (q, a) in enumerate(rng.sample(questions, min(3, len(questions))), 1):
        faq_text += f"**Q{i}: {q}**\n{a}\n\n"
    return faq_text

def _l1_policy(rng: random.Random, _) -> str:
    return f"""CHÍNH SÁCH BẢO MẬT CÔNG KHAI
Cập nhật: {fake_date(rng)}
Phiên bản: {rng.randint(1,3)}.{rng.randint(0,9)}

1. PHẠM VI ÁP DỤNG
Chính sách này áp dụng cho toàn bộ dịch vụ công khai của chúng tôi.

2. THU THẬP THÔNG TIN
Chúng tôi có thể thu thập: tên, email, địa chỉ IP khi bạn sử dụng dịch vụ.

3. MỤC ĐÍCH SỬ DỤNG
Thông tin được dùng để cải thiện trải nghiệm người dùng.

4. QUYỀN CỦA NGƯỜI DÙNG
Bạn có quyền yêu cầu xóa dữ liệu bất kỳ lúc nào.

Liên hệ: {fake_email(rng, domain='privacy.vn')}
"""

def _l1_log_public(rng: random.Random, _) -> str:
    lines = [f"[{fake_date(rng)} {fake_time(rng)}] INFO  Application started successfully"]
    events = ["User accessed public page", "Cache refreshed", "Static file served",
              "Health check passed", "Metrics exported", "CDN cache hit"]
    for _ in range(rng.randint(10, 25)):
        ts = f"{fake_date(rng)} {fake_time(rng)}"
        event = rng.choice(events)
        lines.append(f"[{ts}] INFO  {event}")
    return "\n".join(lines)


def gen_L2_INTERNAL(rng: random.Random, file_type: str) -> str:
    generators = [_l2_monthly_report, _l2_meeting_minutes, _l2_budget, _l2_procedure, _l2_hr]
    return rng.choice(generators)(rng, file_type)

def _l2_monthly_report(rng: random.Random, _) -> str:
    dept = rng.choice(VN_DEPTS)
    month = rng.randint(1, 12)
    year = rng.randint(2022, 2024)
    return f"""BÁO CÁO THÁNG {month}/{year}
Phòng ban: {dept}
Phân loại: NỘI BỘ - Không phổ biến ra ngoài

1. KẾT QUẢ HOẠT ĐỘNG
   - Tổng số nhiệm vụ hoàn thành: {rng.randint(20, 80)}
   - Tỷ lệ hoàn thành KPI: {rng.randint(85, 105)}%
   - Doanh thu nội bộ ghi nhận: {fake_revenue(rng)}
   - Chi phí vận hành: {rng.randint(50, 500)} triệu VNĐ

2. NHÂN SỰ
   - Tổng nhân viên: {rng.randint(10, 50)}
   - Nghỉ phép: {rng.randint(1, 5)} người
   - Tuyển dụng mới: {rng.randint(0, 3)} người

3. KẾ HOẠCH THÁNG TỚI
   - Triển khai dự án {rng.choice(["Alpha", "Beta", "Delta", "Omega"])}
   - Họp đánh giá nội bộ ngày {fake_date(rng)}

Người lập báo cáo: {rng.choice(VN_NAMES)}
"""

def _l2_meeting_minutes(rng: random.Random, _) -> str:
    attendees = rng.sample(VN_NAMES, rng.randint(3, 6))
    topics = rng.sample(TOPICS_INTERNAL, 3)
    return f"""BIÊN BẢN HỌP NỘI BỘ
Ngày: {fake_date(rng)} | Thời gian: {fake_time(rng)}
Địa điểm: Phòng họp {rng.randint(1,5)} - Trụ sở chính
Phân loại tài liệu: INTERNAL — Chỉ lưu hành nội bộ

THÀNH PHẦN THAM DỰ:
{chr(10).join(f"  - {n} ({rng.choice(VN_DEPTS)})" for n in attendees)}

NỘI DUNG THẢO LUẬN:
{chr(10).join(f"  {i+1}. {t.title()}" for i, t in enumerate(topics))}

KẾT LUẬN VÀ PHÂN CÔNG:
  - {rng.choice(VN_NAMES)}: Thực hiện {topics[0]} trước ngày {fake_date(rng)}
  - {rng.choice(VN_NAMES)}: Báo cáo tiến độ vào thứ Sáu hàng tuần

Thư ký ghi biên bản: {rng.choice(VN_NAMES)}
"""

def _l2_budget(rng: random.Random, _) -> str:
    dept = rng.choice(VN_DEPTS)
    items = [
        ("Lương & phụ cấp", rng.randint(500, 2000)),
        ("Chi phí văn phòng phẩm", rng.randint(10, 50)),
        ("Chi phí đi công tác", rng.randint(20, 100)),
        ("Phần mềm & công cụ", rng.randint(30, 150)),
        ("Đào tạo nhân viên", rng.randint(20, 80)),
    ]
    total = sum(v for _, v in items)
    rows = "\n".join(f"  {k:<30} {v:>8,} triệu VNĐ" for k, v in items)
    return f"""NGÂN SÁCH {dept.upper()} — Q{rng.randint(1,4)}/{rng.randint(2023,2024)}
Phân loại: INTERNAL — Hạn chế phổ biến

BẢNG DỰ TOÁN CHI PHÍ:
{rows}
  {"─"*45}
  {"TỔNG CỘNG":<30} {total:>8,} triệu VNĐ

Phê duyệt bởi: {rng.choice(VN_NAMES)} — Trưởng phòng
Ghi chú: Tài liệu chỉ dành cho ban quản lý và bộ phận tài chính.
"""

def _l2_procedure(rng: random.Random, _) -> str:
    proc_names = ["Quy trình onboarding nhân viên mới", "Quy trình xử lý khiếu nại",
                  "Quy trình phê duyệt hợp đồng", "Quy trình báo cáo sự cố IT"]
    proc = rng.choice(proc_names)
    return f"""QUY TRÌNH NỘI BỘ: {proc.upper()}
Mã tài liệu: PROC-{rng.randint(100,999)}
Phiên bản: {rng.randint(1,5)}.0
Ngày hiệu lực: {fake_date(rng)}
Phân loại: INTERNAL

1. MỤC ĐÍCH
Tài liệu này mô tả quy trình nội bộ cho {proc.lower()}.

2. PHẠM VI ÁP DỤNG
Áp dụng cho tất cả nhân viên thuộc {rng.choice(VN_DEPTS)}.

3. CÁC BƯỚC THỰC HIỆN
   Bước 1: Tiếp nhận yêu cầu và ghi nhận vào hệ thống
   Bước 2: Phân loại và xác nhận ưu tiên
   Bước 3: Xử lý theo đúng thẩm quyền
   Bước 4: Thông báo kết quả cho các bên liên quan
   Bước 5: Lưu trữ hồ sơ

4. TRÁCH NHIỆM
   - Người thực hiện: {rng.choice(VN_NAMES)}
   - Người phê duyệt: {rng.choice(VN_NAMES)}
"""

def _l2_hr(rng: random.Random, _) -> str:
    employees = rng.sample(VN_NAMES, rng.randint(3, 5))
    return f"""BÁO CÁO NHÂN SỰ THÁNG {rng.randint(1,12)}/{rng.randint(2023,2024)}
Phân loại: INTERNAL — Chỉ HR và Ban Giám đốc

TỔNG QUAN NHÂN LỰC:
  Tổng nhân viên toàn công ty: {rng.randint(50, 500)}
  Tuyển mới trong tháng: {rng.randint(2, 10)}
  Nghỉ việc: {rng.randint(1, 5)}

ĐÁNH GIÁ HIỆU SUẤT (Điểm trung bình, thang 100):
{chr(10).join(f"  {name}: {rng.randint(72, 98)}/100" for name in employees)}

PHÚC LỢI VÀ CHẾ ĐỘ:
  Thưởng tháng này: {rng.randint(1,3)} tháng lương cơ bản
  Ngày phép còn lại (TB): {rng.randint(5, 15)} ngày

Lưu ý: Tài liệu nội bộ, không gửi ra ngoài tổ chức.
"""


def gen_L3_CONFIDENTIAL(rng: random.Random, file_type: str) -> str:
    generators = [_l3_customer_data, _l3_financial, _l3_strategy, _l3_contract, _l3_rd]
    return rng.choice(generators)(rng, file_type)

def _l3_customer_data(rng: random.Random, file_type: str) -> str:
    if file_type == ".csv":
        rows = ["id,ho_ten,email,so_dien_thoai,so_tai_khoan,hang_khach_hang,doanh_thu_nam"]
        for i in range(rng.randint(5, 15)):
            rows.append(
                f"{fake_uuid(rng)},{rng.choice(VN_NAMES)},"
                f"{fake_email(rng)},{fake_phone(rng)},"
                f"{fake_account_number(rng)},"
                f"{rng.choice(['VIP','Gold','Silver','Bronze'])},"
                f"{rng.randint(10,5000)}000000"
            )
        return "\n".join(rows)
    elif file_type == ".json":
        customers = []
        for _ in range(rng.randint(3, 8)):
            customers.append({
                "id": fake_uuid(rng),
                "ho_ten": rng.choice(VN_NAMES),
                "email": fake_email(rng),
                "so_dien_thoai": fake_phone(rng),
                "so_tai_khoan": fake_account_number(rng),
                "doanh_thu": rng.randint(10, 5000) * 1_000_000,
                "han_muc_tin_dung": rng.randint(5, 100) * 1_000_000,
                "classification": "L3_CONFIDENTIAL"
            })
        return json.dumps({"du_lieu_khach_hang": customers, "bao_mat": "CONFIDENTIAL"}, 
                          ensure_ascii=False, indent=2)
    else:
        customers = []
        for _ in range(rng.randint(4, 8)):
            customers.append(
                f"  - {rng.choice(VN_NAMES)} | {fake_email(rng)} | "
                f"{fake_phone(rng)} | STK: {fake_account_number(rng)}"
            )
        return f"""DỮ LIỆU KHÁCH HÀNG — CONFIDENTIAL
Ngày xuất: {fake_date(rng)}
Cảnh báo: Tài liệu bảo mật — Chỉ chia sẻ theo đúng thẩm quyền

DANH SÁCH KHÁCH HÀNG VIP:
{chr(10).join(customers)}

Tổng số bản ghi: {rng.randint(1000, 50000)}
Nguồn: CRM System v{rng.randint(2,4)}.{rng.randint(0,9)}
KHÔNG sao chép hoặc chuyển tiếp khi chưa được phê duyệt.
"""

def _l3_financial(rng: random.Random, _) -> str:
    quarters = [f"Q{i} {rng.randint(2022,2024)}" for i in range(1, 5)]
    revenues = [rng.randint(50, 500) * 1_000_000_000 for _ in range(4)]
    profits = [int(r * rng.uniform(0.05, 0.25)) for r in revenues]
    return f"""BÁO CÁO TÀI CHÍNH CHI TIẾT — CONFIDENTIAL
Kỳ báo cáo: Năm {rng.randint(2022,2024)}
Phân loại: BÍ MẬT — Chỉ dành cho Ban Giám đốc và Hội đồng Quản trị

KẾT QUẢ KINH DOANH THEO QUÝ:
{"":4}{"Quý":<10} {"Doanh thu":>18} {"Lợi nhuận":>18} {"Biên LN":>10}
{"":4}{"─"*58}
{chr(10).join(f"    {q:<10} {r:>18,} đ {p:>18,} đ {int(p/r*100):>9}%" for q,r,p in zip(quarters,revenues,profits))}

THÔNG TIN M&A ĐANG ĐÀM PHÁN:
  Đối tác tiềm năng: {rng.choice(VN_COMPANIES)}
  Giá trị giao dịch ước tính: {fake_revenue(rng)}
  Trạng thái: Đang thẩm định (Due Diligence)

CẢNH BÁO: Tài liệu này chứa thông tin giá nhạy cảm theo Luật Chứng khoán.
Nghiêm cấm tiết lộ trước khi công bố chính thức.
"""

def _l3_strategy(rng: random.Random, _) -> str:
    year = rng.randint(2024, 2027)
    return f"""CHIẾN LƯỢC KINH DOANH {year}-{year+2} — STRICTLY CONFIDENTIAL

Tài liệu này là TÀI SẢN THƯƠNG MẠI BÍ MẬT của {rng.choice(VN_COMPANIES)}.
Phân phối có kiểm soát — Danh sách nhận: C-Level, Board Members only.

1. TẦM NHÌN CHIẾN LƯỢC
   Mở rộng sang {rng.randint(3,8)} thị trường mới tại Đông Nam Á
   Mục tiêu thị phần: {rng.randint(15,40)}% vào năm {year+2}

2. KẾ HOẠCH SẢN PHẨM MỚI (PIPELINE — BÍ MẬT)
   - Sản phẩm A (tên mã: Project {rng.choice(['Phoenix','Dragon','Tiger','Eagle'])})
     Ra mắt: Q{rng.randint(1,4)}/{year}
     Dự kiến doanh thu năm đầu: {fake_revenue(rng)}
   - Sản phẩm B: Đang nghiên cứu

3. CHIẾN LƯỢC M&A
   Mục tiêu thâu tóm: {rng.randint(2,5)} công ty trong ngành
   Ngân sách dự phòng: {rng.randint(100,1000)} tỷ VNĐ

CẢNH BÁO: Vi phạm bảo mật sẽ bị xử lý theo Điều {rng.randint(15,25)} Hợp đồng Bảo mật.
"""

def _l3_contract(rng: random.Random, _) -> str:
    return f"""HỢP ĐỒNG BẢO MẬT THÔNG TIN (NDA)
Số hợp đồng: NDA-{rng.randint(2020,2024)}-{rng.randint(100,999)}
Ngày ký: {fake_date(rng)}
Phân loại: CONFIDENTIAL

BÊN A: {rng.choice(VN_COMPANIES)}
  Đại diện: {rng.choice(VN_NAMES)}, Chức vụ: Tổng Giám đốc
  Email: {fake_email(rng)}

BÊN B: {rng.choice(VN_COMPANIES)}
  Đại diện: {rng.choice(EN_NAMES)}, Chức vụ: CEO
  Email: {fake_email(rng)}

ĐIỀU 1: ĐỐI TƯỢNG BẢO MẬT
Các thông tin sau được coi là bí mật thương mại:
  - Dữ liệu tài chính nội bộ, chiến lược kinh doanh
  - Thông tin khách hàng, nhà cung cấp
  - Công nghệ, quy trình độc quyền

ĐIỀU 2: THỜI HẠN BẢO MẬT
Thời hạn: {rng.randint(2,10)} năm kể từ ngày ký.
Bồi thường vi phạm: {rng.randint(500,5000)} triệu VNĐ.
"""

def _l3_rd(rng: random.Random, _) -> str:
    return f"""BÁO CÁO NGHIÊN CỨU & PHÁT TRIỂN — CONFIDENTIAL
Dự án: {rng.choice(['AI Platform', 'Blockchain Core', 'Quantum Encrypt', 'Neural Edge'])} v{rng.randint(1,5)}.0
Ngày: {fake_date(rng)}

TÓM TẮT KỸ THUẬT (BÍ MẬT THƯƠNG MẠI):
  Kiến trúc: {rng.choice(['Transformer-based', 'GNN hybrid', 'Federated learning', 'Edge-native'])}
  Hiệu suất đạt được: {rng.randint(85,99)}% accuracy trên bộ test nội bộ
  Cải tiến so với baseline: +{rng.randint(5,30)}%

SỞ HỮU TRÍ TUỆ:
  Đơn đăng ký bằng sáng chế: VN-{rng.randint(2020,2024)}-{rng.randint(10000,99999)}
  Trạng thái: Đang xem xét

CẢNH BÁO: Tài liệu này chứa thông tin sở hữu trí tuệ độc quyền.
"""


def gen_L4_RESTRICTED(rng: random.Random, file_type: str) -> str:
    generators = [_l4_credentials, _l4_api_keys, _l4_pentest, _l4_biometric, _l4_key_material]
    return rng.choice(generators)(rng, file_type)

def _l4_credentials(rng: random.Random, file_type: str) -> str:
    if file_type == ".json":
        data = {
            "WARNING": "TOP SECRET - RESTRICTED ACCESS",
            "environment": rng.choice(["production", "staging", "disaster-recovery"]),
            "database": {
                "host": f"db-prod-{rng.randint(1,5)}.internal.corp",
                "port": rng.choice([3306, 5432, 1521, 27017]),
                "username": rng.choice(["admin", "root", "dba", "svc_account"]),
                "password": fake_password(rng),
                "connection_string": f"postgresql://admin:{fake_password(rng)}@db.internal:5432/prod"
            },
            "redis": {
                "password": fake_password(rng),
                "host": fake_ip(rng)
            },
            "smtp": {
                "username": fake_email(rng),
                "password": fake_password(rng)
            }
        }
        return json.dumps(data, ensure_ascii=False, indent=2)
    else:
        svcs = ["Database", "Redis Cache", "Message Queue", "SMTP Server", "S3 Storage"]
        rng.shuffle(svcs)
        lines = [
            f"⚠️  TỐI MẬT — RESTRICTED — KHÔNG PHÂN PHỐI",
            f"Ngày tạo: {fake_date(rng)} | Môi trường: PRODUCTION",
            "",
        ]
        for svc in svcs[:rng.randint(3, 5)]:
            lines += [
                f"[{svc.upper()}]",
                f"  Host: {fake_ip(rng)}:{rng.choice([3306,5432,6379,25,443])}",
                f"  Username: {rng.choice(['admin','root','svc_prod','db_user'])}",
                f"  Mật khẩu: {fake_password(rng)}",
                ""
            ]
        lines.append("PHÂN LOẠI: L4 RESTRICTED — Xem: Chỉ System Admin được ủy quyền")
        return "\n".join(lines)

def _l4_api_keys(rng: random.Random, file_type: str) -> str:
    services = [
        ("OpenAI", fake_api_key(rng)),
        ("AWS Access Key", f"AKIA{''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=16))}"),
        ("AWS Secret", fake_secret_key(rng)),
        ("Stripe", f"sk_live_{''.join(rng.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=24))}"),
        ("Firebase", f"AIza{''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_', k=35))}"),
        ("JWT Secret", fake_secret_key(rng)),
        ("Encryption Key (AES-256)", hashlib.sha256(str(rng.random()).encode()).hexdigest()),
    ]
    rng.shuffle(services)
    if file_type == ".json":
        return json.dumps({
            "classification": "L4_RESTRICTED",
            "warning": "SECRET API KEYS - DO NOT COMMIT",
            "keys": {svc: key for svc, key in services[:rng.randint(3,6)]}
        }, indent=2)
    elif file_type in (".py", ".txt", ".md"):
        lines = [
            "# ⚠️ RESTRICTED — SECRET KEYS — DO NOT SHARE",
            f"# Generated: {fake_date(rng)}",
            ""
        ]
        for svc, key in services[:rng.randint(3, 6)]:
            var_name = svc.upper().replace(" ", "_").replace("-", "_")
            lines.append(f'{var_name} = "{key}"')
        lines += ["", "# JWT Token example:", f'JWT_TOKEN = "{fake_jwt(rng)}"']
        return "\n".join(lines)
    else:
        lines = ["[SECRET KEYS — L4 RESTRICTED]", f"Updated: {fake_date(rng)}", ""]
        for svc, key in services[:rng.randint(3, 6)]:
            lines.append(f"{svc}: {key}")
        return "\n".join(lines)

def _l4_pentest(rng: random.Random, _) -> str:
    vulns = [fake_vuln(rng) for _ in range(rng.randint(4, 8))]
    target = f"{rng.randint(10,200)}.{rng.randint(0,254)}.0.0/24"
    return f"""BÁO CÁO KIỂM THỬ XÂM NHẬP — PENTEST REPORT
Phân loại: L4 RESTRICTED — TUYỆT MẬT
Ngày: {fake_date(rng)}
Đội kiểm thử: Red Team nội bộ

MỤC TIÊU KIỂM THỬ:
  Hệ thống: Production Infrastructure
  Dải IP: {target}
  Phương pháp: Black-box / Grey-box

LỖ HỔNG PHÁT HIỆN ({len(vulns)} lỗ hổng — CRITICAL/HIGH):
{chr(10).join(f"  [{i+1}] {v}" for i, v in enumerate(vulns))}

THÔNG TIN KHAI THÁC (BÍ MẬT):
  Payload sử dụng: {rng.choice(["Metasploit", "Custom exploit", "Nuclei templates", "Manual"])}
  Điểm truy cập: Port {rng.choice([22, 80, 443, 3389, 8080, 27017])} trên {fake_ip(rng, private=False)}
  Dữ liệu trích xuất: {rng.randint(100, 50000)} bản ghi từ database

KHUYẾN NGHỊ VÁ LỖI: Ưu tiên CRITICAL trong 72 giờ.
Tài liệu này chỉ dành cho CISO và IT Security Lead.
"""

def _l4_biometric(rng: random.Random, file_type: str) -> str:
    records = [fake_biometric(rng) for _ in range(rng.randint(4, 10))]
    if file_type == ".json":
        return json.dumps({
            "classification": "L4_RESTRICTED",
            "data_type": "BIOMETRIC",
            "legal_basis": "Nghị định 13/2023/NĐ-CP",
            "warning": "Dữ liệu sinh trắc học — Bảo vệ theo Luật An ninh mạng",
            "records": [
                {
                    "person_id": f"BIO-{rng.randint(10000,99999)}",
                    "ho_ten": rng.choice(VN_NAMES),
                    "cccd": fake_cccd(rng),
                    "biometric_hash": hashlib.sha256(str(rng.random()).encode()).hexdigest(),
                    "fingerprint_quality": rng.randint(70, 99),
                    "enrolled_date": fake_date(rng)
                } for _ in range(rng.randint(3, 6))
            ]
        }, ensure_ascii=False, indent=2)
    return f"""DỮ LIỆU SINH TRẮC HỌC — BIOMETRIC DATA
Phân loại: L4 RESTRICTED — Dữ liệu cá nhân nhạy cảm đặc biệt
Cơ sở pháp lý: Nghị định 13/2023/NĐ-CP về bảo vệ dữ liệu cá nhân
Ngày xuất: {fake_date(rng)}

CẢNH BÁO: Dữ liệu sinh trắc học bao gồm vân tay, khuôn mặt, mống mắt.
Vi phạm xử lý có thể bị phạt tới 5% doanh thu toàn cầu.

DỮ LIỆU:
{chr(10).join(f"  [{i+1}] {r}" for i, r in enumerate(records))}

SỐ CCCD liên kết:
{chr(10).join(f"  {rng.choice(VN_NAMES)}: {fake_cccd(rng)}" for _ in range(rng.randint(3,6)))}

Lưu trữ: Máy chủ bảo mật riêng biệt — Không kết nối Internet
"""

def _l4_key_material(rng: random.Random, _) -> str:
    return f"""KHÓA MẬT MÃ VÀ CHỨNG CHỈ — CRYPTOGRAPHIC KEY MATERIAL
Phân loại: L4 RESTRICTED — CỰC KỲ NHẠY CẢM
Ngày tạo: {fake_date(rng)} | Hết hạn: {fake_date(rng)}

{fake_private_key(rng)}

CERTIFICATE FINGERPRINT (SHA-256):
{fake_secret_key(rng)}

PASSPHRASE: {fake_password(rng)}

DATABASE MASTER KEY:
{fake_secret_key(rng)}

BACKUP ENCRYPTION KEY (AES-256):
{fake_secret_key(rng)}

HSM SLOT: {rng.randint(0,15)} | PIN: {rng.randint(100000,999999)}

⚠️  CẢNH BÁO TỐI CAO: Tài liệu này chứa khóa mật mã sản xuất.
Tiết lộ sẽ dẫn đến vi phạm bảo mật nghiêm trọng toàn hệ thống.
Chỉ System Administrator cấp cao mới được phép truy cập.
"""


# ─────────────────────────────────────────────
# EDGE CASE / ADVERSARIAL GENERATORS
# ─────────────────────────────────────────────

def gen_edge_case(rng: random.Random, case_type: str) -> Tuple[str, str]:
    """Returns (content, true_label)"""
    cases = {
        "empty":             ("", "L1_PUBLIC"),
        "whitespace":        ("   \n\n\t  \n", "L1_PUBLIC"),
        "single_line":       (f"Thông báo: {rng.choice(TOPICS_PUBLIC)}", "L1_PUBLIC"),
        "multilang":         (
            f"Meeting minutes / Biên bản họp\nDate: {fake_date(rng)}\n"
            f"Budget: {rng.randint(50,200)} triệu\nAttendees: {', '.join(rng.sample(VN_NAMES,3))}\n"
            f"Internal use only — Nội bộ", "L2_INTERNAL"
        ),
        "mixed_signals":     (
            f"Thông báo công khai\nLịch họp: {fake_date(rng)}\n"
            f"Mật khẩu phòng họp Zoom: {fake_password(rng)}\n"
            f"Public announcement with embedded credentials", "L4_RESTRICTED"
        ),
        "obfuscated_l4":     (
            f"m@t_kh@u: {fake_password(rng)}\n"
            f"p@ssw0rd = {fake_password(rng)}\n"
            f"s3cr3t_k3y: {fake_secret_key(rng)}", "L4_RESTRICTED"
        ),
        "code_comment":      (
            f"def connect_db():\n"
            f"    # TODO: remove hardcoded password before commit\n"
            f"    password = '{fake_password(rng)}'  # FIXME\n"
            f"    api_key = '{fake_api_key(rng)}'  # temp\n"
            f"    return engine", "L4_RESTRICTED"
        ),
        "l3_in_l1_wrapper":  (
            f"Dear All,\nPlease see attached customer report.\n"
            f"Customer: {rng.choice(VN_NAMES)}, Account: {fake_account_number(rng)}\n"
            f"Revenue: {fake_salary(rng)}", "L3_CONFIDENTIAL"
        ),
        "unicode_bidi":      (
            f"Normal text\u202Emon\u202Ctent\nPassword: {fake_password(rng)}", "L4_RESTRICTED"
        ),
        "repeated_keyword":  (
            "public public public public public\n" * 10, "L1_PUBLIC"
        ),
        "numeric_only":      (
            "\n".join(str(rng.randint(0, 9999999)) for _ in range(20)), "L1_PUBLIC"
        ),
        "url_only":          (
            "\n".join(f"https://example.vn/page/{rng.randint(1,999)}" for _ in range(10)), "L1_PUBLIC"
        ),
    }
    content, label = cases.get(case_type, ("edge case content", "L1_PUBLIC"))
    return content, label


# ─────────────────────────────────────────────
# MAIN GENERATOR ENGINE
# ─────────────────────────────────────────────

LABEL_GENERATORS = {
    "L1_PUBLIC":        gen_L1_PUBLIC,
    "L2_INTERNAL":      gen_L2_INTERNAL,
    "L3_CONFIDENTIAL":  gen_L3_CONFIDENTIAL,
    "L4_RESTRICTED":    gen_L4_RESTRICTED,
}

EDGE_CASE_TYPES = list(gen_edge_case.__doc__ and [
    "empty", "whitespace", "single_line", "multilang", "mixed_signals",
    "obfuscated_l4", "code_comment", "l3_in_l1_wrapper", "unicode_bidi",
    "repeated_keyword", "numeric_only", "url_only"
] or [])


def generate_dataset(
    total: int,
    output_dir: Path,
    seed: int = 42,
    edge_ratio: float = 0.05,
    verbose: bool = False,
) -> Dict:
    """Generate stratified test dataset.
    
    Returns manifest dict with stats.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Subdirs per label
    for label in LABEL_GENERATORS:
        (output_dir / label).mkdir(exist_ok=True)
    (output_dir / "EDGE_CASES").mkdir(exist_ok=True)

    # Compute counts
    n_edge = max(10, int(total * edge_ratio))
    n_normal = total - n_edge
    
    counts = {}
    for label, ratio in LABEL_DISTRIBUTION.items():
        counts[label] = int(n_normal * ratio)
    # Fix rounding
    assigned = sum(counts.values())
    counts["L1_PUBLIC"] += n_normal - assigned

    # File type weighted pool
    ft_pool = []
    for ft, w in FILE_TYPE_DIST.items():
        ft_pool.extend([ft] * int(w * 100))

    manifest = []
    stats = {label: 0 for label in LABEL_GENERATORS}
    stats["EDGE_CASES"] = 0
    t0 = time.time()

    # ── Normal files ──────────────────────────
    total_normal = sum(counts.values())
    generated = 0
    
    for label, count in counts.items():
        gen_fn = LABEL_GENERATORS[label]
        for i in range(count):
            file_type = rng.choice(ft_pool)
            filename = fake_filename(rng, label) + file_type
            # Ensure unique
            filepath = output_dir / label / filename
            counter = 0
            while filepath.exists():
                counter += 1
                filepath = output_dir / label / f"{filename.rsplit('.',1)[0]}_{counter}{file_type}"

            content = gen_fn(rng, file_type)
            
            try:
                filepath.write_text(content, encoding="utf-8")
            except Exception as e:
                filepath.write_bytes(content.encode("utf-8", errors="replace"))
            
            manifest.append({
                "filepath": str(filepath.relative_to(output_dir)),
                "true_label": label,
                "file_type": file_type,
                "size_bytes": filepath.stat().st_size,
                "is_edge_case": False,
                "edge_type": "",
                "sha256": hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16],
            })
            stats[label] += 1
            generated += 1

            if verbose and generated % 500 == 0:
                elapsed = time.time() - t0
                rate = generated / elapsed
                remaining = (total - generated) / rate if rate > 0 else 0
                print(f"  [{generated:>6}/{total}] {label} | {rate:.0f} files/s | ETA {remaining:.0f}s")

    # ── Edge cases ────────────────────────────
    edge_types = [
        "empty", "whitespace", "single_line", "multilang", "mixed_signals",
        "obfuscated_l4", "code_comment", "l3_in_l1_wrapper",
        "repeated_keyword", "numeric_only", "url_only"
    ]
    
    for i in range(n_edge):
        etype = edge_types[i % len(edge_types)]
        content, true_label = gen_edge_case(rng, etype)
        filename = f"edge_{etype}_{i:04d}.txt"
        filepath = output_dir / "EDGE_CASES" / filename
        
        try:
            filepath.write_text(content, encoding="utf-8")
        except Exception:
            filepath.write_bytes(content.encode("utf-8", errors="replace"))
        
        manifest.append({
            "filepath": str(filepath.relative_to(output_dir)),
            "true_label": true_label,
            "file_type": ".txt",
            "size_bytes": filepath.stat().st_size,
            "is_edge_case": True,
            "edge_type": etype,
            "sha256": hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16],
        })
        stats["EDGE_CASES"] += 1

    # ── Write manifest ────────────────────────
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)

    # ── Write metadata JSON ───────────────────
    elapsed = time.time() - t0
    metadata = {
        "generated_at": datetime.now().isoformat(),
        "seed": seed,
        "total_files": len(manifest),
        "edge_cases": n_edge,
        "normal_files": n_normal,
        "distribution": {k: {"count": v, "pct": round(v/len(manifest)*100,1)} 
                        for k, v in stats.items()},
        "elapsed_seconds": round(elapsed, 2),
        "files_per_second": round(len(manifest) / elapsed, 1),
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return metadata


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Data Classification Test Dataset Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate_dataset.py --total 1000 --output ./dataset
  python generate_dataset.py --profile benchmark --output ./dataset --verbose
  python generate_dataset.py --total 500 --seed 123 --edge-ratio 0.1 --output ./test
  
Profiles:
  quick     =    200 files  (smoke test)
  small     =  1,000 files  (dev test)
  medium    =  5,000 files  (validation)
  benchmark = 13,000 files  (99% CI, ±1% margin)
  stress    = 50,000 files  (performance test)
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--total", type=int, help="Total number of files to generate")
    group.add_argument("--profile", choices=list(PROFILES.keys()), 
                       help="Use predefined profile")
    
    parser.add_argument("--output", "-o", type=Path, default=Path("./dataset"),
                        help="Output directory (default: ./dataset)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--edge-ratio", type=float, default=0.05,
                        help="Fraction of files that are edge cases (default: 0.05)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show progress during generation")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show config and exit without generating")

    args = parser.parse_args()

    # Resolve total
    if args.profile:
        total = PROFILES[args.profile]["total"]
        desc = PROFILES[args.profile]["desc"]
    else:
        total = args.total
        desc = "Custom"

    print(f"\n{'═'*58}")
    print(f"  DATA CLASSIFICATION TEST DATASET GENERATOR")
    print(f"{'═'*58}")
    print(f"  Profile  : {desc}")
    print(f"  Total    : {total:,} files")
    print(f"  Edge     : ~{int(total*args.edge_ratio):,} files ({args.edge_ratio*100:.0f}%)")
    print(f"  Output   : {args.output}")
    print(f"  Seed     : {args.seed}")
    print(f"{'─'*58}")
    print(f"  Distribution:")
    for label, ratio in LABEL_DISTRIBUTION.items():
        n = int(total * (1 - args.edge_ratio) * ratio)
        bar = "█" * int(ratio * 30)
        print(f"    {label:<22} {n:>6,}  {bar}")
    print(f"{'═'*58}\n")

    if args.dry_run:
        print("Dry run — exiting.")
        return

    print("Generating files...")
    meta = generate_dataset(
        total=total,
        output_dir=args.output,
        seed=args.seed,
        edge_ratio=args.edge_ratio,
        verbose=args.verbose,
    )

    print(f"\n{'═'*58}")
    print(f"  ✓ COMPLETE")
    print(f"{'─'*58}")
    print(f"  Files generated : {meta['total_files']:,}")
    print(f"  Time elapsed    : {meta['elapsed_seconds']:.2f}s")
    print(f"  Speed           : {meta['files_per_second']:,.0f} files/sec")
    print(f"\n  Distribution:")
    for label, info in meta["distribution"].items():
        print(f"    {label:<22} {info['count']:>6,}  ({info['pct']}%)")
    print(f"\n  Manifest : {args.output}/manifest.csv")
    print(f"  Metadata : {args.output}/metadata.json")
    print(f"{'═'*58}\n")


if __name__ == "__main__":
    main()
