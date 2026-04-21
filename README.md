# Data Classification Test Dataset Generator

Bộ công cụ sinh và đánh giá dữ liệu test cho classifier 4 mức phân loại.

## Cài đặt

```bash
# Chỉ cần Python 3.8+ — không cần thư viện ngoài
python3 --version
```

## Sinh dữ liệu test

```bash
# Nhanh (200 files) — smoke test
python3 generate_dataset.py --profile quick --output ./dataset

# Benchmark đầy đủ (13,000 files — 99% CI, ±1% margin)
python3 generate_dataset.py --profile benchmark --output ./dataset --verbose

# Tùy chỉnh
python3 generate_dataset.py --total 5000 --seed 123 --edge-ratio 0.08 --output ./dataset

# Dry run — xem config trước khi chạy
python3 generate_dataset.py --profile benchmark --output ./dataset --dry-run
```

### Profiles có sẵn

| Profile   | Files  | Mục đích                        |
|-----------|--------|---------------------------------|
| quick     | 200    | Smoke test nhanh                |
| small     | 1,000  | Dev / debug                     |
| medium    | 5,000  | Validation                      |
| benchmark | 13,000 | Benchmark thống kê (99% CI ±1%) |
| stress    | 50,000 | Performance / load test         |

## Cấu trúc output

```
dataset/
├── L1_PUBLIC/               ← File công khai
│   ├── thong-bao-125.txt
│   ├── newsletter-189.md
│   └── ...
├── L2_INTERNAL/             ← File nội bộ
│   ├── bao-cao-thang-034.txt
│   └── ...
├── L3_CONFIDENTIAL/         ← File bảo mật
│   ├── hop-dong-bao-mat-071.txt
│   └── ...
├── L4_RESTRICTED/           ← File tối mật
│   ├── credentials-220.json
│   └── ...
├── EDGE_CASES/              ← Trường hợp khó/đặc biệt
│   ├── edge_empty_0000.txt
│   ├── edge_obfuscated_l4_0005.txt
│   └── ...
├── manifest.csv             ← Ground truth cho evaluation
└── metadata.json            ← Thống kê generation
```

### manifest.csv format

```csv
filepath,true_label,file_type,size_bytes,is_edge_case,edge_type,sha256
L1_PUBLIC/thong-bao-125.txt,L1_PUBLIC,.txt,522,False,,f62db99d
EDGE_CASES/edge_obfuscated_l4_0005.txt,L4_RESTRICTED,.txt,89,True,obfuscated_l4,96fd5c67
```

## Đánh giá classifier

```bash
# Mô phỏng classifier để test evaluator
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate perfect
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate realistic
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate poor

# Đánh giá classifier thực
python3 evaluate.py --manifest ./dataset/manifest.csv --predictions ./my_predictions.csv

# Lưu kết quả JSON
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate realistic \
    --save-json ./report.json

# Bỏ qua edge cases
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate realistic --no-edge
```

### Predictions CSV format (input cho classifier thực)

```csv
filepath,predicted_label
L1_PUBLIC/thong-bao-125.txt,L1_PUBLIC
L4_RESTRICTED/credentials-220.json,L4_RESTRICTED
```

## Tích hợp vào CI/CD

```bash
# Exit code 0 = pass, 1 = fail — dùng được trong CI
python3 evaluate.py --manifest ./dataset/manifest.csv \
    --predictions ./predictions.csv \
    --save-json ./report.json
echo "Exit code: $?"
```

## Chỉ số đánh giá

Bộ evaluator kiểm tra **12 targets** song song:

| Target | Ngưỡng | Lý do |
|--------|--------|-------|
| Accuracy tổng | ≥ 98% | Yêu cầu ban đầu |
| Macro-F1 | ≥ 0.97 | Đảm bảo đều tay 4 lớp |
| MCC | ≥ 0.97 | Robust với imbalanced data |
| Precision mỗi lớp | ≥ 97% | Ít false positive |
| Recall mỗi lớp | ≥ 97% | Ít false negative |
| **Recall L4_RESTRICTED** | **≥ 99.5%** | **Security critical** |

## Edge Cases được sinh

| Edge Type | Ground Truth | Mô tả |
|-----------|-------------|-------|
| empty | L1_PUBLIC | File rỗng |
| whitespace | L1_PUBLIC | Chỉ khoảng trắng |
| single_line | L1_PUBLIC | 1 dòng ngắn |
| multilang | L2_INTERNAL | Tiếng Việt + English |
| mixed_signals | L4_RESTRICTED | Public wrapper chứa password |
| obfuscated_l4 | L4_RESTRICTED | m@t_kh@u, p@ssw0rd |
| code_comment | L4_RESTRICTED | Secret trong comment code |
| l3_in_l1_wrapper | L3_CONFIDENTIAL | Email thường chứa data khách hàng |
| repeated_keyword | L1_PUBLIC | Keyword lặp nhiều lần |
| numeric_only | L1_PUBLIC | Chỉ có số |
| url_only | L1_PUBLIC | Chỉ có URLs |

## Phân phối mặc định

```
L1_PUBLIC        31%  ████████████████████████████████
L2_INTERNAL      27%  ████████████████████████████
L3_CONFIDENTIAL  23%  ████████████████████████
L4_RESTRICTED    19%  ████████████████████
EDGE_CASES        5%  ████░ (tùy --edge-ratio)
```

## Tái lập kết quả

```bash
# Seed cố định → kết quả giống nhau 100%
python3 generate_dataset.py --profile benchmark --output ./dataset --seed 42
python3 evaluate.py --manifest ./dataset/manifest.csv --simulate realistic --seed 42
```
