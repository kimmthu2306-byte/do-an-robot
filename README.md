# Ứng dụng học máy phát hiện lỗi vận hành của robot công nghiệp từ dữ liệu cảm biến

Đồ án so sánh Logistic Regression và Random Forest trong việc phát hiện lỗi của cánh tay robot UR3 từ dữ liệu cảm biến (dòng điện, nhiệt độ, tốc độ khớp).

## Nguồn dữ liệu

Bộ dữ liệu **UR3 CobotOps**, UCI Machine Learning Repository, giấy phép CC BY 4.0.

> Tyrovolas, M., Aliev, K., Antonelli, D., & Stylios, C. (2024). *UR3 CobotOps* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891

File gốc `data/raw/dataset_02052023.xlsx` được giữ nguyên, code chỉ đọc file này.

## Cài đặt

Cần Python 3.13 trên Windows. Mở PowerShell tại thư mục dự án và chạy:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Cách chạy

```powershell
.\.venv\Scripts\python.exe src\01_lam_sach.py
.\.venv\Scripts\python.exe src\02_bieu_do.py
.\.venv\Scripts\python.exe src\03_dac_trung.py
.\.venv\Scripts\python.exe src\04_huan_luyen.py
.\.venv\Scripts\python.exe src\05_danh_gia.py
```

Muốn vẽ lại hình của bước 5 mà không chấm lại test, thêm `--chi-ve` vào cuối lệnh.

| Bước | File | Kết quả | Trạng thái |
|---|---|---|---|
| 1. Làm sạch dữ liệu | `src/01_lam_sach.py` | `data/processed/du_lieu_sach.csv`, `results/01_tom_tat_lam_sach.csv` | Xong |
| 2. Vẽ biểu đồ | `src/02_bieu_do.py` | `images/02_*.png`, `results/02_so_sanh_cam_bien.csv`, `results/02_tuong_quan.csv` | Xong |
| 3. Tạo đặc trưng | `src/03_dac_trung.py` | `data/processed/dac_trung_co_nhiet_do.csv`, `data/processed/dac_trung_khong_nhiet_do.csv`, `results/03_danh_sach_dac_trung.csv` | Xong |
| 4. Huấn luyện mô hình | `src/04_huan_luyen.py` | `results/04_chia_tap.csv`, `results/04_so_sanh_mo_hinh.csv` | Xong |
| 5. Đánh giá | `src/05_danh_gia.py` | `results/05_*.csv`, `images/05_*.png` | Xong |

## Cấu trúc thư mục

```
data/raw/         dữ liệu gốc, không sửa
data/processed/   dữ liệu đã làm sạch
src/              code, mỗi bước một file
images/           biểu đồ
results/          bảng kết quả
```
