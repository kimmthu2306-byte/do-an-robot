"""Bước 1: đọc và làm sạch dữ liệu UR3 CobotOps, đếm số dòng lỗi.

Đầu vào : data/raw/dataset_02052023.xlsx (chỉ đọc, không sửa)
Đầu ra  : data/processed/du_lieu_sach.csv
          results/01_tom_tat_lam_sach.csv
"""

import sys
from pathlib import Path

import pandas as pd

# In được tiếng Việt trên cửa sổ lệnh của Windows
sys.stdout.reconfigure(encoding="utf-8")

# Đường dẫn tính từ thư mục gốc của dự án, nên chạy từ đâu cũng được
GOC = Path(__file__).resolve().parent.parent
FILE_GOC = GOC / "data" / "raw" / "dataset_02052023.xlsx"
FILE_SACH = GOC / "data" / "processed" / "du_lieu_sach.csv"
FILE_TOM_TAT = GOC / "results" / "01_tom_tat_lam_sach.csv"

# Khoảng cách giữa hai dòng liên tiếp dài hơn mức này (giây) thì coi là bị ngắt
NGUONG_NGAT_GIAY = 5


def dem_dot(co_loi):
    """Đếm số đợt lỗi: các dòng lỗi liền nhau được tính là một đợt."""
    return int((co_loi & ~co_loi.shift(fill_value=False)).sum())


# --- 1. Đọc file gốc ---
df = pd.read_excel(FILE_GOC)
so_dong_goc, so_cot_goc = df.shape

# --- 2. Sửa tên cột cho thống nhất ---
# "cycle " bị thừa dấu cách; "Temperature_T0" khác kiểu với Temperature_J1..J5
df.columns = df.columns.str.strip()
df = df.rename(columns={"Temperature_T0": "Temperature_J0", "cycle": "Cycle"})

# --- 3. Đổi thời gian từ dạng chữ sang kiểu ngày giờ rồi sắp xếp ---
# Một số ô có thêm dấu ngoặc kép bao quanh nên phải bỏ đi trước
co_ngoac_kep = int(df["Timestamp"].str.contains('"').sum())
df["Timestamp"] = pd.to_datetime(
    df["Timestamp"].str.strip('" '), format="ISO8601", utc=True
)
df = df.sort_values("Timestamp").reset_index(drop=True)

# --- 4. Bỏ dòng trùng ---
# Không tính cột Num vì đó chỉ là số thứ tự
trung = df.duplicated(subset=[c for c in df.columns if c != "Num"])
df = df[~trung]

# --- 5. Bỏ các dòng mất tín hiệu ---
# Ở những dòng này các cảm biến trống cùng lúc và trống cả nhãn dừng bảo vệ.
# Không điền giá trị thay thế, vì như vậy là tự đặt ra nhãn lỗi.
cot_cam_bien = [
    c for c in df.columns
    if c.startswith(("Current_", "Temperature_", "Speed_", "Tool_"))
]
thieu = df[cot_cam_bien + ["Robot_ProtectiveStop"]].isna().any(axis=1)
df = df[~thieu].reset_index(drop=True)

# --- 6. Tạo nhãn lỗi chung (1 = có lỗi, 0 = bình thường) ---
df["Robot_ProtectiveStop"] = df["Robot_ProtectiveStop"].astype(int)
df["grip_lost"] = df["grip_lost"].astype(int)
dung = df["Robot_ProtectiveStop"] == 1
tuot = df["grip_lost"] == 1
df["Loi"] = (dung | tuot).astype(int)

# --- 7. Tìm các chỗ bị ngắt thời gian ---
khoang_cach = df["Timestamp"].diff().dt.total_seconds()
cho_ngat = df.loc[khoang_cach > NGUONG_NGAT_GIAY, ["Num", "Timestamp"]].assign(
    So_giay_ngat=khoang_cach
)

# --- 8. Lưu dữ liệu sạch và bảng tóm tắt ---
n = len(df)
tom_tat = pd.DataFrame(
    [
        ("Số dòng gốc", so_dong_goc),
        ("Số cột gốc", so_cot_goc),
        ("Ô thời gian thừa dấu ngoặc kép (đã sửa)", co_ngoac_kep),
        ("Dòng trùng đã bỏ", int(trung.sum())),
        ("Dòng mất tín hiệu đã bỏ", int(thieu.sum())),
        ("Số dòng sau làm sạch", n),
        ("Dòng bình thường", int((df["Loi"] == 0).sum())),
        ("Dòng lỗi (ít nhất một loại)", int(df["Loi"].sum())),
        ("Tỉ lệ dòng lỗi (%)", round(100 * df["Loi"].mean(), 2)),
        ("Dòng dừng bảo vệ", int(dung.sum())),
        ("Dòng mất kẹp", int(tuot.sum())),
        ("Dòng có cả hai lỗi", int((dung & tuot).sum())),
        ("Số đợt lỗi liên tục", dem_dot(df["Loi"] == 1)),
    ],
    columns=["Chỉ tiêu", "Giá trị"],
)

FILE_SACH.parent.mkdir(parents=True, exist_ok=True)
FILE_TOM_TAT.parent.mkdir(parents=True, exist_ok=True)
# Ghi mọi mốc thời gian cùng một định dạng để bước sau đọc lại không bị lỗi
df.to_csv(FILE_SACH, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
# Đổi số sang chữ để số nguyên không bị ghi thành dạng 7409.0
tom_tat["Giá trị"] = tom_tat["Giá trị"].map("{:g}".format)
# utf-8-sig để Excel hiển thị đúng tiếng Việt
tom_tat.to_csv(FILE_TOM_TAT, index=False, encoding="utf-8-sig")

for ten, gia_tri in tom_tat.itertuples(index=False):
    print(f"{ten:<42} {gia_tri}")
print("\nThời gian (UTC):", df["Timestamp"].min(), "->", df["Timestamp"].max())
print("\nCác chỗ bị ngắt thời gian:")
print(cho_ngat.to_string(index=False))
print("\nĐã lưu:", FILE_SACH.relative_to(GOC), "và", FILE_TOM_TAT.relative_to(GOC))
