"""Bước 3: tạo đặc trưng cho mô hình.

Đầu vào : data/processed/du_lieu_sach.csv (kết quả của bước 1)
Đầu ra  : data/processed/dac_trung_co_nhiet_do.csv
          data/processed/dac_trung_khong_nhiet_do.csv
          results/03_danh_sach_dac_trung.csv

Chưa chuẩn hóa ở bước này. Bước 4 sẽ tính chuẩn hóa chỉ trên tập train.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
FILE_SACH = GOC / "data" / "processed" / "du_lieu_sach.csv"
FILE_CO_NHIET = GOC / "data" / "processed" / "dac_trung_co_nhiet_do.csv"
FILE_KHONG_NHIET = GOC / "data" / "processed" / "dac_trung_khong_nhiet_do.csv"
FILE_DANH_SACH = GOC / "results" / "03_danh_sach_dac_trung.csv"

SO_DONG_CUA_SO = 5     # số dòng gần nhất, gồm cả dòng hiện tại
NGUONG_NGAT_GIAY = 5   # giống bước 1: cách nhau hơn 5 giây là bị ngắt

# Các cột đi kèm để chia tập và tra cứu, KHÔNG được đưa vào mô hình làm đặc trưng
COT_KEM = ["Num", "Timestamp", "Loi"]

KHOP = [f"J{i}" for i in range(6)]
DONG_DIEN = [f"Current_{k}" for k in KHOP]
NHIET_DO = [f"Temperature_{k}" for k in KHOP]
TOC_DO = [f"Speed_{k}" for k in KHOP]
CAM_BIEN = DONG_DIEN + ["Tool_current"] + NHIET_DO + TOC_DO  # đúng 19 cột


def danh_so_doan(thoi_gian):
    """Đánh số các đoạn dữ liệu liên tục, qua mỗi khoảng ngắt thì sang đoạn mới."""
    return (thoi_gian.diff().dt.total_seconds() > NGUONG_NGAT_GIAY).cumsum()


def tao_dac_trung(df):
    """Trả về bảng đặc trưng và bảng liệt kê từng đặc trưng thuộc nhóm nào."""
    goc = df[CAM_BIEN]

    # Nhóm 2: trị tuyệt đối. Không làm với Tool_current vì cột này không có số âm,
    # lấy trị tuyệt đối sẽ ra một cột trùng hệt cột gốc.
    tri_td = df[DONG_DIEN + TOC_DO].abs().add_suffix("_abs")

    # Nhóm 3 và 4: tính trên các dòng gần nhất, riêng trong từng đoạn liên tục.
    # rolling chỉ nhìn dòng hiện tại và các dòng trước, không nhìn dòng sau.
    # min_periods=1: đầu đoạn chưa đủ 5 dòng thì dùng số dòng đang có.
    cua_so = goc.groupby(danh_so_doan(df["Timestamp"])).rolling(
        SO_DONG_CUA_SO, min_periods=1
    )
    trung_binh = cua_so.mean().droplevel(0).add_suffix("_tb5")
    # ddof=0: chia cho n, nhờ vậy dòng đầu đoạn (chỉ có 1 dòng) cho kết quả 0
    # thay vì ô trống
    do_lech = cua_so.std(ddof=0).droplevel(0).add_suffix("_dlc5")

    nhom = {
        "1. Cảm biến gốc": goc,
        "2. Trị tuyệt đối": tri_td,
        "3. Trung bình 5 dòng": trung_binh,
        "4. Độ lệch chuẩn 5 dòng": do_lech,
    }
    danh_sach = pd.DataFrame(
        [(cot, ten) for ten, bang in nhom.items() for cot in bang.columns],
        columns=["Đặc trưng", "Nhóm"],
    )
    la_nhiet_do = danh_sach["Đặc trưng"].str.startswith("Temperature_")
    danh_sach["Bộ có nhiệt độ"] = 1
    danh_sach["Bộ không nhiệt độ"] = (~la_nhiet_do).astype(int)
    return pd.concat(nhom.values(), axis=1), danh_sach


def kiem_tra(dac_trung, so_dong):
    """Dừng chương trình nếu bảng đặc trưng có vấn đề."""
    if len(dac_trung) != so_dong:
        raise ValueError("Số dòng đặc trưng khác số dòng dữ liệu sạch")
    if not np.isfinite(dac_trung.to_numpy()).all():
        raise ValueError("Còn ô trống hoặc giá trị vô cực trong đặc trưng")
    if dac_trung.columns.duplicated().any():
        raise ValueError("Có tên đặc trưng bị trùng")
    # Mọi đặc trưng phải bắt nguồn từ 19 cột cảm biến, không từ thời gian,
    # Cycle hay các cột nhãn
    goc = dac_trung.columns.str.replace(r"_(abs|tb5|dlc5)$", "", regex=True)
    if not set(goc) <= set(CAM_BIEN):
        raise ValueError("Có đặc trưng không bắt nguồn từ cảm biến")


def main():
    df = pd.read_csv(FILE_SACH, parse_dates=["Timestamp"])
    dac_trung, danh_sach = tao_dac_trung(df)
    kiem_tra(dac_trung, len(df))

    doan = danh_so_doan(df["Timestamp"])
    print("Số dòng của từng đoạn liên tục:", doan.value_counts().sort_index().tolist())
    print("\nSố đặc trưng theo nhóm:")
    print(danh_sach.groupby("Nhóm")[["Bộ có nhiệt độ", "Bộ không nhiệt độ"]].sum().to_string())

    FILE_DANH_SACH.parent.mkdir(exist_ok=True)
    danh_sach.to_csv(FILE_DANH_SACH, index=False, encoding="utf-8-sig")
    print()
    for ten_bo, file in [("Bộ có nhiệt độ", FILE_CO_NHIET),
                         ("Bộ không nhiệt độ", FILE_KHONG_NHIET)]:
        cot = danh_sach.loc[danh_sach[ten_bo] == 1, "Đặc trưng"].tolist()
        bang = pd.concat([df[COT_KEM], dac_trung[cot]], axis=1)
        bang.to_csv(file, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")
        print(f"{ten_bo}: {len(bang)} dòng, {len(cot)} đặc trưng,",
              f"{int(bang.isna().sum().sum())} ô trống -> {file.relative_to(GOC)}")


if __name__ == "__main__":
    main()
