"""Bước 4: so sánh mô hình, chọn bộ đặc trưng và ngưỡng cảnh báo trên validation.

Đầu vào : data/processed/dac_trung_*.csv, results/03_danh_sach_dac_trung.csv (bước 3)
Đầu ra  : results/04_chia_tap.csv
          results/04_so_sanh_mo_hinh.csv

Dữ liệu được chia theo thời gian: [ huấn luyện | validation | test ].
Tập test chỉ được đếm số dòng, số lỗi. Không mô hình nào chạy trên test ở bước này.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
FILE_BO = {
    "Có nhiệt độ": GOC / "data" / "processed" / "dac_trung_co_nhiet_do.csv",
    "Không nhiệt độ": GOC / "data" / "processed" / "dac_trung_khong_nhiet_do.csv",
}
FILE_DANH_SACH = GOC / "results" / "03_danh_sach_dac_trung.csv"
FILE_CHIA_TAP = GOC / "results" / "04_chia_tap.csv"
FILE_SO_SANH = GOC / "results" / "04_so_sanh_mo_hinh.csv"

TI_LE_TRAIN = 0.8        # 80% đầu là train, 20% cuối là test
TI_LE_HUAN_LUYEN = 0.8   # trong train: 80% đầu để học, 20% cuối là validation
CAC_NGUONG = np.round(np.arange(0.01, 1.00, 0.01), 2)


def diem_cat(loi, vi_tri):
    """Dời điểm cắt tới chỗ gần nhất không nằm giữa một đợt lỗi.

    Cắt tại k nghĩa là dòng k-1 ở bên trái, dòng k ở bên phải. Nếu cả hai cùng
    là lỗi thì điểm cắt đang chia đôi một đợt.
    """
    hop_le = [k for k in range(1, len(loi)) if not (loi[k - 1] == 1 and loi[k] == 1)]
    return min(hop_le, key=lambda k: abs(k - vi_tri))


def tao_mo_hinh():
    """Tạo mới hai mô hình, các tham số không nêu ở đây để mặc định."""
    return {
        # Nằm chung trong pipeline nên chuẩn hóa chỉ học từ dữ liệu đưa vào fit()
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42),
        ),
        # Random Forest không cần chuẩn hóa
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42, n_jobs=4
        ),
    }


def tinh_diem(y, du_doan):
    """F1, precision, recall của lớp lỗi và số cảnh báo đúng, sai, bỏ sót."""
    return {
        "F1": f1_score(y, du_doan, zero_division=0),
        "Precision": precision_score(y, du_doan, zero_division=0),
        "Recall": recall_score(y, du_doan, zero_division=0),
        "Bắt đúng lỗi": int(((du_doan == 1) & (y == 1)).sum()),
        "Báo nhầm": int(((du_doan == 1) & (y == 0)).sum()),
        "Bỏ sót lỗi": int(((du_doan == 0) & (y == 1)).sum()),
    }


def main():
    danh_sach = pd.read_csv(FILE_DANH_SACH, encoding="utf-8-sig")
    du_lieu = {ten: pd.read_csv(f, parse_dates=["Timestamp"]) for ten, f in FILE_BO.items()}

    # --- 1. Chia tập theo thời gian ---
    chung = du_lieu["Có nhiệt độ"][["Num", "Timestamp", "Loi"]]
    if not chung["Timestamp"].is_monotonic_increasing:
        raise ValueError("Dữ liệu chưa sắp xếp theo thời gian")
    loi = chung["Loi"].to_numpy()
    cat_test = diem_cat(loi, round(len(loi) * TI_LE_TRAIN))
    cat_val = diem_cat(loi[:cat_test], round(cat_test * TI_LE_HUAN_LUYEN))

    hang = []
    for ten, a, b in [("Huấn luyện", 0, cat_val), ("Validation", cat_val, cat_test),
                      ("Test (để dành)", cat_test, len(loi))]:
        p = chung.iloc[a:b]
        hang.append({
            "Tập": ten, "Số dòng": b - a, "Số dòng lỗi": int(p["Loi"].sum()),
            "Tỉ lệ lỗi (%)": round(100 * p["Loi"].mean(), 2),
            "Num đầu": p["Num"].iloc[0], "Num cuối": p["Num"].iloc[-1],
            "Bắt đầu (UTC)": p["Timestamp"].iloc[0].strftime("%H:%M:%S"),
            "Kết thúc (UTC)": p["Timestamp"].iloc[-1].strftime("%H:%M:%S"),
        })
    chia_tap = pd.DataFrame(hang)
    chia_tap.to_csv(FILE_CHIA_TAP, index=False, encoding="utf-8-sig")
    print(chia_tap.to_string(index=False))

    # Từ đây chỉ còn 80% train, tập test bị bỏ khỏi bộ nhớ
    du_lieu = {ten: bang.iloc[:cat_test] for ten, bang in du_lieu.items()}
    y_hoc, y_val = loi[:cat_val], loi[cat_val:cat_test]

    # --- 2. Mốc so sánh: luôn đoán "bình thường" ---
    ket_qua = [{"Mô hình": "Luôn đoán bình thường", "Bộ đặc trưng": "-",
                **tinh_diem(y_val, np.zeros_like(y_val))}]

    # --- 3. Huấn luyện từng mô hình với từng bộ đặc trưng ---
    for ten_bo, bang in du_lieu.items():
        cot = danh_sach.loc[danh_sach[f"Bộ {ten_bo[0].lower()}{ten_bo[1:]}"] == 1,
                            "Đặc trưng"].tolist()
        x_hoc, x_val = bang[cot].iloc[:cat_val], bang[cot].iloc[cat_val:]
        for ten_mh, mo_hinh in tao_mo_hinh().items():
            mo_hinh.fit(x_hoc, y_hoc)
            xac_suat = mo_hinh.predict_proba(x_val)[:, 1]
            # Thử từng ngưỡng, giữ ngưỡng có F1 lớp lỗi cao nhất trên validation
            f1 = [f1_score(y_val, (xac_suat >= n).astype(int), zero_division=0)
                  for n in CAC_NGUONG]
            nguong = CAC_NGUONG[int(np.argmax(f1))]
            ket_qua.append({
                "Mô hình": ten_mh, "Bộ đặc trưng": ten_bo, "Ngưỡng": nguong,
                **tinh_diem(y_val, (xac_suat >= nguong).astype(int)),
                "F1 ở ngưỡng 0,5": f1_score(
                    y_val, (xac_suat >= 0.5).astype(int), zero_division=0),
            })

    # --- 4. Chọn phương án có F1 cao nhất ---
    so_sanh = pd.DataFrame(ket_qua)
    so_sanh["Được chọn"] = (so_sanh.index == so_sanh["F1"].idxmax()).astype(int)
    so_sanh.round(4).to_csv(FILE_SO_SANH, index=False, encoding="utf-8-sig")
    print("\nKết quả trên validation (điểm của lớp lỗi):")
    print(so_sanh.round(3).to_string(index=False, na_rep="-"))
    print("\nĐã lưu:", FILE_CHIA_TAP.relative_to(GOC), "và", FILE_SO_SANH.relative_to(GOC))


if __name__ == "__main__":
    main()
