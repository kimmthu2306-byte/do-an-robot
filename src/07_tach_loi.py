"""Bước 7: một mô hình chung hay hai mô hình riêng cho dừng bảo vệ và mất kẹp?

Đầu vào : data/processed/*.csv, results/04_chia_tap.csv
Đầu ra  : results/07_so_sanh_tach_loi.csv   điểm trung bình của từng cách làm
          results/07_theo_luot.csv          điểm từng lượt (trung bình các seed)

Chỉ đọc 80% dữ liệu đầu, dùng đúng 5 lượt theo thời gian và cách chọn ngưỡng của
bước 6. Đây là phân tích bổ sung, không thay kết quả chính ở bước 5.

Hai cách làm, đều dùng Random Forest với tham số của bước 5:
  Chung : một mô hình học nhãn "có lỗi bất kỳ".
  Tách  : hai mô hình, mỗi mô hình học một loại lỗi. Điểm gộp là
          1 - (1 - p_dừng)(1 - p_kẹp), rồi dùng một ngưỡng như cách Chung.

Tiêu chí chính, chốt trước khi chạy: F1 trung bình khi phát hiện lỗi bất kỳ, với bộ
có nhiệt độ. Bộ không nhiệt độ chỉ để đối chiếu.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
THU_MUC_BANG = GOC / "results"
FILE_SACH = GOC / "data" / "processed" / "du_lieu_sach.csv"

# Dùng lại dữ liệu, cách chia và cách chấm của bước 6
_mo_ta = importlib.util.spec_from_file_location("buoc6", GOC / "src" / "06_tinh_chinh.py")
buoc6 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc6)

CAC_SEED = [1, 2, 3]
LOAI = {"dừng bảo vệ": "Robot_ProtectiveStop", "mất kẹp": "grip_lost"}
CHUNG, TACH = "Một mô hình chung", "Hai mô hình riêng"


def hoc_va_doan(mo_hinh, x, y, hoc_den, cham_den):
    """Học trên [0, hoc_den), trả về xác suất trên [hoc_den, cham_den)."""
    return mo_hinh.fit(x[:hoc_den], y[:hoc_den]).predict_proba(x[hoc_den:cham_den])[:, 1]


def ti_le_dot(nhan, canh_bao):
    """Tỉ lệ đợt lỗi có ít nhất một dòng được cảnh báo."""
    bat_dau = (nhan == 1) & (np.r_[0, nhan[:-1]] == 0)
    dot = np.where(nhan == 1, bat_dau.cumsum(), 0)
    return len(set(dot[(dot > 0) & (canh_bao == 1)])) / dot.max()


def cham(nhan_phan, p_chung, p_rieng):
    """Chấm hai cách làm trên cả 5 lượt.

    nhan_phan: danh sách bảng nhãn từng phần; p_chung: điểm mô hình chung từng phần;
    p_rieng[loại]: điểm mô hình riêng từng phần. Phần 0 là phần mồi của bước 6, chỉ
    dùng để chọn ngưỡng; phần 1..5 là phần chấm của lượt 1..5.
    """
    y_phan = [n["Loi"].to_numpy() for n in nhan_phan]
    p_gop = [1 - (1 - a) * (1 - b) for a, b in zip(*p_rieng.values())]
    ra = []
    for cach, p in [(CHUNG, p_chung), (TACH, p_gop)]:
        diem = buoc6.cham_cac_luot(y_phan, p).set_index("Lượt")
        for k in diem.index:
            nhan = nhan_phan[k]
            canh_bao = (p[k] >= diem.loc[k, "Ngưỡng"]).astype(int)
            for loai, cot in LOAI.items():
                la = nhan[cot].to_numpy()
                diem.loc[k, f"Recall {loai}"] = canh_bao[la == 1].mean()
                diem.loc[k, f"Tỉ lệ đợt {loai}"] = ti_le_dot(la, canh_bao)
                # AP của riêng một loại: bỏ các dòng chỉ có loại kia, để mô hình
                # chung không bị trừ điểm vì báo đúng loại lỗi còn lại
                giu = (la == 1) | (y_phan[k] == 0)
                diem_loai = p_chung[k] if cach == CHUNG else p_rieng[loai][k]
                diem.loc[k, f"AP {loai}"] = average_precision_score(la[giu], diem_loai[giu])
        ra.append(diem.reset_index().assign(**{"Cách làm": cach}))
    return pd.concat(ra)


def main():
    du_lieu, y, khoi = buoc6.doc_du_lieu()
    nhan = pd.read_csv(FILE_SACH, usecols=["Loi", *LOAI.values()], nrows=len(y))
    if not np.array_equal(nhan["Loi"].to_numpy(), y):
        raise ValueError("Nhãn không khớp với bộ đặc trưng")
    cac_phan = range(buoc6.SO_LUOT + 1)  # phần mồi và 5 phần chấm
    nhan_phan = [nhan.iloc[khoi[k]:khoi[k + 1]] for k in cac_phan]

    # --- 1. Huấn luyện song song ---
    muc_tieu = {"chung": "Loi", **LOAI}
    viec = [(bo, seed, ten, k) for bo in du_lieu for seed in CAC_SEED
            for ten in muc_tieu for k in cac_phan]
    kq = Parallel(n_jobs=buoc6.SO_TIEN_TRINH)(
        delayed(hoc_va_doan)(
            buoc6.tao_mo_hinh(buoc6.RF, buoc6.HIEN_TAI[2], seed),
            du_lieu[bo], nhan[muc_tieu[ten]].to_numpy(), khoi[k], khoi[k + 1])
        for bo, seed, ten, k in viec)
    p = dict(zip(viec, kq))

    # --- 2. Chấm điểm ---
    bang = []
    for bo in du_lieu:
        for seed in CAC_SEED:
            diem = cham(nhan_phan, [p[bo, seed, "chung", k] for k in cac_phan],
                        {t: [p[bo, seed, t, k] for k in cac_phan] for t in LOAI})
            bang.append(diem.assign(**{"Bộ đặc trưng": bo, "Seed": seed}))
    bang = pd.concat(bang)
    khoa = ["Bộ đặc trưng", "Cách làm"]
    so = [c for c in bang.columns if c not in (*khoa, "Lượt", "Seed")]
    theo_luot = bang.groupby([*khoa, "Lượt"])[so].mean()  # trung bình các seed
    theo_luot.round(4).reset_index().to_csv(
        THU_MUC_BANG / "07_theo_luot.csv", index=False, encoding="utf-8-sig")

    chi_so = ["F1", "Precision", "Recall", "AP"] + [
        f"{c} {t}" for t in LOAI for c in ("Recall", "Tỉ lệ đợt", "AP")]
    hang = []
    for bo in du_lieu:
        chung, tach = theo_luot.loc[(bo, CHUNG)], theo_luot.loc[(bo, TACH)]
        for c in chi_so:
            chenh = tach[c] - chung[c]
            hang.append({
                "Bộ đặc trưng": bo, "Chỉ số": c, CHUNG: chung[c].mean(), TACH: tach[c].mean(),
                "Chênh (riêng - chung)": chenh.mean(),
                "Độ lệch chuẩn của chênh giữa các lượt": chenh.std(ddof=1),
                "Số lượt mô hình riêng tốt hơn": int((chenh > 0).sum()),
            })
    so_sanh = pd.DataFrame(hang)
    so_sanh.round(4).to_csv(
        THU_MUC_BANG / "07_so_sanh_tach_loi.csv", index=False, encoding="utf-8-sig")
    print(so_sanh.round(3).to_string(index=False))
    print("\nF1 từng lượt (trung bình các seed):")
    print(theo_luot["F1"].unstack().round(3).to_string())
    print("\nSeed: F1 trung bình 5 lượt")
    print(bang.groupby([*khoa, "Seed"])["F1"].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
