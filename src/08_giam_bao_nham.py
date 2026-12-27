"""Bước 8 (phân tích bổ sung): giảm báo nhầm bằng quy tắc xác nhận cảnh báo.

Đầu vào : data/processed/dac_trung_co_nhiet_do.csv, results/04_chia_tap.csv,
          results/04_so_sanh_mo_hinh.csv
Đầu ra  : results/08_so_sanh_quy_tac.csv   bốn quy tắc trên validation
          results/08_ket_qua_test.csv      quy tắc được chọn và "Báo ngay" trên test

Dùng đúng mô hình của bước 5 và ngưỡng 0,28, chỉ đổi cách biến điểm thành cảnh báo.
Quy tắc được chọn trên validation, sau đó mới chấm test.

Lưu ý: tập test đã được xem ở bước 5 và ngưỡng 0,28 cũng được chọn trên chính
validation này, nên đây không phải là một lần kiểm tra độc lập hoàn toàn.

Cách tính:
- Quy tắc chỉ nhìn dòng hiện tại và các dòng trước, không nhìn qua chỗ ngắt hơn 5 giây
  hay qua ranh giới giữa các tập.
- Đợt lỗi: các dòng lỗi liền nhau. Bắt được khi có cảnh báo ở ít nhất một dòng của đợt.
- Đợt báo nhầm: các dòng cảnh báo liền nhau mà không có dòng nào là lỗi. Cảnh báo bật
  lên sau khi lỗi đã hết cũng bị tính là báo nhầm, và được đếm riêng ở cột "báo muộn".
- Độ trễ: từ dòng lỗi đầu tiên đến cảnh báo đầu tiên trong đợt, chỉ tính đợt bắt được.
- Số giờ theo dõi không tính các chỗ ngắt.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
THU_MUC_BANG = GOC / "results"

_mo_ta = importlib.util.spec_from_file_location("buoc4", GOC / "src" / "04_huan_luyen.py")
buoc4 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc4)

RF, BO = "Random Forest", "Có nhiệt độ"
NGUONG = 0.28
NGUONG_NGAT_GIAY = 5      # giống bước 1 và 3
GIAY_BAO_MUON = 5         # báo nhầm bắt đầu trong khoảng này sau khi lỗi hết là "báo muộn"
MUC_MAT_TOI_DA = 0.10     # được mất tối đa 10% số đợt bắt được so với "Báo ngay"
BAO_NGAY = "Báo ngay"
QUY_TAC = {               # tên: (số dòng cần vượt ngưỡng, số dòng gần nhất được xét)
    BAO_NGAY: (1, 1),
    "2 trong 3 dòng gần nhất": (2, 3),
    "2 dòng liên tiếp": (2, 2),
    "3 trong 5 dòng gần nhất": (3, 5),
}


def danh_so_doan(thoi_gian):
    """Đánh số các đoạn liên tục; qua chỗ ngắt thì sang đoạn mới."""
    return (thoi_gian.diff().dt.total_seconds() > NGUONG_NGAT_GIAY).cumsum()


def ap_quy_tac(vuot, doan, can, xet):
    """Cảnh báo khi có ít nhất `can` dòng vượt ngưỡng trong `xet` dòng gần nhất."""
    dem = pd.Series(vuot).groupby(np.asarray(doan)).rolling(xet, min_periods=1).sum()
    return (dem.droplevel(0).sort_index() >= can).to_numpy().astype(int)


def cac_dot(co, doan=None):
    """Danh sách (đầu, cuối) của các dòng 1 liền nhau; `doan` để tách tại chỗ ngắt."""
    co = np.asarray(co)
    doan = np.zeros(len(co)) if doan is None else np.asarray(doan)
    dot = []
    for i in np.flatnonzero(co == 1):
        if dot and dot[-1][1] == i - 1 and doan[i] == doan[i - 1]:
            dot[-1][1] = i
        else:
            dot.append([i, i])
    return dot


def cham(y, canh_bao, thoi_gian):
    """Điểm theo đợt, số báo nhầm mỗi giờ, độ trễ và điểm theo dòng."""
    y, doan = np.asarray(y), danh_so_doan(thoi_gian).to_numpy()
    giay = (thoi_gian - thoi_gian.iloc[0]).dt.total_seconds().to_numpy()
    khoang = np.diff(giay)
    gio = khoang[khoang <= NGUONG_NGAT_GIAY].sum() / 3600

    dot_loi = cac_dot(y)
    tre = [giay[a + np.argmax(canh_bao[a:b + 1])] - giay[a]
           for a, b in dot_loi if canh_bao[a:b + 1].any()]
    bao_nham = [(a, b) for a, b in cac_dot(canh_bao, doan) if not y[a:b + 1].any()]
    cuoi_loi = np.array([giay[b] for _, b in dot_loi])
    bao_muon = sum(bool(((giay[a] > cuoi_loi) & (giay[a] - cuoi_loi <= GIAY_BAO_MUON)).any())
                   for a, _ in bao_nham)
    diem = buoc4.tinh_diem(y, canh_bao)
    return {
        "Số đợt lỗi": len(dot_loi), "Số đợt bắt được": len(tre),
        "Số đợt báo nhầm": len(bao_nham), "Trong đó báo muộn": bao_muon,
        "Số giờ theo dõi": gio, "Đợt báo nhầm mỗi giờ": len(bao_nham) / gio,
        "Độ trễ trung bình (giây)": np.mean(tre) if tre else np.nan,
        "Độ trễ trung vị (giây)": np.median(tre) if tre else np.nan,
        "Độ trễ lớn nhất (giây)": np.max(tre) if tre else np.nan,
        "Dòng báo nhầm": diem["Báo nhầm"],
        **{c: diem[c] for c in ("F1", "Precision", "Recall")},
    }


def cham_quy_tac(cac_ten, phan, xac_suat):
    """Chấm các quy tắc trên một tập; mỗi tập bắt đầu lại từ đầu."""
    vuot = (xac_suat >= NGUONG).astype(int)
    thoi_gian = phan["Timestamp"].reset_index(drop=True)
    doan = danh_so_doan(thoi_gian)
    return pd.DataFrame([
        {"Quy tắc": t, **cham(phan["Loi"], ap_quy_tac(vuot, doan, *QUY_TAC[t]), thoi_gian)}
        for t in cac_ten])


def chon(bang):
    """Ít báo nhầm nhất trong các quy tắc còn giữ đủ số đợt bắt được.

    Nếu bằng nhau thì ưu tiên bắt được nhiều đợt hơn, rồi đến độ trễ ngắn hơn.
    """
    moc = bang.loc[bang["Quy tắc"] == BAO_NGAY, "Số đợt bắt được"].iloc[0]
    bang["Đạt điều kiện"] = (
        bang["Số đợt bắt được"] >= (1 - MUC_MAT_TOI_DA) * moc - 1e-9).astype(int)
    tot = bang[bang["Đạt điều kiện"] == 1].sort_values(
        ["Số đợt báo nhầm", "Số đợt bắt được", "Độ trễ trung bình (giây)"],
        ascending=[True, False, True]).iloc[0]["Quy tắc"]
    bang["Được chọn"] = (bang["Quy tắc"] == tot).astype(int)
    return tot


def luu(bang, ten):
    bang["Vai trò"] = "Phân tích bổ sung"
    bang.round(4).to_csv(THU_MUC_BANG / ten, index=False, encoding="utf-8-sig")
    print(bang.drop(columns="Vai trò").round(3).set_index("Quy tắc").T.to_string())


def main():
    so_dong = pd.read_csv(buoc4.FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"]
    cat_val, cat_test = int(so_dong[0]), int(so_dong[0] + so_dong[1])
    bang = pd.read_csv(buoc4.FILE_BO[BO], parse_dates=["Timestamp"])
    cot = [c for c in bang.columns if c not in ("Num", "Timestamp", "Loi")]
    hoc, val = bang.iloc[:cat_val], bang.iloc[cat_val:cat_test]

    # --- 1. Dựng lại mô hình bước 5 và kiểm tra đúng là mô hình đó ---
    mo_hinh = buoc4.tao_mo_hinh()[RF].fit(hoc[cot], hoc["Loi"])
    p_val = mo_hinh.predict_proba(val[cot])[:, 1]
    cu = pd.read_csv(buoc4.FILE_SO_SANH, encoding="utf-8-sig").query("`Được chọn` == 1").iloc[0]
    f1 = buoc4.tinh_diem(val["Loi"].to_numpy(), (p_val >= NGUONG).astype(int))["F1"]
    if cu["Ngưỡng"] != NGUONG or abs(f1 - cu["F1"]) > 1e-4:
        raise ValueError("Mô hình hoặc ngưỡng khác với bước 4 và 5")

    # --- 2. So sánh và chọn quy tắc trên validation ---
    kq_val = cham_quy_tac(QUY_TAC, val, p_val)
    duoc_chon = chon(kq_val)
    print("Validation:")
    luu(kq_val, "08_so_sanh_quy_tac.csv")
    print(f"\nQuy tắc được chọn: {duoc_chon}")

    # --- 3. Chấm test: chỉ quy tắc được chọn, kèm "Báo ngay" làm mốc ---
    test = bang.iloc[cat_test:]
    p_test = mo_hinh.predict_proba(test[cot])[:, 1]
    print("\nTest (phân tích bổ sung):")
    luu(cham_quy_tac(dict.fromkeys([BAO_NGAY, duoc_chon]), test, p_test), "08_ket_qua_test.csv")


if __name__ == "__main__":
    main()
