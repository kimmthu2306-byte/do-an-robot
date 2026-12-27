"""Bước 6: tinh chỉnh Random Forest và thử boosting bằng cross-validation theo thời gian.

Đầu vào : data/processed/dac_trung_*.csv, results/04_chia_tap.csv
Đầu ra  : results/06_so_sanh_cau_hinh.csv   điểm trung bình của từng cấu hình
          results/06_theo_luot.csv          điểm từng lượt của các phương án chính
          results/06_kiem_tra_do_ben.csv    so với mô hình hiện tại, nhiều seed

Chỉ đọc 80% dữ liệu đầu. Các dòng test không được nạp vào chương trình.
Đây là phân tích bổ sung, không thay kết quả chính ở bước 5.

Cách chấm: 80% đầu được cắt thành 6 khối theo thời gian. Lượt k học trên các khối
1..k và chấm trên khối k+1. Ngưỡng của lượt k chỉ được chọn từ dữ liệu đứng trước phần
chấm: dự đoán của các lượt trước, cộng với "phần mồi" là 20% cuối của khối 1 (dự đoán
bởi mô hình học trên 80% đầu của khối 1). Phần mồi chỉ để chọn ngưỡng, không tính điểm.
Nó chỉ có vài đợt lỗi nên ngưỡng của lượt 1 kém chắc chắn nhất.
Tiêu chí chọn, chốt trước khi chạy: F1 lớp lỗi trung bình của 5 lượt.

Chạy bình thường : cả hai phần, mất nhiều phút.
Thêm --do-ben    : chỉ chạy phần 2 (nhiều seed) từ các bảng phần 1 đã lưu.
"""

import importlib.util
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
THU_MUC_BANG = GOC / "results"

# Dùng lại cách chia, cách chấm và danh sách ngưỡng của bước 4
_mo_ta = importlib.util.spec_from_file_location("buoc4", GOC / "src" / "04_huan_luyen.py")
buoc4 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc4)

RF, GB = "Random Forest", "Boosting"
SO_LUOT = 5
SEED = 42
CAC_SEED = [1, 2, 3, 4, 5]                         # để đo độ dao động do ngẫu nhiên
SO_TIEN_TRINH = max(1, (os.cpu_count() or 2) // 2)  # chừa một nửa máy cho việc khác

# 6 cấu hình RF và 8 cấu hình boosting, mỗi cấu hình thử với 2 bộ đặc trưng
LUOI = {
    RF: {"min_samples_leaf": [1, 3, 10], "max_features": ["sqrt", 0.3]},
    GB: {"max_leaf_nodes": [7, 31], "max_iter": [100, 300], "min_samples_leaf": [20, 50]},
}
# Mô hình đang dùng ở bước 5 (tham số mặc định của Random Forest)
HIEN_TAI = (RF, "Có nhiệt độ", {"min_samples_leaf": 1, "max_features": "sqrt"})


def tao_mo_hinh(ten, tham_so, seed):
    if ten == RF:
        return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                      random_state=seed, n_jobs=1, **tham_so)
    return HistGradientBoostingClassifier(learning_rate=0.05, class_weight="balanced",
                                          early_stopping=False, random_state=seed, **tham_so)


def chia_khoi(loi):
    """Các điểm cắt, dời để không cắt giữa một đợt lỗi.

    Trả về [đầu phần mồi, hết khối 1, hết khối 2, ..., hết khối 6]. Phần thứ k là
    [khoi[k], khoi[k + 1]) và được dự đoán bởi mô hình học trên mọi dòng trước nó:
    phần 0 là phần mồi, phần 1..5 là phần chấm của lượt 1..5.
    """
    n, so_khoi = len(loi), SO_LUOT + 1
    cat = [buoc4.diem_cat(loi, round(n * k / so_khoi)) for k in range(1, so_khoi)]
    moi = buoc4.diem_cat(loi[:cat[0]], round(cat[0] * buoc4.TI_LE_HUAN_LUYEN))
    return [moi, *cat, n]


def du_doan(ten, tham_so, seed, x, y, hoc_den, cham_den):
    """Học trên [0, hoc_den), trả về xác suất lỗi trên [hoc_den, cham_den)."""
    mh = tao_mo_hinh(ten, tham_so, seed).fit(x[:hoc_den], y[:hoc_den])
    return mh.predict_proba(x[hoc_den:cham_den])[:, 1]


def bang_f1(y, xac_suat):
    """F1 lớp lỗi tại từng ngưỡng trong CAC_NGUONG."""
    canh_bao = xac_suat[:, None] >= buoc4.CAC_NGUONG
    dung = (canh_bao & (y[:, None] == 1)).sum(axis=0)
    return 2 * dung / np.maximum(canh_bao.sum(axis=0) + y.sum(), 1)


def cham_cac_luot(y_phan, p_phan):
    """Điểm của lượt 1..5, với ngưỡng chỉ chọn từ các phần đứng trước (gồm phần mồi)."""
    hang = []
    for k in range(1, SO_LUOT + 1):
        f1 = bang_f1(np.concatenate(y_phan[:k]), np.concatenate(p_phan[:k]))
        nguong = float(buoc4.CAC_NGUONG[int(np.argmax(f1))])
        hang.append({"Lượt": k, "Số dòng lỗi": int(y_phan[k].sum()), "Ngưỡng": nguong,
                     **buoc4.tinh_diem(y_phan[k], (p_phan[k] >= nguong).astype(int)),
                     "AP": average_precision_score(y_phan[k], p_phan[k])})
    return pd.DataFrame(hang)


def chay(phuong_an, du_lieu, y, khoi):
    """Chạy song song mọi (phương án, lượt); trả về bảng điểm của từng phương án."""
    so_phan = SO_LUOT + 1  # phần mồi và 5 phần chấm
    p = Parallel(n_jobs=SO_TIEN_TRINH)(
        delayed(du_doan)(ten, ts, seed, du_lieu[bo], y, khoi[k], khoi[k + 1])
        for ten, bo, ts, seed in phuong_an for k in range(so_phan))
    y_phan = [y[khoi[k]:khoi[k + 1]] for k in range(so_phan)]
    return [cham_cac_luot(y_phan, p[i * so_phan:(i + 1) * so_phan])
            for i in range(len(phuong_an))]


def doc_du_lieu():
    """Đọc 80% dữ liệu đầu: đặc trưng của hai bộ, nhãn và các điểm cắt khối."""
    chia_tap = pd.read_csv(buoc4.FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"]
    so_dong = int(chia_tap[0] + chia_tap[1])
    # nrows: dừng đọc ngay trước dòng test đầu tiên
    bang = {bo: pd.read_csv(f, nrows=so_dong) for bo, f in buoc4.FILE_BO.items()}
    y = bang["Có nhiệt độ"]["Loi"].to_numpy()
    du_lieu = {bo: b.drop(columns=["Num", "Timestamp", "Loi"]).to_numpy()
               for bo, b in bang.items()}
    khoi = chia_khoi(y)
    print(f"Dùng {so_dong} dòng đầu, các điểm cắt: {khoi}, {SO_TIEN_TRINH} tiến trình", flush=True)
    return du_lieu, y, khoi


def so_sanh_cau_hinh(du_lieu, y, khoi):
    """Phần 1: chấm mọi cấu hình trong LUOI, lưu bảng chung và bảng từng lượt."""
    phuong_an = [(ten, bo, dict(zip(luoi, gia_tri)), SEED)
                 for ten, luoi in LUOI.items() for bo in du_lieu
                 for gia_tri in product(*luoi.values())]
    diem = chay(phuong_an, du_lieu, y, khoi)
    hang = []
    for (ten, bo, ts, _), d in zip(phuong_an, diem):
        hang.append({
            "Mô hình": ten, "Bộ đặc trưng": bo,
            "Tham số": ", ".join(f"{k}={v}" for k, v in ts.items()),
            "F1 trung bình": d["F1"].mean(), "F1 độ lệch chuẩn": d["F1"].std(),
            "F1 thấp nhất": d["F1"].min(), "Precision trung bình": d["Precision"].mean(),
            "Recall trung bình": d["Recall"].mean(), "AP trung bình": d["AP"].mean(),
            "Hiện tại": int((ten, bo, ts) == HIEN_TAI),
        })
    so_sanh = pd.DataFrame(hang)
    vi_tri = {
        "Random Forest hiện tại": int(so_sanh["Hiện tại"].idxmax()),
        "Random Forest tốt nhất": int(so_sanh.loc[so_sanh["Mô hình"] == RF, "F1 trung bình"].idxmax()),
        "Boosting tốt nhất": int(so_sanh.loc[so_sanh["Mô hình"] == GB, "F1 trung bình"].idxmax()),
    }
    so_sanh.sort_values("F1 trung bình", ascending=False).round(4).to_csv(
        THU_MUC_BANG / "06_so_sanh_cau_hinh.csv", index=False, encoding="utf-8-sig")
    theo_luot = pd.concat([diem[i].assign(**{"Phương án": t}) for t, i in vi_tri.items()])
    theo_luot = theo_luot[["Phương án", *diem[0].columns]]
    theo_luot.round(4).to_csv(
        THU_MUC_BANG / "06_theo_luot.csv", index=False, encoding="utf-8-sig")
    print("\nCác cấu hình, xếp theo F1 trung bình:")
    print(so_sanh.sort_values("F1 trung bình", ascending=False).round(3).to_string(index=False))
    print("\nTừng lượt của các phương án chính:")
    print(theo_luot.round(3).to_string(index=False))


def kiem_tra_do_ben(du_lieu, y, khoi):
    """Phần 2: chạy lại các phương án chính của phần 1 với những seed khác.

    Seed ở đây khác seed dùng để chọn, nên phần may mắn do seed bị loại bớt.
    Boosting với cài đặt này không có yếu tố ngẫu nhiên (không lấy mẫu, không dừng
    sớm) nên seed nào cũng cho cùng kết quả; dùng luôn điểm của phần 1.
    """
    so_sanh = pd.read_csv(THU_MUC_BANG / "06_so_sanh_cau_hinh.csv", encoding="utf-8-sig")
    theo_luot = pd.read_csv(THU_MUC_BANG / "06_theo_luot.csv", encoding="utf-8-sig")
    # Bảng đã xếp theo F1 giảm dần nên dòng đầu của mỗi mô hình là tốt nhất
    dong = {
        "Random Forest hiện tại": so_sanh[so_sanh["Hiện tại"] == 1].iloc[0],
        "Random Forest tốt nhất": so_sanh[so_sanh["Mô hình"] == RF].iloc[0],
        "Boosting tốt nhất": so_sanh[so_sanh["Mô hình"] == GB].iloc[0],
    }
    # Đổi chữ trong bảng về đúng bộ tham số của LUOI
    tham_so = {", ".join(f"{k}={v}" for k, v in ts.items()): ts
               for luoi in LUOI.values()
               for ts in (dict(zip(luoi, g)) for g in product(*luoi.values()))}
    lap = [(t, (RF, d["Bộ đặc trưng"], tham_so[d["Tham số"]], s))
           for t, d in dong.items() if d["Mô hình"] == RF for s in CAC_SEED]
    diem = chay([pa for _, pa in lap], du_lieu, y, khoi)

    # Mỗi phương án: hàng là seed, cột là lượt
    f1, ap = {}, {}
    for t, d in dong.items():
        bang = [b for (ten, _), b in zip(lap, diem) if ten == t]
        if not bang:
            bang = [theo_luot[theo_luot["Phương án"] == t]]
        f1[t] = np.array([b["F1"] for b in bang])
        ap[t] = np.array([b["AP"] for b in bang])
    goc = f1["Random Forest hiện tại"].mean(axis=0)
    hang = []
    for t, d in dong.items():
        chenh = f1[t].mean(axis=0) - goc  # chênh lệch của từng lượt
        hang.append({
            "Phương án": t, "Bộ đặc trưng": d["Bộ đặc trưng"], "Tham số": d["Tham số"],
            "Số seed": len(f1[t]), "F1 trung bình": f1[t].mean(),
            "F1 độ lệch chuẩn giữa các seed":
                f1[t].mean(axis=1).std(ddof=1) if len(f1[t]) > 1 else 0.0,
            "AP trung bình": ap[t].mean(),
            "Chênh F1 so với hiện tại": chenh.mean(),
            "Độ lệch chuẩn của chênh giữa các lượt": chenh.std(ddof=1),
            "Số lượt tốt hơn": int((chenh > 0).sum()),
            **{f"F1 lượt {k + 1}": v for k, v in enumerate(f1[t].mean(axis=0))},
        })
    do_ben = pd.DataFrame(hang)
    do_ben.round(4).to_csv(
        THU_MUC_BANG / "06_kiem_tra_do_ben.csv", index=False, encoding="utf-8-sig")
    print(f"\nRandom Forest chạy lại với {len(CAC_SEED)} seed khác:")
    print(do_ben.round(4).set_index("Phương án").T.to_string())


def main():
    du_lieu, y, khoi = doc_du_lieu()
    if "--do-ben" not in sys.argv:
        so_sanh_cau_hinh(du_lieu, y, khoi)
    kiem_tra_do_ben(du_lieu, y, khoi)


if __name__ == "__main__":
    main()
