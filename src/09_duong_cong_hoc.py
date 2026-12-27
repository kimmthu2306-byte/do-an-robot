"""Bước 9 (phân tích bổ sung): thêm dữ liệu học thì mô hình có tốt hơn không?

Đầu vào : data/processed/dac_trung_co_nhiet_do.csv, results/04_chia_tap.csv
Đầu ra  : results/09_duong_cong_hoc.csv   điểm trung bình của từng mức dữ liệu
          results/09_theo_seed.csv        điểm từng seed
          images/09_duong_cong_hoc.png

Giữ Random Forest và bộ đặc trưng của bước 5. Mỗi mức học với 20%, 40%, ..., 100% số
dòng của phần huấn luyện, lấy các dòng GẦN validation nhất; điểm cắt được dời để không
nằm giữa một đợt lỗi. Chấm AP trên cùng một validation. Dòng test không được nạp vào.

Hai loại dao động được báo riêng:
- Độ lệch chuẩn giữa các seed: chỉ do tính ngẫu nhiên của Random Forest.
- Khoảng 95%: do validation nhỏ, tính bằng cách lấy mẫu lại validation theo khối 60 dòng
  như bước 5. Mọi mức dùng chung các mẫu nên so được từng cặp.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent

# Dùng lại mô hình, cách cắt của bước 4 và cách đếm đợt, kiểu hình của bước 5
_mo_ta = importlib.util.spec_from_file_location("buoc5", GOC / "src" / "05_danh_gia.py")
buoc5 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc5)
buoc4, plt = buoc5.buoc4, buoc5.plt

CAC_MUC = [0.2, 0.4, 0.6, 0.8, 1.0]
CAC_SEED = [1, 2, 3, 4, 5]
SO_LAN_LAY_MAU, KHOI = 500, 60


def lay_mau_khoi(n):
    """Các bộ chỉ số lấy mẫu lại theo khối, giống cách của bước 5."""
    rng = np.random.default_rng(42)
    for _ in range(SO_LAN_LAY_MAU):
        dau = rng.integers(0, n - KHOI + 1, n // KHOI + 1)
        yield (dau[:, None] + np.arange(KHOI)).ravel()[:n]


def ve(b, theo_seed, ti_le_loi):
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.2)
    x = b["Số dòng học"]
    ax.fill_between(x, b["AP cận dưới 95%"], b["AP cận trên 95%"], color=buoc5.XANH, alpha=0.13,
                    linewidth=0, label="Khoảng 95% do validation nhỏ")
    # Dời sang phải một chút để không bị chấm trung bình che
    ax.scatter(theo_seed["Số dòng học"] + 75, theo_seed["AP"], s=16, color=buoc5.MUC_PHU, zorder=3,
               label="Từng seed (vẽ lệch sang phải)")
    ax.plot(x, b["AP trung bình"], color=buoc5.XANH, linewidth=2, marker="o", markersize=8,
            zorder=4, label="Trung bình 5 seed")
    for a, c in zip(x, b["AP trung bình"]):
        ax.annotate(buoc5.so(c), (a, c), xytext=(0, 13), textcoords="offset points", ha="center")
    ax.axhline(ti_le_loi, color=buoc5.MUC_PHU, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(x.iloc[-1], ti_le_loi + 0.012, f"Đoán ngẫu nhiên: {buoc5.so(ti_le_loi)}", ha="right",
            fontsize=9, color=buoc5.MUC_PHU)
    ax.set_xticks(x, [f"{m}%\n{n} dòng\n{l} dòng lỗi, {d} đợt" for m, n, l, d in zip(
        b["Mức (%)"], b["Số dòng học"], b["Số dòng lỗi học"], b["Số đợt lỗi học"])], fontsize=9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.set_xlabel("Phần huấn luyện được dùng, tính từ dòng gần validation nhất")
    ax.set_ylabel("AP trên validation")
    ax.grid(axis="y")
    ax.tick_params(length=0)
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.86), ncol=3, frameon=False, fontsize=9)
    buoc5.dat_tieu_de(fig, "Đường cong học của Random Forest",
                      "Phân tích bổ sung, không dùng tập test. Mức lớn hơn có thêm dữ liệu cũ hơn.")
    buoc5.luu(fig, "09_duong_cong_hoc.png")


def main():
    so_dong = pd.read_csv(buoc4.FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"]
    cat_val, cat_test = int(so_dong[0]), int(so_dong[0] + so_dong[1])
    # nrows: dừng đọc ngay trước dòng test đầu tiên
    bang = pd.read_csv(buoc4.FILE_BO["Có nhiệt độ"], nrows=cat_test, parse_dates=["Timestamp"])
    x, loi = bang[buoc5.cot_dac_trung(bang)], bang["Loi"].to_numpy()
    y_val = loi[cat_val:]
    # Dòng đầu tiên của phiên 2, để biết mức nào có dùng dữ liệu phiên 1
    dau_phien_2 = int(np.flatnonzero(bang["Timestamp"].diff() > pd.Timedelta(minutes=10))[0])

    hang, theo_seed, diem = [], [], {}
    for muc in CAC_MUC:
        dau = 0 if muc == 1 else buoc4.diem_cat(loi[:cat_val], round(cat_val * (1 - muc)))
        y_hoc = loi[dau:cat_val]
        thong_tin = {"Mức (%)": round(100 * muc), "Số dòng học": len(y_hoc),
                     "Số dòng lỗi học": int(y_hoc.sum()),
                     "Số đợt lỗi học": int(buoc5.ma_dot_loi(y_hoc).max())}
        for seed in CAC_SEED:
            mo_hinh = buoc4.tao_mo_hinh()[buoc5.RF].set_params(random_state=seed)
            p = mo_hinh.fit(x.iloc[dau:cat_val], y_hoc).predict_proba(x.iloc[cat_val:])[:, 1]
            diem[muc, seed] = p
            theo_seed.append({**thong_tin, "Seed": seed, "AP": average_precision_score(y_val, p)})
        hang.append({**thong_tin, "Trong đó thuộc phiên 1": max(0, dau_phien_2 - dau)})
    theo_seed = pd.DataFrame(theo_seed)

    # AP trung bình 5 seed trên từng mẫu lấy lại; hàng: mẫu, cột: mức
    mau = np.array([[np.mean([average_precision_score(y_val[i], diem[m, s][i]) for s in CAC_SEED])
                     for m in CAC_MUC] for i in lay_mau_khoi(len(y_val)) if y_val[i].any()])
    ket_qua = pd.DataFrame(hang)
    nhom = theo_seed.groupby("Mức (%)")["AP"]
    ket_qua["AP trung bình"] = nhom.mean().to_numpy()
    ket_qua["AP độ lệch chuẩn giữa các seed"] = nhom.std(ddof=1).to_numpy()
    ket_qua["AP cận dưới 95%"], ket_qua["AP cận trên 95%"] = np.quantile(mau, [0.025, 0.975], axis=0)
    chenh = mau[:, [-1]] - mau  # mức 100% trừ từng mức, trên cùng một mẫu
    ket_qua["Mức 100% hơn mức này"] = (ket_qua["AP trung bình"].iloc[-1]
                                      - ket_qua["AP trung bình"])
    ket_qua["Chênh cận dưới 95%"], ket_qua["Chênh cận trên 95%"] = np.quantile(
        chenh, [0.025, 0.975], axis=0)
    ket_qua["Vai trò"] = "Phân tích bổ sung"

    ket_qua.round(4).to_csv(
        buoc5.THU_MUC_BANG / "09_duong_cong_hoc.csv", index=False, encoding="utf-8-sig")
    theo_seed.round(4).to_csv(
        buoc5.THU_MUC_BANG / "09_theo_seed.csv", index=False, encoding="utf-8-sig")
    print(f"Validation: {len(y_val)} dòng, {int(y_val.sum())} dòng lỗi, "
          f"{int(buoc5.ma_dot_loi(y_val).max())} đợt lỗi")
    print(ket_qua.drop(columns="Vai trò").round(3).set_index("Mức (%)").T.to_string())
    print("\nAP từng seed:")
    print(theo_seed.pivot(index="Seed", columns="Mức (%)", values="AP").round(3).to_string())
    ve(ket_qua, theo_seed, float(y_val.mean()))


if __name__ == "__main__":
    main()
