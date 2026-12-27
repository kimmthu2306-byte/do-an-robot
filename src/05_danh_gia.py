"""Bước 5: đánh giá mô hình đã chọn trên tập test.

(A) Kết quả chính : chấm test với đúng mô hình, bộ đặc trưng, ngưỡng của bước 4.
(B) Phân tích bổ sung : hai cách chia dữ liệu khác, KHÔNG dùng để chọn lại mô hình.
(C) Độ quan trọng của đặc trưng, đo bằng permutation importance trên validation.

Chạy bình thường : tính toàn bộ, lưu bảng rồi vẽ.
Thêm --chi-ve    : chỉ vẽ lại hình từ các bảng đã lưu, không chấm lại test.

Đầu ra: results/05_*.csv, images/05_*.png
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
THU_MUC_BANG = GOC / "results"
THU_MUC_ANH = GOC / "images"
FILE_SACH = GOC / "data" / "processed" / "du_lieu_sach.csv"

# Dùng lại đúng các hàm của bước 4 để mô hình và cách chấm không bị lệch
_mo_ta = importlib.util.spec_from_file_location("buoc4", GOC / "src" / "04_huan_luyen.py")
buoc4 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc4)

RF, LR, MOC = "Random Forest", "Logistic Regression", "Luôn đoán bình thường"
NGUONG_DA_CHOT = 0.28
SO_LAN_XAO = 20  # số lần xáo trộn mỗi đặc trưng ở phần C


# ------------------------------------------------------------------ Đọc dữ liệu
def doc_du_lieu():
    """Đọc hai bộ đặc trưng và gắn thêm nhãn riêng của từng loại lỗi."""
    du_lieu = {k: pd.read_csv(f, parse_dates=["Timestamp"]) for k, f in buoc4.FILE_BO.items()}
    nhan = pd.read_csv(FILE_SACH, usecols=["Num", "Timestamp", "Robot_ProtectiveStop",
                                           "grip_lost", "Loi"], parse_dates=["Timestamp"])
    for bang in du_lieu.values():
        if not (bang["Num"].equals(nhan["Num"]) and bang["Loi"].equals(nhan["Loi"])):
            raise ValueError("Bộ đặc trưng không khớp với dữ liệu sạch")
    return du_lieu, nhan


def doc_ranh_gioi():
    """Lấy điểm chia đã lưu ở bước 4: (hết phần học, hết validation)."""
    so_dong = pd.read_csv(buoc4.FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"]
    return int(so_dong[0]), int(so_dong[0] + so_dong[1])


def doc_lua_chon():
    """Lấy bộ đặc trưng và ngưỡng tốt nhất của từng mô hình ở bước 4."""
    b = pd.read_csv(buoc4.FILE_SO_SANH, encoding="utf-8-sig")
    chon = {m: b.loc[b[b["Mô hình"] == m]["F1"].idxmax()] for m in (RF, LR)}
    if chon[RF]["Được chọn"] != 1 or chon[RF]["Ngưỡng"] != NGUONG_DA_CHOT:
        raise ValueError("Lựa chọn của bước 4 khác với phương án đã chốt")
    return chon


def cot_dac_trung(bang):
    return [c for c in bang.columns if c not in ("Num", "Timestamp", "Loi")]


def kiem_tra_lap_lai(ten, f1_moi, f1_buoc4):
    """Mô hình huấn luyện lại phải cho đúng điểm validation đã báo ở bước 4."""
    if abs(f1_moi - f1_buoc4) > 1e-4:
        raise ValueError(f"{ten}: F1 validation {f1_moi:.4f} khác bước 4 ({f1_buoc4:.4f})")


# ------------------------------------------------------------------ Cách chấm
def ma_dot_loi(loi):
    """Đánh số từng đợt lỗi (các dòng lỗi liền nhau); dòng bình thường mang số 0."""
    loi = np.asarray(loi)
    bat_dau = (loi == 1) & (np.r_[0, loi[:-1]] == 0)
    return np.where(loi == 1, bat_dau.cumsum(), 0)


def cham(nhan, du_doan):
    """Chấm đầy đủ: điểm chung, từng loại lỗi và theo đợt."""
    y = nhan["Loi"].to_numpy()
    kq = buoc4.tinh_diem(y, du_doan)
    kq["Đúng bình thường"] = int(((du_doan == 0) & (y == 0)).sum())
    for ten, cot in [("dừng bảo vệ", "Robot_ProtectiveStop"), ("mất kẹp", "grip_lost")]:
        la = nhan[cot].to_numpy() == 1
        kq[f"Số dòng {ten}"] = int(la.sum())
        kq[f"Bắt đúng {ten}"] = int(du_doan[la].sum())
        kq[f"Recall {ten}"] = du_doan[la].mean() if la.any() else np.nan
    dot = ma_dot_loi(y)
    kq["Số đợt lỗi"] = int(dot.max())
    kq["Số đợt bắt được"] = len(set(dot[(dot > 0) & (du_doan == 1)]))
    kq["Tỉ lệ đợt bắt được"] = kq["Số đợt bắt được"] / kq["Số đợt lỗi"]
    return kq


def khoang_f1(y, du_doan, so_lan=1000, khoi=60):
    """Khoảng 95% của F1, lấy mẫu lại theo khối 60 dòng vì lỗi đi theo đợt."""
    rng = np.random.default_rng(42)
    n, f1 = len(y), []
    for _ in range(so_lan):
        dau = rng.integers(0, n - khoi + 1, n // khoi + 1)
        i = (dau[:, None] + np.arange(khoi)).ravel()[:n]
        tong = y[i].sum() + du_doan[i].sum()
        f1.append(2 * (y[i] * du_doan[i]).sum() / tong if tong else 0.0)
    return np.quantile(f1, [0.025, 0.975])


def chon_nguong(y, xac_suat):
    """Ngưỡng có F1 lớp lỗi cao nhất, cùng cách làm với bước 4."""
    f1 = [f1_score(y, (xac_suat >= n).astype(int), zero_division=0)
          for n in buoc4.CAC_NGUONG]
    return float(buoc4.CAC_NGUONG[int(np.argmax(f1))])


# ------------------------------------------------------------------ (A) Kết quả chính
def ket_qua_chinh(du_lieu, nhan, cat_val, cat_test):
    chon = doc_lua_chon()
    y = nhan["Loi"].to_numpy()
    nhan_test = nhan.iloc[cat_test:]
    du_doan_test = nhan_test.copy()
    hang, mo_hinh_rf = [], None
    for ten in (RF, LR):
        bang, nguong = du_lieu[chon[ten]["Bộ đặc trưng"]], chon[ten]["Ngưỡng"]
        x = bang[cot_dac_trung(bang)]
        mh = buoc4.tao_mo_hinh()[ten].fit(x.iloc[:cat_val], y[:cat_val])
        val = (mh.predict_proba(x.iloc[cat_val:cat_test])[:, 1] >= nguong).astype(int)
        kiem_tra_lap_lai(ten, f1_score(y[cat_val:cat_test], val), chon[ten]["F1"])

        xac_suat = mh.predict_proba(x.iloc[cat_test:])[:, 1]
        dd = (xac_suat >= nguong).astype(int)
        thap, cao = khoang_f1(y[cat_test:], dd)
        hang.append({"Mô hình": ten, "Bộ đặc trưng": chon[ten]["Bộ đặc trưng"],
                     "Ngưỡng": nguong, "F1 validation": chon[ten]["F1"],
                     **cham(nhan_test, dd), "F1 cận dưới 95%": thap, "F1 cận trên 95%": cao})
        du_doan_test[f"Điểm {ten}"] = xac_suat.round(4)
        du_doan_test[f"Cảnh báo {ten}"] = dd
        if ten == RF:
            mo_hinh_rf = mh
    hang.append({"Mô hình": MOC, "Bộ đặc trưng": "-", "F1 validation": 0.0,
                 **cham(nhan_test, np.zeros(len(nhan_test), int))})
    pd.DataFrame(hang).round(4).to_csv(
        THU_MUC_BANG / "05_ket_qua_test.csv", index=False, encoding="utf-8-sig")
    du_doan_test.to_csv(THU_MUC_BANG / "05_du_doan_test.csv", index=False, encoding="utf-8-sig")
    return mo_hinh_rf, chon[RF]["Bộ đặc trưng"]


# ------------------------------------------------------------------ (B) Bổ sung
def thi_nghiem_phu(bang, nhan, cat_val, cat_test):
    """Hai cách chia khác. Mỗi cách tự chọn ngưỡng trên validation riêng."""
    y, n = nhan["Loi"].to_numpy(), len(nhan)
    x = bang[cot_dac_trung(bang)]

    # (1) Xáo ngẫu nhiên từng dòng, giữ đúng số dòng mỗi tập như cách chia chính
    tron = np.random.default_rng(42).permutation(n)
    ngau_nhien = np.split(tron, [cat_val, cat_test])

    # (2) Phiên 1 để học và chọn ngưỡng, toàn bộ phiên 2 để test
    ngat = nhan["Timestamp"].diff() > pd.Timedelta(minutes=10)
    dau_phien_2 = int(np.flatnonzero(ngat)[0])
    cat = buoc4.diem_cat(y[:dau_phien_2], round(dau_phien_2 * buoc4.TI_LE_HUAN_LUYEN))
    theo_phien = np.split(np.arange(n), [cat, dau_phien_2])

    hang = []
    for ten, (hoc, val, test) in [("Chia ngẫu nhiên từng dòng", ngau_nhien),
                                  ("Học phiên 1, test phiên 2", theo_phien)]:
        mh = buoc4.tao_mo_hinh()[RF].fit(x.iloc[hoc], y[hoc])
        p_val = mh.predict_proba(x.iloc[val])[:, 1]
        nguong = chon_nguong(y[val], p_val)
        dd = (mh.predict_proba(x.iloc[test])[:, 1] >= nguong).astype(int)
        kq = buoc4.tinh_diem(y[test], dd)
        hang.append({
            "Cách chia": ten, "Số dòng học": len(hoc), "Lỗi học": int(y[hoc].sum()),
            "Số dòng validation": len(val), "Lỗi validation": int(y[val].sum()),
            "Số dòng test": len(test), "Lỗi test": int(y[test].sum()),
            "Ngưỡng": nguong,
            "F1 validation": f1_score(y[val], (p_val >= nguong).astype(int)), **kq,
        })
    chinh = pd.read_csv(THU_MUC_BANG / "05_ket_qua_test.csv", encoding="utf-8-sig").iloc[0]
    dem = {"Cách chia": "Theo thời gian (kết quả chính)",
           "Số dòng học": cat_val, "Lỗi học": int(y[:cat_val].sum()),
           "Số dòng validation": cat_test - cat_val, "Lỗi validation": int(y[cat_val:cat_test].sum()),
           "Số dòng test": n - cat_test, "Lỗi test": int(y[cat_test:].sum())}
    for c in hang[0]:
        dem.setdefault(c, chinh.get(c))
    ket_qua = pd.DataFrame([dem] + hang)
    ket_qua["Vai trò"] = ["Kết quả chính"] + ["Phân tích bổ sung, không dùng để chọn mô hình"] * 2
    ket_qua.round(4).to_csv(
        THU_MUC_BANG / "05_thi_nghiem_phu.csv", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ (C) Độ quan trọng
def do_quan_trong(mo_hinh, bang, nhan, cat_val, cat_test):
    """Xáo trộn từng đặc trưng (hoặc cả nhóm) trên validation, đo F1 giảm bao nhiêu."""
    cot = cot_dac_trung(bang)
    x_val = bang[cot].iloc[cat_val:cat_test]
    y_val = nhan["Loi"].to_numpy()[cat_val:cat_test]

    def f1_tai_nguong(mh, x, y):
        return f1_score(y, (mh.predict_proba(x)[:, 1] >= NGUONG_DA_CHOT).astype(int),
                        zero_division=0)

    # Song song theo đặc trưng, nên mỗi lần dự đoán chỉ dùng một luồng
    mo_hinh.set_params(n_jobs=1)
    kq = permutation_importance(mo_hinh, x_val, y_val, scoring=f1_tai_nguong,
                                n_repeats=SO_LAN_XAO, random_state=42, n_jobs=4)
    pd.DataFrame({"Đặc trưng": cot, "F1 giảm trung bình": kq.importances_mean,
                  "Độ lệch chuẩn": kq.importances_std}).sort_values(
        "F1 giảm trung bình", ascending=False).round(5).to_csv(
        THU_MUC_BANG / "05_do_quan_trong_dac_trung.csv", index=False, encoding="utf-8-sig")

    # Các cột gần trùng nhau có thể thay thế nhau, nên xáo cả nhóm cùng một lượt
    nhom = {"Dòng điện 6 khớp": "Current_", "Tốc độ 6 khớp": "Speed_",
            "Nhiệt độ 6 khớp": "Temperature_", "Dòng điện tay kẹp": "Tool_"}
    goc, rng, hang = f1_tai_nguong(mo_hinh, x_val, y_val), np.random.default_rng(42), []
    for ten, dau in nhom.items():
        thuoc = [c for c in cot if c.startswith(dau)]
        giam = []
        for _ in range(SO_LAN_XAO):
            x_xao = x_val.copy()
            x_xao[thuoc] = x_val[thuoc].to_numpy()[rng.permutation(len(x_val))]
            giam.append(goc - f1_tai_nguong(mo_hinh, x_xao, y_val))
        hang.append([ten, len(thuoc), np.mean(giam), np.std(giam)])
    pd.DataFrame(hang, columns=["Nhóm", "Số đặc trưng", "F1 giảm trung bình",
                                "Độ lệch chuẩn"]).sort_values(
        "F1 giảm trung bình", ascending=False).round(5).to_csv(
        THU_MUC_BANG / "05_do_quan_trong_nhom.csv", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------------ Vẽ hình
XANH, XAM = "#257de0", "#a3a3a3"  # xanh: mô hình/kết quả chính, xám: để so sánh
MUC_CHINH, MUC_PHU = "#191919", "#666666"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": MUC_CHINH, "axes.labelcolor": MUC_PHU, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "xtick.color": MUC_PHU, "ytick.color": MUC_PHU,
})


def so(v, le=3):
    return f"{v:.{le}f}".replace(".", ",")


def dat_tieu_de(fig, tieu_de, phu_de):
    cao = fig.get_figheight()
    fig.text(0.02, 1 - 0.12 / cao, tieu_de, fontsize=14, weight="bold", va="top")
    fig.text(0.02, 1 - 0.45 / cao, phu_de, fontsize=9.5, color=MUC_PHU, va="top")


def luu(fig, ten):
    fig.savefig(THU_MUC_ANH / ten, dpi=200, facecolor="white")
    plt.close(fig)
    print("Đã lưu ảnh:", ten)


def doc_bang(ten):
    return pd.read_csv(THU_MUC_BANG / ten, encoding="utf-8-sig")


def ve_ma_tran():
    b = doc_bang("05_ket_qua_test.csv").iloc[:2]
    thang = LinearSegmentedColormap.from_list("xanh", ["#f3f8fe", "#84b9f3", "#1757ac"])
    fig, cac_o = plt.subplots(1, 2, figsize=(9.5, 4.9))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.71, bottom=0.12, wspace=0.42)
    for o, (_, r) in zip(cac_o, b.iterrows()):
        m = np.array([[r["Đúng bình thường"], r["Báo nhầm"]],
                      [r["Bỏ sót lỗi"], r["Bắt đúng lỗi"]]], float)
        ti_le = m / m.sum(axis=1, keepdims=True)
        o.imshow(ti_le, cmap=thang, vmin=0, vmax=1, aspect="auto")
        ten_o = [["bình thường, đoán đúng", "báo nhầm"], ["bỏ sót lỗi", "bắt đúng lỗi"]]
        for i in range(2):
            for j in range(2):
                mau = "white" if ti_le[i, j] > 0.6 else MUC_CHINH
                o.text(j, i - 0.1, f"{int(m[i, j]):,}".replace(",", "."), ha="center",
                       va="center", fontsize=19, color=mau)
                o.text(j, i + 0.2, f"{ten_o[i][j]}\n{so(100 * ti_le[i, j], 1)}% của hàng",
                       ha="center", va="center", fontsize=8.5, color=mau)
        o.set_xticks([0, 1], ["Bình thường", "Lỗi"])
        o.set_yticks([0, 1], ["Bình\nthường", "Lỗi"])
        o.axhline(0.5, color="white", linewidth=3)
        o.axvline(0.5, color="white", linewidth=3)
        o.tick_params(length=0)
        for c in o.spines.values():
            c.set_visible(False)
        o.set_xlabel("Mô hình đoán")
        o.set_ylabel("Thực tế")
        o.set_title(f"{r['Mô hình']} (ngưỡng {so(r['Ngưỡng'], 2)})", loc="left", fontsize=11)
    dat_tieu_de(fig, "Ma trận nhầm lẫn trên tập test",
                "Mỗi hàng là trạng thái thực tế, mỗi cột là điều mô hình đoán. "
                "Màu đậm nhạt theo tỉ lệ trong hàng.")
    luu(fig, "05_1_ma_tran_nham_lan.png")


def ve_so_sanh_mo_hinh():
    b = doc_bang("05_ket_qua_test.csv").iloc[:2]
    r0 = b.iloc[0]
    muc = [("F1", "F1"), ("Precision", "Precision"),
           ("Recall", f"Recall\n({int(r0['Bắt đúng lỗi'] + r0['Bỏ sót lỗi'])} dòng lỗi)"),
           ("Recall dừng bảo vệ", f"Recall dừng bảo vệ\n({int(r0['Số dòng dừng bảo vệ'])} dòng)"),
           ("Recall mất kẹp", f"Recall mất kẹp\n({int(r0['Số dòng mất kẹp'])} dòng)"),
           ("Tỉ lệ đợt bắt được", f"Đợt lỗi bắt được\n({int(r0['Số đợt lỗi'])} đợt)")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.75, bottom=0.13)
    for k, (mau, (_, r)) in enumerate(zip((XANH, XAM), b.iterrows())):
        v = [r[c] for c, _ in muc]
        vt = np.arange(len(muc)) + (k - 0.5) * 0.36
        ax.bar(vt, v, 0.33, color=mau, label=r["Mô hình"])
        for a, c in zip(vt, v):
            ax.text(a, c + 0.012, so(c), ha="center", fontsize=9)
    ax.set_xticks(range(len(muc)), [t for _, t in muc])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.grid(axis="y")
    ax.tick_params(length=0)
    fig.legend(loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False)
    dat_tieu_de(fig, "Kết quả trên tập test của hai mô hình",
                "Đợt lỗi được tính là bắt được khi có ít nhất một dòng cảnh báo đúng trong đợt.\n"
                "Mốc luôn đoán \"bình thường\" không bắt được lỗi nào nên mọi chỉ số đều bằng 0.")
    luu(fig, "05_2_so_sanh_mo_hinh_test.png")


def ve_thi_nghiem_phu():
    b = doc_bang("05_thi_nghiem_phu.csv")
    fig, cac_o = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.68, bottom=0.1, wspace=0.12)
    ten = ["Theo thời gian\n(kết quả chính)", "Chia ngẫu nhiên\ntừng dòng (bổ sung)",
           "Học phiên 1,\ntest phiên 2 (bổ sung)"]
    for o, c in zip(cac_o, ("F1", "Precision", "Recall")):
        o.barh(ten, b[c], height=0.5, color=[XANH, XAM, XAM])
        for i, v in enumerate(b[c]):
            o.text(v + 0.015, i, so(v), va="center")
        o.set_xlim(0, 1.12)
        o.set_xticks([0, 0.5, 1], ["0", "0,5", "1"])
        o.grid(axis="x")
        o.tick_params(length=0)
        o.set_title(c, loc="left", fontsize=11)
    cac_o[0].invert_yaxis()
    dat_tieu_de(fig, "Random Forest với ba cách chia dữ liệu",
                "Hai cách chia màu xám là phân tích bổ sung, không dùng để chọn lại mô hình.\n"
                "Mỗi cách có tập test và ngưỡng riêng.")
    luu(fig, "05_3_thi_nghiem_phu.png")


TEN_VIET = {"Current": "Dòng điện", "Temperature": "Nhiệt độ", "Speed": "Tốc độ"}
TEN_DUOI = {"abs": "trị tuyệt đối", "tb5": "TB 5 dòng", "dlc5": "ĐLC 5 dòng"}


def ten_viet(c):
    p = c.split("_")
    goc = "Dòng điện tay kẹp" if p[0] == "Tool" else f"{TEN_VIET[p[0]]} {p[1]}"
    return goc + (f" ({TEN_DUOI[p[2]]})" if len(p) > 2 else "")


def ve_do_quan_trong():
    nhom = doc_bang("05_do_quan_trong_nhom.csv")
    rieng = doc_bang("05_do_quan_trong_dac_trung.csv").head(15)
    fig, (t, p) = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.77, bottom=0.1, wspace=0.62)
    for o, b, nhan_truc, tieu_de in [
        (t, nhom, [f"{a}\n({k} đặc trưng)" for a, k in zip(nhom["Nhóm"], nhom["Số đặc trưng"])],
         "Xáo cả nhóm cùng lúc"),
        (p, rieng, [ten_viet(c) for c in rieng["Đặc trưng"]],
         "Xáo từng đặc trưng (15 cao nhất)"),
    ]:
        tb, lech = b["F1 giảm trung bình"], b["Độ lệch chuẩn"]
        o.barh(nhan_truc, tb, xerr=lech, height=0.55, color=XANH,
               error_kw={"ecolor": MUC_PHU, "elinewidth": 1, "capsize": 2})
        le = (tb + lech).max()
        for i, (v, s) in enumerate(zip(tb, lech)):
            o.text(max(v + s, 0) + le * 0.02, i, so(v), va="center", fontsize=9)
        o.set_xlim(min((tb - lech).min() * 1.15, 0), le * 1.17)
        o.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        o.invert_yaxis()
        o.grid(axis="x")
        o.tick_params(length=0)
        o.set_xlabel("F1 giảm khi xáo trộn")
        o.set_title(tieu_de, loc="left", fontsize=11)
    dat_tieu_de(fig, "Độ quan trọng của đặc trưng (đo trên validation)",
                f"F1 càng giảm thì mô hình càng dựa vào đặc trưng đó. Trung bình {SO_LAN_XAO} lần "
                "xáo, vạch xám là độ lệch chuẩn. Hai hình có thang đo khác nhau.\n"
                "Nhiệt độ các khớp gần như trùng nhau, nên điểm của từng cột nhiệt độ"
                " khó tách riêng; nên xem điểm của cả nhóm.")
    luu(fig, "05_4_do_quan_trong_dac_trung.png")


def ve_tat_ca():
    ve_ma_tran()
    ve_so_sanh_mo_hinh()
    ve_thi_nghiem_phu()
    ve_do_quan_trong()


def main():
    if "--chi-ve" not in sys.argv:
        du_lieu, nhan = doc_du_lieu()
        cat_val, cat_test = doc_ranh_gioi()
        mo_hinh, bo = ket_qua_chinh(du_lieu, nhan, cat_val, cat_test)
        print("(A) Kết quả chính trên test")
        print(doc_bang("05_ket_qua_test.csv").set_index("Mô hình").T.to_string())
        thi_nghiem_phu(du_lieu[bo], nhan, cat_val, cat_test)
        print("\n(B) Phân tích bổ sung, không dùng để chọn lại mô hình")
        print(doc_bang("05_thi_nghiem_phu.csv").set_index("Cách chia").T.to_string())
        do_quan_trong(mo_hinh, du_lieu[bo], nhan, cat_val, cat_test)
        print("\n(C) Độ quan trọng trên validation")
        print(doc_bang("05_do_quan_trong_nhom.csv").to_string(index=False))
        print(doc_bang("05_do_quan_trong_dac_trung.csv").head(15).to_string(index=False))
    ve_tat_ca()


if __name__ == "__main__":
    main()
