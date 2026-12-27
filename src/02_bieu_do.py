"""Bước 2: vẽ biểu đồ khám phá dữ liệu.

Đầu vào : data/processed/du_lieu_sach.csv (kết quả của bước 1)
Đầu ra  : images/02_*.png
          results/02_so_sanh_cam_bien.csv, results/02_tuong_quan.csv
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # chỉ lưu ra file ảnh, không mở cửa sổ
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")

GOC = Path(__file__).resolve().parent.parent
FILE_SACH = GOC / "data" / "processed" / "du_lieu_sach.csv"
THU_MUC_ANH = GOC / "images"
THU_MUC_BANG = GOC / "results"

# Mỗi loại dữ liệu giữ một màu cố định trong mọi biểu đồ
MAU_BINH_THUONG = "#257de0"
MAU_DUNG_BAO_VE = "#f47230"
MAU_MAT_KEP = "#00b894"
MAU_LOI = "#ec4647"  # lỗi nói chung (cột Loi)
MUC_CHINH, MUC_PHU, MAU_LUOI, MAU_TRUC = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],  # hai phông có đủ dấu tiếng Việt
    "font.size": 10,
    "text.color": MUC_CHINH,
    "axes.labelcolor": MUC_PHU,
    "axes.edgecolor": MAU_TRUC,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": MAU_LUOI,
    "grid.linewidth": 0.8,
    "xtick.color": MUC_PHU,
    "ytick.color": MUC_PHU,
})

KHOP = [f"J{i}" for i in range(6)]


def dat_tieu_de(fig, tieu_de, phu_de):
    """Ghi tiêu đề và dòng giải thích ở góc trên bên trái."""
    cao = fig.get_figheight()
    fig.text(0.02, 1 - 0.12 / cao, tieu_de, fontsize=14, weight="bold", va="top")
    fig.text(0.02, 1 - 0.45 / cao, phu_de, fontsize=9.5, color=MUC_PHU, va="top")


def luu(fig, ten):
    fig.savefig(THU_MUC_ANH / ten, dpi=200, facecolor="white")
    plt.close(fig)
    print("Đã lưu: images/" + ten)


# ---------------------------------------------------------------- Biểu đồ 1
def ve_so_dong(df):
    dung, tuot = df["Robot_ProtectiveStop"] == 1, df["grip_lost"] == 1
    ten = ["Bình thường", "Dừng bảo vệ", "Mất kẹp"]
    so = [int((df["Loi"] == 0).sum()), int(dung.sum()), int(tuot.sum())]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=0.14, right=0.88, top=0.72, bottom=0.15)
    ax.barh(ten, so, height=0.5,
            color=[MAU_BINH_THUONG, MAU_DUNG_BAO_VE, MAU_MAT_KEP])
    ax.invert_yaxis()
    for i, v in enumerate(so):
        ax.text(v + 70, i, f"{v:,}".replace(",", ".") + f" ({100 * v / len(df):.1f}%)".replace(".", ","),
                va="center")
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    ax.set_xlabel("Số dòng dữ liệu")
    ca_hai = int((dung & tuot).sum())
    dat_tieu_de(
        fig, "Số dòng dữ liệu theo trạng thái robot",
        f"Tổng {len(df):,} dòng sau làm sạch. ".replace(",", ".")
        + f"Có {ca_hai} dòng mang cả hai lỗi nên được đếm ở cả hai nhóm lỗi.",
    )
    luu(fig, "02_1_so_dong_trang_thai.png")


# ---------------------------------------------------------------- Biểu đồ 2
def ve_so_sanh(df, tien_to, ten_dl, lay_do_lon, ten_file):
    """Vẽ hộp cho 6 khớp, mỗi ô so sánh lúc bình thường với lúc lỗi.

    lay_do_lon=True: bỏ dấu âm/dương, vì dấu của dòng điện và tốc độ chỉ chiều.
    Trả về bảng phân vị để ghi ra results.
    """
    # Nhiệt độ các khớp cùng cỡ nên dùng chung trục; hai loại kia chênh nhau nhiều
    fig, cac_o = plt.subplots(2, 3, figsize=(10, 6.6), sharey=not lay_do_lon)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.06,
                        hspace=0.32, wspace=0.25)
    bang = []
    for o, khop in zip(cac_o.flat, KHOP):
        cot = f"{tien_to}_{khop}"
        gia_tri = df[cot].abs() if lay_do_lon else df[cot]
        nhom = [gia_tri[df["Loi"] == k] for k in (0, 1)]
        hop = o.boxplot(
            nhom, widths=0.45, whis=(5, 95), showfliers=False, patch_artist=True,
            medianprops={"color": MUC_CHINH, "linewidth": 1.8},
            whiskerprops={"color": MUC_PHU}, capprops={"color": MUC_PHU},
        )
        for than, mau in zip(hop["boxes"], (MAU_BINH_THUONG, MAU_LOI)):
            than.set(facecolor=mau, edgecolor="none", alpha=0.75)
        o.set_title(f"Khớp {khop}", loc="left", fontsize=11)
        # Ghi trung vị ngay dưới tên nhóm để đọc được số chính xác
        o.set_xticks([1, 2], [
            f"{t}\ntrung vị {n.median():.{3 if lay_do_lon else 1}f}".replace(".", ",")
            for t, n in zip(("Bình thường", "Lỗi"), nhom)
        ])
        o.tick_params(axis="x", length=0)
        o.grid(axis="y")
        o.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        if lay_do_lon:
            o.set_ylim(bottom=0)
        for t, n in zip(("Bình thường", "Lỗi"), nhom):
            q = n.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(4)
            bang.append([cot, "độ lớn" if lay_do_lon else "giá trị", t, len(n), *q])
    for o in cac_o[:, 0]:
        o.set_ylabel(("Độ lớn " if lay_do_lon else "") + (
            ten_dl.lower() if lay_do_lon else ten_dl))
    truc = ("Lấy độ lớn, bỏ dấu chỉ chiều. Mỗi ô có thang đo riêng."
            if lay_do_lon else "Các ô dùng chung thang đo, trục đứng không bắt đầu từ 0.")
    dat_tieu_de(
        fig, f"{ten_dl} từng khớp: lúc bình thường và lúc lỗi",
        "Hộp: 50% số dòng ở giữa. Vạch đen: trung vị. Râu: từ 5% đến 95% số dòng.\n" + truc,
    )
    fig.legend(
        handles=[
            Patch(color=MAU_BINH_THUONG, alpha=0.75,
                  label=f"Bình thường ({(df['Loi'] == 0).sum():,} dòng)".replace(",", ".")),
            Patch(color=MAU_LOI, alpha=0.75, label=f"Lỗi ({df['Loi'].sum()} dòng)"),
        ],
        loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False,
    )
    luu(fig, ten_file)
    return bang


# ---------------------------------------------------------------- Biểu đồ 3
def tim_dot(co_loi, phien, thoi_gian):
    """Gom các dòng lỗi liền nhau trong cùng một phiên ghi thành từng đợt."""
    moi = co_loi & (~co_loi.shift(fill_value=False) | (phien != phien.shift()))
    ma_dot = moi.cumsum()[co_loi]
    return pd.DataFrame({
        "bat_dau": thoi_gian[co_loi].groupby(ma_dot).min(),
        "so_dong": ma_dot.value_counts().sort_index(),
        "phien": phien[co_loi].groupby(ma_dot).first(),
    })


def ve_dot_loi(df):
    tg = df["Timestamp"]
    # Ngắt trên 10 phút thì tách thành phiên ghi mới
    phien = (tg.diff() > pd.Timedelta(minutes=10)).cumsum()
    moc = tg.groupby(phien).agg(["min", "max"])
    dai = (moc["max"] - moc["min"]).dt.total_seconds()
    ngat = moc["min"].iloc[1] - moc["max"].iloc[0]
    phut_ngat = round(ngat.total_seconds() / 60)

    fig, o = plt.subplots(
        2, 2, figsize=(11, 5.6), sharey=True, sharex="col",
        gridspec_kw={"width_ratios": dai.tolist(), "wspace": 0.16, "hspace": 0.28},
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.11)
    for hang, (cot, ten, mau) in enumerate([
        ("Robot_ProtectiveStop", "Dừng bảo vệ", MAU_DUNG_BAO_VE),
        ("grip_lost", "Mất kẹp", MAU_MAT_KEP),
    ]):
        dot = tim_dot(df[cot] == 1, phien, tg)
        print(f"  {ten}: {len(dot)} đợt, dài nhất {dot['so_dong'].max()} dòng,",
              "theo phiên", dot.groupby("phien")["so_dong"].agg(["size", "sum"]).values.tolist())
        for p in (0, 1):
            a = o[hang, p]
            d = dot[dot["phien"] == p]
            a.vlines(d["bat_dau"], 0, d["so_dong"], color=mau, linewidth=1.3)
            a.plot(d["bat_dau"], d["so_dong"], "o", color=mau, markersize=4.5,
                   markeredgecolor="white", markeredgewidth=0.6)
            a.grid(axis="y")
            a.set_ylim(0, 21)
            a.set_yticks([0, 5, 10, 15, 20])
            le = pd.Timedelta(minutes=1)
            a.set_xlim(moc["min"][p] - le, moc["max"][p] + le)
            a.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 10)))
            a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        o[hang, 0].set_title(f"{ten} ({len(dot)} đợt)", loc="left", fontsize=11)
        o[hang, 0].set_ylabel("Số dòng của đợt")
        o[hang, 1].spines["left"].set_visible(False)
        o[hang, 1].tick_params(axis="y", length=0)
    for p in (0, 1):
        o[1, p].set_xlabel(f"Phiên ghi {p + 1} (giờ UTC)")

    # Dải xám ở giữa cho biết đây là chỗ không có dữ liệu, không phải không có lỗi
    trai, phai = o[0, 0].get_position().x1 + 0.006, o[0, 1].get_position().x0 - 0.012
    duoi, tren = o[1, 0].get_position().y0, o[0, 0].get_position().y1
    fig.patches.append(plt.Rectangle((trai, duoi), phai - trai, tren - duoi,
                                     transform=fig.transFigure, color="#efefef"))
    fig.text((trai + phai) / 2, (duoi + tren) / 2,
             f"KHÔNG CÓ DỮ LIỆU\n{moc['max'][0]:%H:%M} đến {moc['min'][1]:%H:%M}"
             f" ({phut_ngat // 60} giờ {phut_ngat % 60} phút)",
             rotation=90, ha="center", va="center", color=MUC_PHU, fontsize=9.5)
    dat_tieu_de(
        fig, "Các đợt lỗi theo thời gian, ngày 26/10/2022",
        "Mỗi vạch là một đợt lỗi, tức các dòng lỗi liền nhau; vạch càng cao thì đợt càng dài"
        " (mỗi dòng cách nhau khoảng 1 giây).\n"
        "Dải xám là khoảng ngắt dữ liệu, chiều rộng của dải không theo tỉ lệ thời gian.",
    )
    luu(fig, "02_3_dot_loi_theo_thoi_gian.png")


# ---------------------------------------------------------------- Biểu đồ 4
def ve_tuong_quan(df):
    cot = ([f"Current_{k}" for k in KHOP] + ["Tool_current"]
           + [f"Temperature_{k}" for k in KHOP] + [f"Speed_{k}" for k in KHOP])
    ten = ([f"Dòng điện {k}" for k in KHOP] + ["Dòng điện tay kẹp"]
           + [f"Nhiệt độ {k}" for k in KHOP] + [f"Tốc độ {k}" for k in KHOP])
    r = df[cot].corr()  # hệ số Pearson, dùng giá trị gốc có dấu
    r.round(3).to_csv(THU_MUC_BANG / "02_tuong_quan.csv")

    # Chỉ vẽ nửa dưới vì nửa trên lặp lại y hệt
    m = np.ma.masked_where(np.triu(np.ones(r.shape, bool)), r.values)
    thang_mau = LinearSegmentedColormap.from_list("xanh_do", ["#1b64be", "#efefef", "#c93536"])
    fig, ax = plt.subplots(figsize=(10, 9.4))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.89, bottom=0.15)
    anh = ax.imshow(m, cmap=thang_mau, vmin=-1, vmax=1)
    n = len(cot)
    for i in range(n):
        for j in range(i):
            v = r.values[i, j]
            if abs(v) >= 0.3:
                ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > 0.6 else MUC_CHINH)
    # Khe trắng giữa các ô, khe rộng hơn giữa ba nhóm cảm biến
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    for vt in (6.5, 12.5):
        ax.axhline(vt, color="white", linewidth=5)
        ax.axvline(vt, color="white", linewidth=5)
    ax.set_xticks(range(n - 1), ten[:-1], rotation=60, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(1, n), ten[1:])
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(n - 0.5, 0.5)
    ax.tick_params(which="both", length=0)
    for canh in ax.spines.values():
        canh.set_visible(False)
    thanh = fig.colorbar(anh, cax=fig.add_axes([0.62, 0.80, 0.33, 0.018]),
                         orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    thanh.ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    thanh.outline.set_visible(False)
    thanh.ax.set_title("Hệ số tương quan Pearson", fontsize=9.5, color=MUC_PHU, loc="left")
    dat_tieu_de(
        fig, "Tương quan giữa các cảm biến",
        "Đỏ: cùng tăng cùng giảm. Xanh: một bên tăng thì bên kia giảm. Xám: gần như không có"
        " quan hệ tuyến tính.\nChỉ ghi số ở các cặp có hệ số từ 0,3 trở lên (không kể dấu).",
    )
    luu(fig, "02_4_tuong_quan_cam_bien.png")


def main():
    THU_MUC_ANH.mkdir(exist_ok=True)
    THU_MUC_BANG.mkdir(exist_ok=True)
    df = pd.read_csv(FILE_SACH, parse_dates=["Timestamp"])

    ve_so_dong(df)
    bang = []
    bang += ve_so_sanh(df, "Current", "Dòng điện", True, "02_2a_dong_dien.png")
    bang += ve_so_sanh(df, "Temperature", "Nhiệt độ", False, "02_2b_nhiet_do.png")
    bang += ve_so_sanh(df, "Speed", "Tốc độ", True, "02_2c_toc_do.png")
    pd.DataFrame(bang, columns=[
        "Cảm biến", "Cách tính", "Trạng thái", "Số dòng",
        "5%", "25%", "Trung vị", "75%", "95%",
    ]).to_csv(THU_MUC_BANG / "02_so_sanh_cam_bien.csv", index=False, encoding="utf-8-sig")
    ve_dot_loi(df)
    ve_tuong_quan(df)


if __name__ == "__main__":
    main()
