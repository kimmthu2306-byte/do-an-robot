"""Kiểm tra robot sau sửa chữa (bản thử nghiệm).

Chạy: .\\.venv\\Scripts\\python.exe -m streamlit run kiem_tra_robot.py

Tải một file dữ liệu có cột như UR3 CobotOps, xem các đợt cảnh báo, tín hiệu và sơ đồ
khớp của từng đợt, rồi tải phiếu kiểm tra PDF. Chế độ "So sánh hai lần chạy" đặt số liệu
của hai file cạnh nhau, không kết luận robot tốt lên hay xấu đi. Dùng mô hình đã lưu của app.py, ngưỡng 0,28 và cách "Báo ngay". Làm sạch như
bước 1, tạo đặc trưng bằng chính hàm của bước 3, đếm đợt bằng chính hàm của bước 8.
Công cụ không ghi gì ra đĩa.
"""

import hashlib
import html
import importlib.util
import io
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from scipy.stats import beta
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

GOC = Path(__file__).resolve().parent
FILE_MO_HINH = GOC / "models" / "random_forest_buoc5.joblib"
FILE_GOC = GOC / "data" / "raw" / "dataset_02052023.xlsx"
FILE_CHIA_TAP = GOC / "results" / "04_chia_tap.csv"

TEN = "Kiểm tra robot sau sửa chữa"
NHAN_THU_NGHIEM = "Bản thử nghiệm"
LUU_Y = ("Cảnh báo chỉ gợi ý đoạn cần xem lại, không kết luận robot hỏng. "
         "Mô hình mới kiểm tra trên dữ liệu UR3 công khai.")
KHOP = [f"J{i}" for i in range(6)]
NHAN = ["Robot_ProtectiveStop", "grip_lost"]
MAU_KHOP = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MAU_LOI, MAU_CANH_BAO, MAU_CHU_PHU = "#191919", "#ec4647", "#666666"
GIAY_QUANH = 30   # xem thêm bao nhiêu giây trước và sau đợt cảnh báo

# Nhịp ghi: dữ liệu học có trung vị 1,005 giây và dưới 2% khoảng cách nằm ngoài 0,5-1,5 giây
NHIP_TRUNG_VI = (0.8, 1.2)
NHIP_TUNG_DONG = (0.5, 1.5)
TI_LE_LECH_TOI_DA = 0.10

# Sơ đồ khớp: mức 0, 1, 2 -> (tên, màu nền, màu chữ)
MUC = [("Xanh", "#1b8a3a", "#ffffff"), ("Vàng", "#f5c400", "#191919"), ("Đỏ", "#d32f2f", "#ffffff")]
DAI_LUONG = {"Current": "Dòng điện", "Speed": "Tốc độ"}
KHONG_KHOP_NAO = ("Không khớp nào vượt mức riêng lẻ, mô hình cảnh báo dựa trên nhiều tín hiệu "
                  "kết hợp")
LUU_Y_KHOP = "Khớp đổi màu không có nghĩa là khớp hỏng."

# Chế độ so sánh hai lần chạy
MOT_FILE, HAI_FILE = "Một file", "So sánh hai lần chạy"
NHAC_TAI_LEN = "Không tải dữ liệu nội bộ của công ty hoặc khách hàng lên bản web công khai"
LUU_Y_SO_SANH = ("Chỉ so sánh được khi hai lần chạy cùng một bài thử. "
                 "Công cụ không kết luận robot tốt lên hay xấu đi.")
CO_THE_NGAU_NHIEN = "Chênh lệch có thể chỉ do ngẫu nhiên"
KHAC_NHAU = "Hai lần chạy khác nhau, cần kiểm tra nguyên nhân"
LUU_Y_MAU = ("Hai file mẫu là nửa đầu và nửa sau của tập test, "
             "không phải dữ liệu trước và sau sửa chữa.")
LAN_CHAY = ["Lần chạy A", "Lần chạy B"]
MAU_LAN = ["#257de0", "#f47230"]
CHENH_NHIP = 0.10       # hai nhịp ghi lệch nhau hơn 10% thì coi là khác nhịp
CHENH_THOI_LUONG = 0.20
SO_COT = 30             # số khoảng chia khi vẽ phân bố dòng điện

# Dấu phẩy thập phân cho mọi biểu đồ
KIEU_SO = alt.Locale(number=alt.NumberLocale(
    decimal=",", thousands=".", grouping=[3], currency=["", ""]))


class LoiFile(ValueError):
    """File tải lên không dùng được; nội dung lỗi được hiện cho người dùng."""


@st.cache_resource
def nap(ten_file):
    """Nạp một script trong src/ như một module để dùng lại hàm của nó."""
    mo_ta = importlib.util.spec_from_file_location(f"nap_{ten_file}", GOC / "src" / f"{ten_file}.py")
    module = importlib.util.module_from_spec(mo_ta)
    mo_ta.loader.exec_module(module)
    return module


def buoc3():
    return nap("03_dac_trung")


def buoc8():
    return nap("08_giam_bao_nham")


# ------------------------------------------------------------------ Đọc và làm sạch
def doc_file(ten, noi_dung):
    """Đọc CSV (ngăn bằng phẩy, chấm phẩy hoặc tab) hoặc trang đầu của file Excel."""
    try:
        if ten.lower().endswith(".xlsx"):
            return pd.read_excel(io.BytesIO(noi_dung))
        chu = noi_dung.decode("utf-8-sig")
        dong_dau = chu.split("\n", 1)[0]
        ngan = max(",;\t", key=dong_dau.count)
        # Excel tiếng Việt lưu CSV bằng dấu chấm phẩy và dấu phẩy thập phân
        return pd.read_csv(io.StringIO(chu), sep=ngan, decimal="," if ngan == ";" else ".")
    except Exception as loi:
        raise LoiFile(f"Không đọc được file. Hãy lưu lại dạng CSV UTF-8 hoặc .xlsx. "
                      f"Chi tiết: {loi}") from loi


def doi_nhan(cot):
    """Đổi cột nhãn sang 0/1, giữ ô trống; giá trị khác 0/1 thì báo lỗi."""
    chu = cot.astype(str).str.strip().str.lower()
    so = chu.map({"0": 0, "0.0": 0, "false": 0, "1": 1, "1.0": 1, "true": 1})
    if (so.isna() & cot.notna()).any():
        raise LoiFile(f"Cột nhãn {cot.name} chỉ được chứa 0/1 hoặc True/False.")
    return so


def lam_sach(df):
    """Làm sạch đúng theo thứ tự của bước 1; nhãn là tùy chọn.

    Trả về (dữ liệu sạch, có nhãn hay không, số liệu tóm tắt).
    """
    cam_bien = buoc3().CAM_BIEN
    so_dong = len(df)

    # Tên cột: bỏ dấu cách thừa, đổi hai tên khác kiểu
    df = df.rename(columns=lambda c: str(c).strip()).rename(
        columns={"Temperature_T0": "Temperature_J0", "cycle": "Cycle"})
    lap = sorted(set(df.columns[df.columns.duplicated()]))
    if lap:
        raise LoiFile("File có cột bị trùng tên: " + ", ".join(lap) + ".")
    thieu_cot = [c for c in ["Timestamp", *cam_bien] if c not in df.columns]
    if thieu_cot:
        ten = [c + (" (hoặc Temperature_T0)" if c == "Temperature_J0" else "") for c in thieu_cot]
        raise LoiFile(f"File thiếu {len(thieu_cot)} cột bắt buộc: " + ", ".join(ten) + ".")
    if df.empty:
        raise LoiFile("File không có dòng dữ liệu nào.")

    # Giá trị cảm biến phải là số; ô trống thì được, và sẽ bị bỏ ở dưới
    for c in cam_bien:
        so = pd.to_numeric(df[c], errors="coerce")
        hong = (so.isna() & df[c].notna()) | np.isinf(so)
        if hong.any():
            raise LoiFile(f"Cột {c} có {int(hong.sum())} ô không phải là số, "
                          f"ví dụ: {df.loc[hong, c].iloc[0]!r}.")
        df[c] = so
    co_nhan = all(c in df.columns for c in NHAN)
    if co_nhan:
        for c in NHAN:
            df[c] = doi_nhan(df[c])

    # Thời gian: bỏ ngoặc kép thừa, đổi kiểu, sắp xếp
    try:
        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"].astype(str).str.strip('" '), format="ISO8601", utc=True)
    except ValueError as loi:
        raise LoiFile("Cột Timestamp phải có dạng 2022-10-26T08:17:21.847Z hoặc "
                      f"2022-10-26 08:17:21. Chi tiết: {loi}") from loi
    if df["Timestamp"].isna().any():
        raise LoiFile("Cột Timestamp có ô trống.")
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # Dòng trùng (không tính số thứ tự), rồi dòng mất tín hiệu; không điền giá trị thay thế
    trung = df.duplicated(subset=[c for c in df.columns if c != "Num"])
    df = df[~trung]
    thieu = df[cam_bien + (NHAN if co_nhan else [])].isna().any(axis=1)
    df = df[~thieu].reset_index(drop=True)
    if df.empty:
        raise LoiFile("Không còn dòng nào sau khi bỏ các dòng mất tín hiệu.")
    if co_nhan:
        df["Loi"] = ((df[NHAN[0]] == 1) | (df[NHAN[1]] == 1)).astype(int)
    return df, co_nhan, {"goc": so_dong, "trung": int(trung.sum()),
                         "thieu": int(thieu.sum()), "sach": len(df)}


def kiem_tra_nhip(thoi_gian):
    """Trả về câu cảnh báo nếu file không ghi khoảng 1 giây mỗi dòng, ngược lại None."""
    khoang = thoi_gian.diff().dt.total_seconds().dropna()
    if khoang.empty:
        return "File chỉ có 1 dòng nên không kiểm tra được nhịp ghi. Kết quả không đáng tin."
    giua = khoang.median()
    lech = float((~khoang.between(*NHIP_TUNG_DONG)).mean())
    if NHIP_TRUNG_VI[0] <= giua <= NHIP_TRUNG_VI[1] and lech <= TI_LE_LECH_TOI_DA:
        return None
    if NHIP_TRUNG_VI[0] <= giua <= NHIP_TRUNG_VI[1]:
        ly_do = f"File ghi không đều: {100 * lech:.0f}% khoảng cách giữa hai dòng lệch xa 1 giây."
    elif giua == 0:
        ly_do = "Phần lớn các dòng trong file có cùng thời điểm với dòng trước."
    else:
        ly_do = "File ghi khoảng " + f"{giua:.3g}".replace(".", ",") + " giây mỗi dòng."
    return (f"{ly_do} Mô hình chỉ học từ dữ liệu ghi khoảng 1 giây mỗi dòng, "
            "nên kết quả dưới đây không đáng tin.")


# ------------------------------------------------------------------ Mô hình
@st.cache_resource
def nap_mo_hinh():
    luu = joblib.load(FILE_MO_HINH) if FILE_MO_HINH.exists() else {}
    if luu.get("sklearn") != sklearn.__version__:
        return None
    return luu


@st.cache_data(max_entries=5, show_spinner="Đang phân tích file...")
def phan_tich(ten, noi_dung):
    """Từ file thô đến bảng kết quả từng dòng và danh sách đợt cảnh báo."""
    df, co_nhan, tom_tat = lam_sach(doc_file(ten, noi_dung))
    dac_trung, _ = buoc3().tao_dac_trung(df)
    buoc3().kiem_tra(dac_trung, len(df))
    luu, b8 = nap_mo_hinh(), buoc8()
    df["Diem"] = luu["mo_hinh"].predict_proba(dac_trung[luu["dac_trung"]])[:, 1]
    df["Canh_bao"] = (df["Diem"] >= b8.NGUONG).astype(int)
    df["Doan"] = b8.danh_so_doan(df["Timestamp"])
    # Giây tính từ 1970 theo UTC, để trục thời gian không phụ thuộc múi giờ của máy
    df["Giay"] = (df["Timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    df["Lúc"] = df["Timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S")

    dot = pd.DataFrame(b8.cac_dot(df["Canh_bao"], df["Doan"]), columns=["dau", "cuoi"])
    dot["STT"] = range(1, len(dot) + 1)
    dot["Số dòng"] = dot["cuoi"] - dot["dau"] + 1
    dot["Bắt đầu"] = df["Lúc"].to_numpy()[dot["dau"]]
    dot["Kết thúc"] = df["Lúc"].to_numpy()[dot["cuoi"]]
    dot["Điểm lỗi cao nhất"] = [df["Diem"].iloc[a:b + 1].max() for a, b in zip(dot["dau"], dot["cuoi"])]
    cham = None
    if co_nhan:
        dot["Đối chiếu nhãn"] = ["Có lỗi thật" if df["Loi"].iloc[a:b + 1].any() else "Báo nhầm"
                                 for a, b in zip(dot["dau"], dot["cuoi"])]
        with np.errstate(divide="ignore", invalid="ignore"):  # file chỉ có 1 dòng
            cham = b8.cham(df["Loi"], df["Canh_bao"].to_numpy(), df["Timestamp"])
    return df, dot, co_nhan, tom_tat, cham


@st.cache_data(show_spinner="Đang lấy file mẫu...")
def file_mau():
    """Các dòng gốc, chưa làm sạch, của giai đoạn test; trả về nội dung CSV."""
    test = pd.read_csv(FILE_CHIA_TAP, encoding="utf-8-sig").iloc[2]
    goc = pd.read_excel(FILE_GOC)
    mau = goc[goc["Num"].between(test["Num đầu"], test["Num cuối"])]
    return mau.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ So từng khớp với tập train
@st.cache_data
def moc_khop():
    """Mốc 95% và 99% của độ lớn, lấy từ các dòng bình thường trong phần huấn luyện.

    Trả về (bảng mốc, tỉ lệ dòng bình thường vẫn có ít nhất một khớp vàng hoặc đỏ).
    """
    so_dong = int(pd.read_csv(FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"].iloc[0])
    hoc = pd.read_csv(buoc3().FILE_SACH, nrows=so_dong)
    do_lon = hoc.loc[hoc["Loi"] == 0, [f"{d}_{k}" for d in DAI_LUONG for k in KHOP]].abs()
    moc = do_lon.quantile([0.95, 0.99]).T.set_axis(["95%", "99%"], axis=1)
    return moc, float((do_lon > moc["95%"]).any(axis=1).mean())


def so_khop(dong, moc):
    """Mức 0/1/2 của từng khớp; màu của khớp là mức cao hơn giữa dòng điện và tốc độ."""
    hang = []
    for k in KHOP:
        h = {"Khớp": k}
        for d, ten in DAI_LUONG.items():
            do_lon, m = abs(float(dong[f"{d}_{k}"])), moc.loc[f"{d}_{k}"]
            h |= {ten: do_lon, f"{ten}: mốc 95%": m["95%"], f"{ten}: mốc 99%": m["99%"],
                  f"Mức {ten.lower()}": int(do_lon > m["95%"]) + int(do_lon > m["99%"])}
        h["Mức"] = max(h["Mức dòng điện"], h["Mức tốc độ"])
        hang.append(h)
    return pd.DataFrame(hang)


def so_do_svg(khop):
    """Hình cánh tay 6 khớp nhìn ngang, chỉ minh họa thứ tự khớp, không theo tư thế thật."""
    diem = [(150, 330), (150, 240), (270, 110), (450, 110), (540, 190), (640, 190)]
    # Chỗ đặt chữ của từng khớp: (x, y, căn lề)
    chu = [(185, 326, "start"), (118, 236, "end"), (238, 86, "end"),
           (450, 56, "middle"), (540, 242, "middle"), (674, 186, "start")]
    ten_khop = ["đế", "vai", "khuỷu", "cổ tay 1", "cổ tay 2", "cổ tay 3"]
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 440" '
         'font-family="Segoe UI, Arial, sans-serif">',
         '<rect width="860" height="440" fill="#ffffff"/>',
         '<rect x="90" y="358" width="120" height="14" rx="3" fill="#8a8a8a"/>',
         '<polyline points="' + " ".join(f"{x},{y}" for x, y in diem)
         + '" fill="none" stroke="#c9ccd1" stroke-width="26" stroke-linejoin="round" '
           'stroke-linecap="round"/>']
    for i, ((x, y), (cx, cy, le)) in enumerate(zip(diem, chu)):
        h = khop.iloc[i]
        ten_mau, nen, muc_chu = MUC[h["Mức"]]
        p.append(f'<circle cx="{x}" cy="{y}" r="25" fill="{nen}" stroke="#ffffff" stroke-width="3"/>'
                 f'<text x="{x}" y="{y + 6}" text-anchor="middle" font-size="17" '
                 f'font-weight="bold" fill="{muc_chu}">J{i}</text>'
                 f'<text x="{cx}" y="{cy}" text-anchor="{le}" font-size="15" fill="#191919">'
                 f'{ten_khop[i]}: <tspan font-weight="bold">{ten_mau.lower()}</tspan></text>')
        vuot = [t.lower() for t in DAI_LUONG.values() if h[f"Mức {t.lower()}"]]
        if vuot:
            p.append(f'<text x="{cx}" y="{cy + 18}" text-anchor="{le}" font-size="13" '
                     f'fill="#555555">do {" và ".join(vuot)}</text>')
    for i, ((ten, nen, _), y_nghia) in enumerate(zip(
            MUC, ("không vượt mốc 95%", "vượt mốc 95%", "vượt mốc 99%"))):
        x = 90 + 235 * i
        p.append(f'<circle cx="{x}" cy="412" r="9" fill="{nen}"/>'
                 f'<text x="{x + 16}" y="417" font-size="14" fill="#191919">{ten}: {y_nghia}</text>')
    return "".join(p) + "</svg>"


def ve_so_do(df, mot_dot):
    """Sơ đồ khớp tại dòng có điểm lỗi cao nhất của đợt, kèm bảng so sánh."""
    dong = df.loc[df["Diem"].iloc[mot_dot["dau"]:mot_dot["cuoi"] + 1].idxmax()]
    moc, ti_le = moc_khop()
    khop = so_khop(dong, moc)
    st.markdown(f"**Sơ đồ 6 khớp lúc {dong['Lúc']}** (dòng có điểm lỗi cao nhất của đợt: "
                + f"{dong['Diem']:.2f}".replace(".", ",") + ")")
    st.image(so_do_svg(khop), width=760)
    if khop["Mức"].max() == 0:
        st.info(KHONG_KHOP_NAO)
    st.markdown(f"**{LUU_Y_KHOP}** Màu chỉ cho biết độ lớn dòng điện hoặc tốc độ của khớp tại "
                "dòng này cao hơn 95% hoặc 99% số dòng bình thường trong tập train.")
    st.caption(f"Ngay trong các dòng bình thường của tập train, {100 * ti_le:.0f}% vẫn có ít nhất "
               "một khớp vàng hoặc đỏ. Hình chỉ minh họa thứ tự khớp, không phải tư thế thật.")
    st.markdown("**Bảng so sánh từng khớp**")
    bang = khop.drop(columns="Mức")
    for t in ("Mức dòng điện", "Mức tốc độ"):
        bang[t] = bang[t].map(lambda i: MUC[i][0])
    st.dataframe(bang_so(bang.round(3)), hide_index=True)


# ------------------------------------------------------------------ Phiếu kiểm tra PDF
@st.cache_data(max_entries=5)
def tao_phieu(ten_file, tu, den, dot, nhip, luc_lap):
    """Phiếu A4 tiếng Việt; ô ghi chú và ô ký tên để trống, không kết luận đạt hay không đạt."""
    # Phông DejaVu đi kèm matplotlib, có đủ chữ tiếng Việt
    phong = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", phong / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVu-Dam", phong / "DejaVuSans-Bold.ttf"))
    thuong = ParagraphStyle("thuong", fontName="DejaVu", fontSize=9.5, leading=14)
    dam = ParagraphStyle("dam", parent=thuong, fontName="DejaVu-Dam")
    o_bang = ParagraphStyle("o_bang", parent=thuong, fontSize=8, leading=10.5)
    dau_bang = ParagraphStyle("dau_bang", parent=o_bang, fontName="DejaVu-Dam")
    tieu_de = ParagraphStyle("tieu_de", parent=dam, fontSize=15, leading=20, spaceAfter=2 * mm)
    muc = ParagraphStyle("muc", parent=dam, fontSize=11, leading=15, spaceBefore=5 * mm,
                         spaceAfter=2 * mm)
    rong = A4[0] - 36 * mm
    vien = ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#666666"))

    def khung(chu, nen):
        return Table([[Paragraph(html.escape(chu), dam)]], colWidths=[rong], style=TableStyle([
            vien, ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(nen)),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))

    phan = [Paragraph("PHIẾU KIỂM TRA ROBOT SAU SỬA CHỮA", tieu_de),
            Paragraph("Bản thử nghiệm", thuong), Spacer(1, 3 * mm), khung(LUU_Y, "#fff8e1")]
    if nhip:
        phan += [Spacer(1, 2 * mm), khung("CẢNH BÁO: " + nhip, "#fdecea")]
    phan += [Spacer(1, 3 * mm), Table(
        [[Paragraph(a, dam), Paragraph(html.escape(b), thuong)] for a, b in [
            ("Tên file", ten_file), ("Thời gian dữ liệu", f"{tu} đến {den} (UTC)"),
            ("Lập phiếu lúc", luc_lap), ("Số đợt cảnh báo", str(len(dot)))]],
        colWidths=[42 * mm, rong - 42 * mm],
        style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, -1), 0),
                          ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))]

    phan.append(Paragraph("Các đợt cảnh báo", muc))
    if dot.empty:
        phan.append(Paragraph("Không có đợt cảnh báo nào. Mô hình có thể bỏ sót lỗi, nên điều này "
                              "không khẳng định robot bình thường.", thuong))
    else:
        co_nhan = "Đối chiếu nhãn" in dot
        cot = ["STT", "Bắt đầu", "Kết thúc", "Số dòng", "Điểm lỗi cao nhất"]
        bang = [[Paragraph(c, dau_bang) for c in cot + (["Đối chiếu nhãn"] if co_nhan else [])]]
        for _, d in dot.iterrows():
            o = [str(d["STT"]), d["Bắt đầu"], d["Kết thúc"], str(d["Số dòng"]),
                 f"{d['Điểm lỗi cao nhất']:.2f}".replace(".", ",")]
            bang.append([Paragraph(c, o_bang) for c in o + ([d["Đối chiếu nhãn"]] if co_nhan else [])])
        ti_le = [1, 3.2, 3.2, 1.4, 1.8] + ([2.2] if co_nhan else [])
        phan.append(Table(bang, colWidths=[rong * t / sum(ti_le) for t in ti_le], repeatRows=1,
                          style=TableStyle([
                              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b5b5b5")),
                              ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, -1), 2),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 3)])))

    phan.append(KeepTogether([
        Paragraph("Ghi chú", muc),
        Table([[""]], colWidths=[rong], rowHeights=[38 * mm], style=TableStyle([vien])),
        Spacer(1, 5 * mm),
        Table([["", Paragraph("Người kiểm tra (ký, ghi rõ họ tên, ngày)", dam)], ["", ""]],
              colWidths=[rong * 0.45, rong * 0.55], rowHeights=[8 * mm, 30 * mm],
              style=TableStyle([("BOX", (1, 0), (1, 1), 0.7, colors.HexColor("#666666"))]))]))

    def chan_trang(trang, tai_lieu):
        trang.setFont("DejaVu", 7.5)
        trang.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Trang {tai_lieu.page}")

    ra = io.BytesIO()
    SimpleDocTemplate(ra, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=18 * mm, title="Phiếu kiểm tra robot sau sửa chữa",
                      author="").build(phan, onFirstPage=chan_trang, onLaterPages=chan_trang)
    return ra.getvalue()


@st.cache_data
def hai_file_mau():
    """Chia file mẫu làm hai nửa theo thời gian, không cắt giữa một đợt lỗi."""
    mau = pd.read_csv(io.BytesIO(file_mau()))
    sach, _, _ = lam_sach(mau.copy())
    giua = buoc8().buoc4.diem_cat(sach["Loi"].to_numpy(), len(sach) // 2)
    nua_dau = mau["Num"] < sach["Num"].iloc[giua]
    return [m.to_csv(index=False).encode("utf-8") for m in (mau[nua_dau], mau[~nua_dau])]


# ------------------------------------------------------------------ So sánh hai lần chạy
def tom_tat_lan_chay(df, dot):
    """Nhịp ghi, thời lượng (không tính chỗ ngắt) và số đợt cảnh báo mỗi giờ."""
    khoang = df["Timestamp"].diff().dt.total_seconds().dropna()
    nhip = float(khoang.median()) if len(khoang) else np.nan
    # File ghi thưa hơn 5 giây mỗi dòng thì khoảng nào cũng "ngắt", nên tính cả khoảng
    nguong = buoc8().NGUONG_NGAT_GIAY
    giay = float(khoang.sum() if nhip > nguong else khoang[khoang <= nguong].sum())
    return {"nhip": nhip, "giay": giay, "so_dot": len(dot),
            "moi_gio": len(dot) / (giay / 3600) if giay > 0 else np.nan}


def canh_bao_so_sanh(a, b):
    """Các lý do khiến hai lần chạy khó so sánh: khác nhịp ghi, thời lượng chênh nhiều."""
    ra = []
    nho, lon = sorted([a["nhip"], b["nhip"]])
    if not (nho > 0 and lon / nho <= 1 + CHENH_NHIP):  # gồm cả nhịp bằng 0 hoặc không có
        ra.append(f"Hai file khác nhịp ghi: A {ten_nhip(a['nhip'])}, B {ten_nhip(b['nhip'])}.")
    ngan, dai = sorted([a["giay"], b["giay"]])
    if dai > 0 and (dai - ngan) / dai > CHENH_THOI_LUONG:
        ra.append(f"Thời lượng chênh {so_viet(100 * (dai - ngan) / dai, 0)}% so với lần chạy dài "
                  f"hơn: A {thoi_luong(a['giay'])}, B {thoi_luong(b['giay'])}.")
    return ra


def ti_so_poisson(a, b):
    """Tỉ số số đợt mỗi giờ A/B và khoảng 95%, coi số đợt mỗi lần chạy theo Poisson.

    Khi biết tổng số đợt, số đợt của A theo phân phối nhị thức, nên khoảng của tỉ số suy
    ra từ khoảng Clopper-Pearson; cách này dùng được cả khi một bên có 0 đợt.
    Trả về None nếu không tính được (không có đợt nào, hoặc thời lượng bằng 0).
    """
    x, y = a["so_dot"], b["so_dot"]
    if x + y == 0 or min(a["giay"], b["giay"]) <= 0:
        return None
    he_so = b["giay"] / a["giay"]
    duoi = beta.ppf(0.025, x, y + 1) if x else 0.0
    tren = beta.ppf(0.975, x + 1, y) if y else 1.0

    def doi(p):
        return float(p / (1 - p) * he_so) if p < 1 else np.inf

    return (x / y * he_so if y else np.inf), doi(duoi), doi(tren)


def bang_so(bang):
    """Bảng hiện 3 chữ số thập phân với dấu phẩy; giá trị bên dưới vẫn là số."""
    return bang.style.format(precision=3, decimal=",", thousands=".")


def co_dau(chu, v):
    """Thêm dấu cho phần chênh lệch; `chu` là giá trị tuyệt đối đã viết thành chữ."""
    return ("+" if v > 0 else "−" if v < 0 else "") + chu


def so_viet(v, le):
    if np.isnan(v):
        return "không rõ"
    return "vô cùng" if np.isinf(v) else f"{v:.{le}f}".replace(".", ",")


def ten_nhip(nhip):
    return "không xác định" if np.isnan(nhip) else f"khoảng {so_viet(nhip, 3)} giây mỗi dòng"


def thoi_luong(giay):
    giay = round(giay)
    gio = f"{giay // 3600} giờ " if giay >= 3600 else ""
    return f"{gio}{giay % 3600 // 60} phút {giay % 60:02d} giây"


def phan_bo(hai_bang, khop):
    """Tỉ lệ % số dòng trong từng khoảng dòng điện; hai lần chạy dùng chung khoảng chia."""
    gia_tri = [df[f"Current_{khop}"].to_numpy() for df in hai_bang]
    moc = np.histogram_bin_edges(np.concatenate(gia_tri), bins=SO_COT)
    return pd.concat([pd.DataFrame({
        "Tu": moc[:-1], "Den": moc[1:], "Lần chạy": ten,
        "Phần trăm": 100 * np.histogram(v, bins=moc)[0] / len(v)})
        for ten, v in zip(LAN_CHAY, gia_tri)])


def ve_phan_bo(hai_bang):
    mau = alt.Scale(domain=LAN_CHAY, range=MAU_LAN)
    st.html("".join(  # một chú thích màu chung cho cả 6 biểu đồ
        f'<span style="margin-right:1.5rem"><span style="display:inline-block;width:0.9rem;'
        f'height:0.9rem;border-radius:2px;background:{m};vertical-align:-0.1rem;'
        f'margin-right:0.4rem"></span>{t}</span>' for t, m in zip(LAN_CHAY, MAU_LAN)))
    for hang in (KHOP[:3], KHOP[3:]):
        for o, k in zip(st.columns(3), hang):
            bang = phan_bo(hai_bang, k)
            goc = alt.Chart(bang).encode(
                x=alt.X("Tu:Q", title="Dòng điện", scale=alt.Scale(nice=False, zero=False)),
                color=alt.Color("Lần chạy:N", scale=mau, legend=None))
            # Nền mờ và đường viền, để phần chồng nhau của hai lần chạy vẫn thấy được
            nen = goc.mark_rect(opacity=0.25).encode(
                x2="Den:Q", y=alt.Y("Phần trăm:Q", title="% số dòng"), y2=alt.datum(0),
                tooltip=["Lần chạy:N", alt.Tooltip("Tu:Q", title="Từ", format=".3f"),
                         alt.Tooltip("Den:Q", title="Đến", format=".3f"),
                         alt.Tooltip("Phần trăm:Q", format=".1f")])
            vien = goc.mark_line(interpolate="step-after", strokeWidth=2).encode(y="Phần trăm:Q")
            o.markdown(f"**Khớp {k}**")
            o.altair_chart((nen + vien).properties(height=220).configure(locale=KIEU_SO).configure_axis(
                gridColor="#e7e7e7").configure_axisX(grid=False), width="stretch")


# ------------------------------------------------------------------ Biểu đồ
def truc_x(tu, den, tieu_de=None):
    """Trục giờ UTC với các vạch tròn; tieu_de=None thì ẩn nhãn (dùng chung trục dưới)."""
    buoc = next((b for b in (1, 5, 10, 30, 60, 300, 600, 1800, 3600, 10800, 43200)
                 if (den - tu) / b <= 10), max(86400, int((den - tu) / 10)))
    mau = "%d/%m %H:%M" if den - tu > 86400 else "%H:%M:%S"
    vach = list(range(int(-(-tu // buoc) * buoc), int(den) + 1, buoc))
    return alt.X("Giay:Q", scale=alt.Scale(domain=[tu, den], nice=False), title=tieu_de,
                 axis=alt.Axis(labelExpr=f"utcFormat(datum.value * 1000, '{mau}')", values=vach,
                               grid=False, labels=tieu_de is not None,
                               ticks=tieu_de is not None, labelOverlap=True))


def ve(bieu_do, cao, **them):
    # Lề trái cố định để các biểu đồ thẳng cột với nhau
    return st.altair_chart(bieu_do.properties(height=cao).configure(locale=KIEU_SO).configure_axisY(
        minExtent=70, maxExtent=70, gridColor="#e7e7e7"), width="stretch", **them)


def ve_dong_thoi_gian(df, dot, co_nhan, dang_chon, do_rong):
    """Mỗi vạch là một đợt; bấm vào đợt cảnh báo để chọn."""
    hang = ["Lỗi thật", "Cảnh báo"] if co_nhan else ["Cảnh báo"]
    giay, luc = df["Giay"].to_numpy(), df["Lúc"].to_numpy()

    def bang(cap, ten, stt):
        a, b = np.array(cap, dtype=int).reshape(-1, 2).T
        return pd.DataFrame({"STT": stt, "Hàng": ten, "Giay": giay[a], "Het": giay[b] + do_rong,
                             "Bắt đầu": luc[a], "Số dòng": b - a + 1})

    du_lieu = bang(dot[["dau", "cuoi"]], "Cảnh báo", dot["STT"].to_numpy())
    du_lieu["Loại"] = np.where(du_lieu["STT"] == dang_chon, "Đang chọn", "Cảnh báo")
    if co_nhan:
        that = bang(buoc8().cac_dot(df["Loi"]), "Lỗi thật", 0)
        du_lieu = pd.concat([du_lieu, that.assign(Loại="Lỗi thật")])
    mau = alt.Scale(domain=["Lỗi thật", "Cảnh báo", "Đang chọn"],
                    range=[MAU_LOI, MAU_CANH_BAO, MAU_KHOP[0]])
    chon = alt.selection_point(name="chon", fields=["STT"], on="click", empty=False)
    # Viền 3 px để đợt chỉ dài 1 giây vẫn thấy và bấm được
    ve(alt.Chart(du_lieu).mark_bar(height=30, strokeWidth=3, cursor="pointer").encode(
        x=truc_x(giay[0], giay[-1] + do_rong, "Giờ ghi trong file (UTC)"), x2="Het:Q",
        y=alt.Y("Hàng:N", title=" ", scale=alt.Scale(domain=hang)),
        color=alt.Color("Loại:N", scale=mau, legend=None),
        stroke=alt.Stroke("Loại:N", scale=mau, legend=None),
        tooltip=["Hàng:N", "Bắt đầu:N", "Số dòng:Q"],
    ).add_params(chon), 190 if co_nhan else 140,
       key="dong_thoi_gian", on_select=chon_tu_bieu_do, selection_mode="chon")


def ve_chi_tiet(df, mot_dot, co_nhan, khop, do_rong):
    """Dòng điện, tốc độ, điểm lỗi và nhãn quanh một đợt; đợt đó được tô nền."""
    dau, cuoi = df["Giay"].iloc[mot_dot["dau"]], df["Giay"].iloc[mot_dot["cuoi"]] + do_rong
    tu = max(dau - GIAY_QUANH, df["Giay"].iloc[0])
    den = min(cuoi + GIAY_QUANH, df["Giay"].iloc[-1] + do_rong)
    cua_so = df[df["Giay"].between(tu, den)].copy()
    nen = alt.Chart(pd.DataFrame({"Giay": [dau], "Het": [cuoi]})).mark_rect(
        color=MAU_CANH_BAO, opacity=0.13).encode(x=truc_x(tu, den), x2="Het:Q")

    for tieu_de, tien_to in [("Dòng điện các khớp", "Current"), ("Tốc độ các khớp", "Speed")]:
        cot = [f"{tien_to}_{k}" for k in khop]
        dai = cua_so.melt(["Giay", "Lúc", "Doan"], cot, "Khớp", "Giá trị")
        dai["Khớp"] = dai["Khớp"].str.removeprefix(f"{tien_to}_")
        duong = alt.Chart(dai).mark_line(strokeWidth=2).encode(
            x=truc_x(tu, den), y=alt.Y("Giá trị:Q", title=tieu_de.split(" các")[0]),
            color=alt.Color("Khớp:N", scale=alt.Scale(domain=KHOP, range=MAU_KHOP),
                            legend=alt.Legend(orient="top", title=None, values=khop)),
            detail="Doan:N",  # không nối đường qua chỗ ngắt
            tooltip=["Lúc:N", "Khớp:N", alt.Tooltip("Giá trị:Q", format=".3f")])
        st.markdown(f"**{tieu_de}**")
        ve(nen + duong, 270)

    nguong = buoc8().NGUONG
    ke = alt.Chart(pd.DataFrame({"y": [nguong]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=1.5, color=MAU_CHU_PHU).encode(y="y:Q")
    diem = alt.Chart(cua_so[["Giay", "Lúc", "Doan", "Diem"]]).mark_line(
        strokeWidth=2, color=MAU_KHOP[0]).encode(
        x=truc_x(tu, den), y=alt.Y("Diem:Q", title="Điểm lỗi", scale=alt.Scale(domain=[0, 1])),
        detail="Doan:N",
        tooltip=["Lúc:N", alt.Tooltip("Diem:Q", title="Điểm lỗi", format=".3f")])
    st.markdown("**Điểm lỗi (nét đứt: ngưỡng 0,28)**")
    ve(nen + ke + diem, 180)

    hang = [("Lỗi thật", "Loi"), ("Cảnh báo", "Canh_bao")] if co_nhan else [("Cảnh báo", "Canh_bao")]
    o = pd.concat([cua_so.loc[cua_so[c] == 1, ["Giay", "Lúc"]].assign(Hàng=t) for t, c in hang])
    o["Het"] = o["Giay"] + do_rong
    st.markdown("**Cảnh báo so với lỗi thật**" if co_nhan else "**Cảnh báo**")
    ve(alt.Chart(o).mark_bar(height=20, clip=True).encode(
        x=truc_x(tu, den, "Giờ ghi trong file (UTC)"), x2="Het:Q",
        y=alt.Y("Hàng:N", title=" ", scale=alt.Scale(domain=[t for t, _ in hang])),
        color=alt.Color("Hàng:N", legend=None, scale=alt.Scale(
            domain=["Lỗi thật", "Cảnh báo"], range=[MAU_LOI, MAU_CANH_BAO])),
        tooltip=["Lúc:N", "Hàng:N"]), 150 if co_nhan else 120)

    with st.expander(f"Bảng số liệu của {len(cua_so)} dòng đang hiện"):
        so = [f"{t}_{k}" for t in ("Current", "Speed") for k in KHOP] + ["Diem"]
        ten = {"Diem": "Điểm lỗi", "Canh_bao": "Cảnh báo", "Loi": "Lỗi thật",
               **{f"Current_{k}": f"Dòng điện {k}" for k in KHOP},
               **{f"Speed_{k}": f"Tốc độ {k}" for k in KHOP}}
        bang = cua_so[["Lúc", *so, "Canh_bao"] + (["Loi"] if co_nhan else [])]
        st.dataframe(bang_so(bang.round(3).rename(columns=ten)), hide_index=True)


# ------------------------------------------------------------------ Giao diện
def chon_mau():
    st.session_state.nguon = "mau"


def chon_tai_len():
    st.session_state.nguon = "tai_len"


def chon_tu_bieu_do():
    """Bấm vào một đợt cảnh báo trên dòng thời gian; bấm vào lỗi thật thì bỏ qua."""
    diem = st.session_state.dong_thoi_gian.selection.get("chon", [])
    if diem and diem[0].get("STT"):
        st.session_state.dot = int(diem[0]["STT"])


def doi_dot(buoc):
    st.session_state.dot += buoc


def chon_hai_mau():
    st.session_state.nguon_hai = "mau"


def chon_hai_tai_len():
    st.session_state.nguon_hai = "tai_len"


def chon_hai_file():
    """Thanh bên của chế độ so sánh. Trả về ([(tên, nội dung) hoặc None] * 2, có phải mẫu)."""
    with st.sidebar:
        st.header("Dữ liệu")
        tai_len = [st.file_uploader(f"{ten} (CSV hoặc .xlsx)", type=["csv", "xlsx"],
                                    on_change=chon_hai_tai_len, key=f"tai_len_{ten[-1]}")
                   for ten in LAN_CHAY]
        st.caption(NHAC_TAI_LEN)
        st.button("Dùng hai file mẫu", on_click=chon_hai_mau, width="stretch")
    if st.session_state.get("nguon_hai") == "mau":
        return list(zip(LAN_CHAY, hai_file_mau())), True
    return [(f.name, f.getvalue()) if f is not None else None for f in tai_len], False


def khung_luu_y(*cac_y):
    """Một khung duy nhất chứa mọi lưu ý của trang."""
    st.warning("\n".join(f"- {y}" for y in cac_y) if len(cac_y) > 1 else cac_y[0])


def trang_so_sanh():
    cac_file, la_mau = chon_hai_file()
    khung_luu_y(LUU_Y, LUU_Y_SO_SANH, *([LUU_Y_MAU] if la_mau else []))
    if None in cac_file:
        st.info("Tải đủ hai file, hoặc bấm **Dùng hai file mẫu** ở thanh bên trái để bắt đầu.")
        st.stop()
    ket_qua = []
    for ten, file in zip(LAN_CHAY, cac_file):
        try:
            ket_qua.append(phan_tich(*file))
        except LoiFile as loi:
            st.error(f"**{ten}: không dùng được file {file[0]}.** {loi}")
    if len(ket_qua) < 2:
        st.stop()
    hai_bang = [k[0] for k in ket_qua]
    hai_tom_tat = [tom_tat_lan_chay(k[0], k[1]) for k in ket_qua]

    van_de = [f"**Khó so sánh.** {ly_do}" for ly_do in canh_bao_so_sanh(*hai_tom_tat)]
    for ten, df in zip(LAN_CHAY, hai_bang):
        nhip = kiem_tra_nhip(df["Timestamp"])
        if nhip:
            van_de.append(f"**{ten}: kết quả không đáng tin.** {nhip}")
    if van_de:
        st.error("\n".join(f"- {v}" for v in van_de))

    st.subheader("So sánh số liệu")
    a, b = hai_tom_tat
    giay, dot, moi_gio = (a[c] - b[c] for c in ("giay", "so_dot", "moi_gio"))
    st.table(pd.DataFrame([
        ("Thời lượng", thoi_luong(a["giay"]), thoi_luong(b["giay"]),
         co_dau(f"{abs(round(giay))} giây" if abs(round(giay)) < 60 else thoi_luong(abs(giay)),
                round(giay))),
        ("Số đợt cảnh báo", str(a["so_dot"]), str(b["so_dot"]), co_dau(str(abs(dot)), dot)),
        ("Số đợt mỗi giờ", so_viet(a["moi_gio"], 1), so_viet(b["moi_gio"], 1),
         co_dau(so_viet(abs(moi_gio), 1), moi_gio)),
    ], columns=["Chỉ số", *LAN_CHAY, "Chênh lệch (A − B)"]).set_index("Chỉ số"))

    ti_so = ti_so_poisson(a, b)
    if ti_so is None:
        st.info("Không tính được tỉ số số đợt mỗi giờ, vì cả hai lần chạy đều không có đợt cảnh "
                "báo nào hoặc có lần chạy quá ngắn.")
    else:
        giua, duoi, tren = ti_so
        ngau_nhien = duoi <= 1 <= tren
        (st.info if ngau_nhien else st.warning)(
            f"**{CO_THE_NGAU_NHIEN if ngau_nhien else KHAC_NHAU}.** Tỉ số số đợt mỗi giờ A/B là "
            f"{so_viet(giua, 2)}, khoảng 95% từ {so_viet(duoi, 2)} đến {so_viet(tren, 2)}.")
        st.caption("Ước lượng thô theo Poisson: các đợt có thể đi thành cụm, "
                   "nên khoảng thật có thể rộng hơn.")
    st.caption("  \n".join(
        f"{ten}: " + ("" if la_mau else f"{file[0]}, ")
        + f"{k[0]['Lúc'].iloc[0]} đến {k[0]['Lúc'].iloc[-1]}, {k[3]['sach']} dòng, "
          f"nhịp ghi {ten_nhip(t['nhip'])}."
        for ten, file, k, t in zip(LAN_CHAY, cac_file, ket_qua, hai_tom_tat))
        + "  \nThời lượng không tính các chỗ ngắt hơn 5 giây.")

    st.subheader("Phân bố dòng điện từng khớp")
    st.caption("Trục đứng là phần trăm số dòng của mỗi lần chạy, nên so được cả khi số dòng khác "
               "nhau. Mỗi khớp có thang đo riêng. Phân bố khác nhau có thể chỉ do bài thử khác nhau.")
    ve_phan_bo(hai_bang)
    with st.expander("Bảng số liệu dòng điện từng khớp"):
        bang = pd.DataFrame([
            {"Khớp": k, **{f"{ten[-1]}: {nhan}": float(df[f"Current_{k}"].quantile(q))
                           for nhan, q in [("mốc 5%", 0.05), ("trung vị", 0.5), ("mốc 95%", 0.95)]
                           for ten, df in zip(LAN_CHAY, hai_bang)}} for k in KHOP])
        st.dataframe(bang_so(bang.round(3)), hide_index=True)


def chon_du_lieu():
    """Thanh bên: tải file hoặc dùng file mẫu. Trả về (tên, nội dung) hoặc None."""
    with st.sidebar:
        st.header("Dữ liệu")
        tai_len = st.file_uploader("Tải file CSV hoặc Excel (.xlsx)", type=["csv", "xlsx"],
                                   on_change=chon_tai_len, key="tai_len")
        st.caption(NHAC_TAI_LEN)
        st.button("Dùng file mẫu (tập test)", on_click=chon_mau, width="stretch")
        if st.session_state.get("nguon") == "mau":
            st.download_button("Tải file mẫu về", file_mau(), "file_mau_tap_test.csv",
                               "text/csv", width="stretch")
        with st.expander("File cần có những cột nào?"):
            st.markdown(
                "- `Timestamp`, ví dụ 2022-10-26T08:17:21.847Z\n"
                "- `Current_J0` đến `Current_J5`\n- `Speed_J0` đến `Speed_J5`\n"
                "- `Temperature_J0` (hoặc `Temperature_T0`) đến `Temperature_J5`\n"
                "- `Tool_current`\n\n"
                "Không bắt buộc: `Robot_ProtectiveStop` và `grip_lost`. Có đủ cả hai cột thì "
                "công cụ đối chiếu cảnh báo với lỗi thật.\n\n"
                "Giá trị phải cùng cách ghi với bộ UR3 CobotOps, khoảng 1 dòng mỗi giây.")
    if st.session_state.get("nguon") == "mau":
        return "file_mau_tap_test.csv", file_mau()
    if tai_len is not None:
        return tai_len.name, tai_len.getvalue()
    return None


def main():
    st.set_page_config(page_title="Kiểm tra robot sau sửa chữa", layout="wide")
    st.title(f"{TEN} :gray-badge[{NHAN_THU_NGHIEM}]")

    if nap_mo_hinh() is None:
        khung_luu_y(LUU_Y)
        st.error("Chưa có mô hình phù hợp trong models/. Hãy mở app.py một lần để tạo mô hình: "
                 "`.\\.venv\\Scripts\\python.exe -m streamlit run app.py`")
        st.stop()
    if st.sidebar.radio("Chế độ", [MOT_FILE, HAI_FILE], key="che_do") == HAI_FILE:
        trang_so_sanh()
        return
    khung_luu_y(LUU_Y)
    file = chon_du_lieu()
    if file is None:
        st.info("Tải file dữ liệu hoặc bấm **Dùng file mẫu** ở thanh bên trái để bắt đầu.")
        st.stop()
    try:
        df, dot, co_nhan, tom_tat, cham = phan_tich(*file)
    except LoiFile as loi:
        st.error(f"**Không dùng được file {file[0]}.** {loi}")
        st.stop()

    # Đổi file thì quay về đợt đầu tiên
    ma = hashlib.sha256(file[1]).hexdigest()
    if st.session_state.get("ma_file") != ma:
        st.session_state.ma_file = ma
        st.session_state.dot = 1

    # --- Tổng quan ---
    st.subheader("Tổng quan")
    nhip = kiem_tra_nhip(df["Timestamp"])
    if nhip:
        st.error(f"**KẾT QUẢ KHÔNG ĐÁNG TIN.** {nhip}")
    st.caption(f"{file[0]}: đọc {tom_tat['goc']} dòng, bỏ {tom_tat['trung']} dòng trùng và "
               f"{tom_tat['thieu']} dòng mất tín hiệu, phân tích {tom_tat['sach']} dòng "
               f"({df['Lúc'].iloc[0]} đến {df['Lúc'].iloc[-1]}).")
    o = st.columns(4)
    o[0].metric("Đợt cảnh báo", len(dot))
    o[1].metric("Dòng cảnh báo", int(df["Canh_bao"].sum()))
    if co_nhan:
        o[2].metric("Đợt lỗi bắt được", f"{cham['Số đợt bắt được']}/{cham['Số đợt lỗi']}")
        o[3].metric("Đợt báo nhầm", cham["Số đợt báo nhầm"])
    else:
        st.caption("File không có đủ hai cột nhãn Robot_ProtectiveStop và grip_lost, "
                   "nên không biết cảnh báo nào đúng, cảnh báo nào nhầm.")
    phieu = tao_phieu(file[0], df["Lúc"].iloc[0], df["Lúc"].iloc[-1], dot, nhip,
                      datetime.now().strftime("%d/%m/%Y %H:%M"))
    st.download_button("Tải phiếu kiểm tra (PDF)", phieu, "phieu_kiem_tra_robot.pdf",
                       "application/pdf", on_click="ignore")
    if dot.empty:
        st.info("Không có đợt cảnh báo nào. Điều này không có nghĩa là robot chắc chắn "
                "bình thường, vì mô hình có thể bỏ sót lỗi.")
        st.stop()

    # --- Dòng thời gian và chọn đợt ---
    st.subheader("Dòng thời gian các đợt cảnh báo")
    st.caption("Bấm vào một vạch cảnh báo hoặc chọn trong danh sách. Màu xanh là đợt đang chọn.")
    khoang = df["Giay"].diff()
    khoang = khoang[khoang.between(0, buoc8().NGUONG_NGAT_GIAY, inclusive="right")]
    do_rong = float(khoang.median()) if len(khoang) else 1.0  # bề rộng của một dòng dữ liệu
    ve_dong_thoi_gian(df, dot, co_nhan, st.session_state.dot, do_rong)

    def ten_dot(i):
        d = dot.iloc[i - 1]
        return (f"Đợt {i}: {d['Bắt đầu']}, {d['Số dòng']} dòng, điểm cao nhất "
                + f"{d['Điểm lỗi cao nhất']:.2f}".replace(".", ",")
                + (f", {d['Đối chiếu nhãn'].lower()}" if co_nhan else ""))

    a, b, c = st.columns([6, 1, 1], vertical_alignment="bottom")
    a.selectbox("Đợt cảnh báo cần xem", dot["STT"].tolist(), format_func=ten_dot, key="dot")
    b.button("‹ Trước", on_click=doi_dot, args=(-1,), width="stretch",
             disabled=st.session_state.dot <= 1)
    c.button("Sau ›", on_click=doi_dot, args=(1,), width="stretch",
             disabled=st.session_state.dot >= len(dot))
    with st.expander(f"Danh sách {len(dot)} đợt cảnh báo"):
        st.dataframe(bang_so(dot.drop(columns=["dau", "cuoi"]).round(3)), hide_index=True)

    # --- Chi tiết quanh đợt đang chọn ---
    st.subheader(f"Tín hiệu quanh đợt {st.session_state.dot}")
    st.caption(f"Hiện thêm {GIAY_QUANH} giây trước và sau. Vùng tô hồng là đợt cảnh báo đang chọn.")
    khop = st.multiselect("Khớp hiển thị", KHOP, KHOP, placeholder="Chọn khớp") or KHOP
    ve_chi_tiet(df, dot.iloc[st.session_state.dot - 1], co_nhan, khop, do_rong)

    # --- Sơ đồ khớp chỉ để tham khảo: màu không giúp phân biệt đợt cảnh báo ---
    with st.expander("Tham khảo: số liệu từng khớp", expanded=False):
        ve_so_do(df, dot.iloc[st.session_state.dot - 1])


if __name__ == "__main__":
    main()
