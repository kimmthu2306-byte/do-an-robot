"""Công cụ hỗ trợ kiểm tra robot sau sửa chữa (bản thử nghiệm).

Chạy: .\\.venv\\Scripts\\python.exe -m streamlit run kiem_tra_robot.py

Tải một file dữ liệu có cột như UR3 CobotOps, xem các đợt cảnh báo và tín hiệu quanh
từng đợt. Dùng mô hình đã lưu của app.py, ngưỡng 0,28 và cách "Báo ngay". Làm sạch như
bước 1, tạo đặc trưng bằng chính hàm của bước 3, đếm đợt bằng chính hàm của bước 8.
Công cụ không ghi gì ra đĩa.
"""

import hashlib
import importlib.util
import io
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

GOC = Path(__file__).resolve().parent
FILE_MO_HINH = GOC / "models" / "random_forest_buoc5.joblib"
FILE_GOC = GOC / "data" / "raw" / "dataset_02052023.xlsx"
FILE_CHIA_TAP = GOC / "results" / "04_chia_tap.csv"

TEN = "Công cụ hỗ trợ kiểm tra robot sau sửa chữa (bản thử nghiệm)"
LUU_Y = ("Cảnh báo chỉ gợi ý đoạn cần xem lại, không kết luận robot hỏng. "
         "Mô hình mới kiểm tra trên dữ liệu UR3 công khai.")
KHOP = [f"J{i}" for i in range(6)]
NHAN = ["Robot_ProtectiveStop", "grip_lost"]
MAU_KHOP = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MAU_LOI, MAU_CANH_BAO, MAU_CHU_PHU = "#191919", "#ec4647", "#666666"
GIAY_QUANH = 30   # xem thêm bao nhiêu giây trước và sau đợt cảnh báo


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


# ------------------------------------------------------------------ Mô hình
@st.cache_resource
def nap_mo_hinh():
    luu = joblib.load(FILE_MO_HINH) if FILE_MO_HINH.exists() else {}
    if luu.get("sklearn") != sklearn.__version__:
        return None
    return luu


@st.cache_data(max_entries=3, show_spinner="Đang phân tích file...")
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
    return st.altair_chart(bieu_do.properties(height=cao).configure_axisY(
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
        st.dataframe(bang.round(3).rename(columns=ten), hide_index=True, column_config={
            ten[c]: st.column_config.NumberColumn(format="%.3f") for c in so})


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


def chon_du_lieu():
    """Thanh bên: tải file hoặc dùng file mẫu. Trả về (tên, nội dung) hoặc None."""
    with st.sidebar:
        st.header("Dữ liệu")
        tai_len = st.file_uploader("Tải file CSV hoặc Excel (.xlsx)", type=["csv", "xlsx"],
                                   on_change=chon_tai_len, key="tai_len")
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
    st.title(TEN)
    st.warning(f"**{LUU_Y}**")

    if nap_mo_hinh() is None:
        st.error("Chưa có mô hình phù hợp trong models/. Hãy mở app.py một lần để tạo mô hình: "
                 "`.\\.venv\\Scripts\\python.exe -m streamlit run app.py`")
        st.stop()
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
        st.dataframe(dot.drop(columns=["dau", "cuoi"]).round(3), hide_index=True, column_config={
            "Điểm lỗi cao nhất": st.column_config.NumberColumn(format="%.3f")})

    # --- Chi tiết quanh đợt đang chọn ---
    st.subheader(f"Tín hiệu quanh đợt {st.session_state.dot}")
    st.caption(f"Hiện thêm {GIAY_QUANH} giây trước và sau. Vùng tô hồng là đợt cảnh báo đang chọn.")
    khop = st.multiselect("Khớp hiển thị", KHOP, KHOP, placeholder="Chọn khớp") or KHOP
    ve_chi_tiet(df, dot.iloc[st.session_state.dot - 1], co_nhan, khop, do_rong)


if __name__ == "__main__":
    main()
