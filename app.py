"""Ứng dụng phát lại tập test: điểm lỗi, cảnh báo và lỗi thật theo thời gian.

Chạy: .\\.venv\\Scripts\\python.exe -m streamlit run app.py

Dùng đúng mô hình Random Forest của bước 4 và 5, cảnh báo theo cách "Báo ngay" và chấm
bằng chính hàm của bước 8. Lần đầu chạy, mô hình được huấn luyện lại, kiểm tra khớp với
kết quả bước 5 rồi mới lưu vào models/. Ứng dụng chỉ đọc, không ghi gì vào results/.
"""

import importlib.util
import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

GOC = Path(__file__).resolve().parent
FILE_MO_HINH = GOC / "models" / "random_forest_buoc5.joblib"
FILE_KET_QUA = GOC / "results" / "05_ket_qua_test.csv"
FILE_DU_DOAN = GOC / "results" / "05_du_doan_test.csv"

KHOP = [f"J{i}" for i in range(6)]
MAU_KHOP = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MAU_LOI, MAU_CANH_BAO, MAU_CHU_PHU = "#191919", "#ec4647", "#666666"
SO_DONG_HIEN = 90   # số dòng gần nhất hiện trên biểu đồ, mỗi dòng khoảng 1 giây
BUOC_MOC = 30       # các mốc chọn đoạn cách nhau 30 giây
NHIP = 1.0          # số giây giữa hai lần vẽ khi đang phát


# ------------------------------------------------------------------ Dữ liệu và mô hình
@st.cache_resource
def nap_buoc8():
    mo_ta = importlib.util.spec_from_file_location("buoc8", GOC / "src" / "08_giam_bao_nham.py")
    buoc8 = importlib.util.module_from_spec(mo_ta)
    mo_ta.loader.exec_module(buoc8)
    return buoc8


def kiem_tra(mo_hinh, test, cot):
    """Mô hình phải cho đúng F1 và đúng điểm từng dòng đã lưu ở bước 5."""
    buoc8 = nap_buoc8()
    diem = mo_hinh.predict_proba(test[cot])[:, 1]
    f1 = buoc8.buoc4.tinh_diem(
        test["Loi"].to_numpy(), (diem >= buoc8.NGUONG).astype(int))["F1"]
    kq = pd.read_csv(FILE_KET_QUA, encoding="utf-8-sig").set_index("Mô hình")
    f1_cu = kq.loc[buoc8.RF, "F1"]
    diem_cu = pd.read_csv(FILE_DU_DOAN, encoding="utf-8-sig")[f"Điểm {buoc8.RF}"]
    if abs(f1 - f1_cu) > 1e-4 or not np.allclose(diem, diem_cu, atol=1e-4):
        raise ValueError(f"Mô hình không khớp bước 5: F1 test {f1:.4f}, cần {f1_cu:.4f}")
    return diem, f1


@st.cache_resource(show_spinner="Đang chuẩn bị mô hình...")
def chuan_bi():
    """Trả về tập test kèm cột Diem và Giay, cùng F1 test đã kiểm tra."""
    buoc8 = nap_buoc8()
    buoc4 = buoc8.buoc4
    so_dong = pd.read_csv(buoc4.FILE_CHIA_TAP, encoding="utf-8-sig")["Số dòng"]
    cat_val, cat_test = int(so_dong[0]), int(so_dong[0] + so_dong[1])
    bang = pd.read_csv(buoc4.FILE_BO[buoc8.BO], parse_dates=["Timestamp"])
    cot = [c for c in bang.columns if c not in ("Num", "Timestamp", "Loi")]
    test = bang.iloc[cat_test:].reset_index(drop=True)

    luu = joblib.load(FILE_MO_HINH) if FILE_MO_HINH.exists() else {}
    if luu.get("sklearn") == sklearn.__version__ and luu.get("dac_trung") == cot:
        diem, f1 = kiem_tra(luu["mo_hinh"], test, cot)
    else:
        # Y hệt bước 4: cùng hàm tạo mô hình, cùng dữ liệu học
        hoc = bang.iloc[:cat_val]
        mo_hinh = buoc4.tao_mo_hinh()[buoc8.RF].fit(hoc[cot], hoc["Loi"])
        diem, f1 = kiem_tra(mo_hinh, test, cot)  # sai thì dừng ở đây, không lưu
        FILE_MO_HINH.parent.mkdir(exist_ok=True)
        joblib.dump({"mo_hinh": mo_hinh, "dac_trung": cot, "sklearn": sklearn.__version__},
                    FILE_MO_HINH, compress=3)
    test["Diem"] = diem
    test["Giay"] = (test["Timestamp"] - test["Timestamp"].iloc[0]).dt.total_seconds()
    return test, f1


def cham(phan, nguong):
    """Chấm một đoạn theo cách "Báo ngay", bằng hàm của bước 4 (dòng) và 8 (đợt)."""
    canh_bao = (phan["Diem"] >= nguong).to_numpy().astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):  # đoạn chỉ có 1 dòng
        theo_dot = nap_buoc8().cham(
            phan["Loi"], canh_bao, phan["Timestamp"].reset_index(drop=True))
    return {**theo_dot, **nap_buoc8().buoc4.tinh_diem(phan["Loi"].to_numpy(), canh_bao)}


# ------------------------------------------------------------------ Biểu đồ
def phut_giay(giay):
    return f"{int(giay) // 60:02d}:{int(giay) % 60:02d}"


def truc_x(mien, hien_nhan):
    nhan = ("(datum.value < 600 ? '0' : '') + floor(datum.value / 60) + ':' + "
            "(datum.value % 60 < 10 ? '0' : '') + floor(datum.value % 60)")
    return alt.X("Giay:Q", scale=alt.Scale(domain=mien, nice=False),
                 title="Thời gian từ đầu tập test (phút:giây)" if hien_nhan else None,
                 axis=alt.Axis(labelExpr=nhan, values=list(range(0, 1600, 10)), grid=False,
                               labels=hien_nhan, ticks=hien_nhan, labelOverlap=True))


def bieu_do_khop(cua_so, dau, ten_truc, khop, mien_x, mien_y):
    """Sáu đường của sáu khớp; màu gắn với khớp nên không đổi khi bỏ bớt khớp."""
    dai = cua_so.melt(["Giay", "Lúc"], [f"{dau}_{k}" for k in khop], "Khớp", "Giá trị")
    dai["Khớp"] = dai["Khớp"].str.removeprefix(f"{dau}_")
    return alt.Chart(dai).mark_line(strokeWidth=2, clip=True).encode(
        x=truc_x(mien_x, False),
        y=alt.Y("Giá trị:Q", title=ten_truc, scale=alt.Scale(domain=mien_y)),
        color=alt.Color("Khớp:N", scale=alt.Scale(domain=KHOP, range=MAU_KHOP),
                        legend=alt.Legend(orient="top", title=None, values=khop)),
        tooltip=["Lúc:N", "Khớp:N", alt.Tooltip("Giá trị:Q", format=".3f")],
    ).properties(height=270)


def bieu_do_diem(cua_so, nguong, mien_x):
    duong = alt.Chart(cua_so).mark_line(strokeWidth=2, color=MAU_KHOP[0], clip=True).encode(
        x=truc_x(mien_x, False),
        y=alt.Y("Diem:Q", title="Điểm lỗi", scale=alt.Scale(domain=[0, 1])),
        tooltip=["Lúc:N", alt.Tooltip("Diem:Q", title="Điểm lỗi", format=".3f"), "Kết quả:N"])
    ke = alt.Chart(pd.DataFrame({"y": [nguong]})).mark_rule(
        strokeDash=[6, 4], strokeWidth=1.5, color=MAU_CHU_PHU).encode(y="y:Q")
    return (ke + duong).properties(height=180)


def bieu_do_so_sanh(cua_so, mien_x):
    """Hai hàng: lỗi thật và cảnh báo; mỗi ô là một dòng dữ liệu."""
    dai = pd.concat([cua_so[cua_so["Loi"] == 1].assign(Hàng="Lỗi thật"),
                     cua_so[cua_so["Canh_bao"] == 1].assign(Hàng="Cảnh báo")])
    dai = dai.assign(Het=dai["Giay"] + 1)[["Giay", "Het", "Hàng", "Lúc", "Kết quả"]]
    hang = ["Lỗi thật", "Cảnh báo"]
    return alt.Chart(dai).mark_bar(height=20, clip=True).encode(
        x=truc_x(mien_x, True), x2="Het:Q",
        # Tên trục để trống (không phải None) để lề trái bằng các biểu đồ trên
        y=alt.Y("Hàng:N", title=" ", scale=alt.Scale(domain=hang)),
        color=alt.Color("Hàng:N", legend=None,
                        scale=alt.Scale(domain=hang, range=[MAU_LOI, MAU_CANH_BAO])),
        tooltip=["Lúc:N", "Hàng:N", "Kết quả:N"],
    ).properties(height=150)


# ------------------------------------------------------------------ Điều khiển phát
def ve_dau():
    st.session_state.vi_tri = 0.0
    st.session_state.dang_chay = False


def chay(so_dong):
    if st.session_state.vi_tri >= so_dong - 1:  # đã hết đoạn thì phát lại từ đầu
        st.session_state.vi_tri = 0.0
    st.session_state.dang_chay = True
    st.session_state.luc_cuoi = time.monotonic()


def dung():
    st.session_state.dang_chay = False


def den_cuoi(so_dong):
    st.session_state.vi_tri = float(so_dong - 1)
    st.session_state.dang_chay = False


# ------------------------------------------------------------------ Giao diện
st.set_page_config(page_title="Phát hiện lỗi robot UR3", layout="wide")
st.title("Phát hiện lỗi vận hành của robot công nghiệp")
st.warning("**Phát lại dữ liệu UR3 công khai, không phải robot đang chạy**")

test, f1_test = chuan_bi()
NGUONG_GOC = nap_buoc8().NGUONG
st.session_state.setdefault("vi_tri", 0.0)
st.session_state.setdefault("dang_chay", False)
st.session_state.setdefault("luc_cuoi", time.monotonic())

with st.sidebar:
    st.header("Điều khiển")
    giay_cuoi = float(test["Giay"].iloc[-1])
    moc = [*range(0, int(giay_cuoi), BUOC_MOC), int(np.ceil(giay_cuoi))]
    tu, den = st.select_slider("Đoạn phát (phút:giây)", options=moc, value=(moc[0], moc[-1]),
                               format_func=phut_giay, on_change=ve_dau, key="doan")
    if tu == den:
        st.error("Hãy chọn đoạn dài hơn 0 giây.")
        st.stop()
    doan = test[(test["Giay"] >= tu) & (test["Giay"] <= den)].reset_index(drop=True)

    a, b = st.columns(2)
    a.button("▶ Chạy", on_click=chay, args=(len(doan),), type="primary", width="stretch",
             disabled=st.session_state.dang_chay)
    b.button("⏸ Dừng", on_click=dung, width="stretch", disabled=not st.session_state.dang_chay)
    a.button("⏮ Về đầu", on_click=ve_dau, width="stretch")
    b.button("⏭ Đến cuối", on_click=den_cuoi, args=(len(doan),), width="stretch")
    toc_do = st.select_slider("Tốc độ phát", options=[1, 5, 10, 30, 60], value=5,
                              format_func=lambda v: f"{v}×")
    nguong = st.slider("Ngưỡng cảnh báo", 0.01, 0.99, NGUONG_GOC, 0.01, key="nguong")
    if abs(nguong - NGUONG_GOC) > 1e-9:
        st.caption("Ngưỡng của đồ án là 0,28, chọn trên validation. "
                   "Các ngưỡng khác chỉ để minh họa.")
    khop = st.multiselect("Khớp hiển thị", KHOP, KHOP, placeholder="Chọn khớp") or KHOP
    st.caption(f"Mô hình: Random Forest của bước 5, F1 trên tập test ở ngưỡng 0,28 là "
               f"{f1_test:.3f}".replace(".", ",") + ". Cảnh báo ngay khi điểm lỗi đạt ngưỡng.")


@st.fragment(run_every=NHIP if st.session_state.dang_chay else None)
def man_hinh():
    s = st.session_state
    if s.dang_chay:
        bay_gio = time.monotonic()
        # Dữ liệu ghi khoảng 1 dòng mỗi giây, nên 1× là tiến 1 dòng mỗi giây
        s.vi_tri = min(s.vi_tri + (bay_gio - s.luc_cuoi) * toc_do, len(doan) - 1)
        s.luc_cuoi = bay_gio
        if s.vi_tri >= len(doan) - 1:
            s.dang_chay = False
            st.rerun()  # vẽ lại cả trang để nút Chạy bật lại và ngừng hẹn giờ
    i = int(min(s.vi_tri, len(doan) - 1))
    da_phat = doan.iloc[:i + 1]

    st.progress((i + 1) / len(doan),
                f"{phut_giay(da_phat['Giay'].iloc[-1])} (dòng {i + 1}/{len(doan)} của đoạn)")

    # --- Số liệu ---
    kq, ca_doan = cham(da_phat, nguong), cham(doan, nguong)
    st.subheader("Kết quả đến thời điểm đang phát")
    o = st.columns(5)
    o[0].metric("Dòng lỗi bắt được", kq["Bắt đúng lỗi"])
    o[1].metric("Dòng lỗi bỏ sót", kq["Bỏ sót lỗi"])
    o[2].metric("Dòng báo nhầm", kq["Dòng báo nhầm"])
    o[3].metric("Đợt lỗi bắt được", f"{kq['Số đợt bắt được']}/{kq['Số đợt lỗi']}")
    o[4].metric("Đợt báo nhầm", kq["Số đợt báo nhầm"])
    st.caption(
        f"Tính cho cả đoạn đã chọn: bắt được {ca_doan['Bắt đúng lỗi']} dòng lỗi, "
        f"bỏ sót {ca_doan['Bỏ sót lỗi']}, báo nhầm {ca_doan['Dòng báo nhầm']}; "
        f"bắt được {ca_doan['Số đợt bắt được']}/{ca_doan['Số đợt lỗi']} đợt lỗi, "
        f"{ca_doan['Số đợt báo nhầm']} đợt báo nhầm.")

    # --- Trạng thái của dòng hiện tại ---
    cua_so = da_phat.tail(SO_DONG_HIEN).copy()
    cua_so["Canh_bao"] = (cua_so["Diem"] >= nguong).astype(int)
    cua_so["Lúc"] = cua_so["Giay"].map(phut_giay)
    cua_so["Kết quả"] = np.select(
        [(cua_so["Loi"] == 1) & (cua_so["Canh_bao"] == 1), cua_so["Loi"] == 1,
         cua_so["Canh_bao"] == 1],
        ["Bắt đúng lỗi", "Bỏ sót lỗi", "Báo nhầm"], "Bình thường")
    nay = cua_so.iloc[-1]
    hien = {"Bắt đúng lỗi": st.error, "Bỏ sót lỗi": st.warning,
            "Báo nhầm": st.warning, "Bình thường": st.success}[nay["Kết quả"]]
    hien(f"**{nay['Kết quả']}**: điểm lỗi " + f"{nay['Diem']:.2f}".replace(".", ",")
         + f", {'có' if nay['Canh_bao'] else 'không'} cảnh báo, "
         + f"thực tế {'có lỗi' if nay['Loi'] else 'bình thường'}")

    # --- Biểu đồ: cùng trục thời gian; trục đứng cố định theo cả tập test ---
    dau = float(cua_so["Giay"].iloc[0])
    mien_x = [dau, max(float(nay["Giay"]) + 1, dau + SO_DONG_HIEN)]
    dong_dien = [f"Current_{k}" for k in KHOP]
    toc = [f"Speed_{k}" for k in KHOP]

    def mien_y(cot):
        return [float(test[cot].min().min()), float(test[cot].max().max())]

    # Vẽ riêng từng biểu đồ để tự co theo bề rộng trang; lề trái cố định nên vẫn thẳng cột
    chu_nguong = f"{nguong:.2f}".replace(".", ",")
    for tieu_de, bieu_do in [
        ("Dòng điện các khớp",
         bieu_do_khop(cua_so, "Current", "Dòng điện", khop, mien_x, mien_y(dong_dien))),
        ("Tốc độ các khớp",
         bieu_do_khop(cua_so, "Speed", "Tốc độ", khop, mien_x, mien_y(toc))),
        (f"Điểm lỗi (nét đứt: ngưỡng {chu_nguong})", bieu_do_diem(cua_so, nguong, mien_x)),
        ("Cảnh báo so với lỗi thật", bieu_do_so_sanh(cua_so, mien_x)),
    ]:
        st.markdown(f"**{tieu_de}**")
        st.altair_chart(bieu_do.configure_axisY(
            minExtent=70, maxExtent=70, gridColor="#e7e7e7"), width="stretch")

    with st.expander(f"Bảng số liệu của {len(cua_so)} dòng đang hiện"):
        bang = cua_so[["Lúc", *dong_dien, *toc, "Diem", "Canh_bao", "Loi", "Kết quả"]]
        ten = {"Diem": "Điểm lỗi", "Canh_bao": "Cảnh báo", "Loi": "Lỗi thật",
               **{f"Current_{k}": f"Dòng điện {k}" for k in KHOP},
               **{f"Speed_{k}": f"Tốc độ {k}" for k in KHOP}}
        st.dataframe(bang.iloc[::-1].round(3).rename(columns=ten), hide_index=True, column_config={
            ten[c]: st.column_config.NumberColumn(format="%.3f")
            for c in [*dong_dien, *toc, "Diem"]})


man_hinh()

with st.expander("Cách tính"):
    st.markdown("""
- **Dòng** là một lần đo, khoảng 1 giây. **Đợt lỗi** là các dòng lỗi liền nhau, được tính
  là bắt được khi có cảnh báo ở ít nhất một dòng của đợt.
- **Đợt báo nhầm** là các dòng cảnh báo liền nhau mà không có dòng nào là lỗi. Khi đang phát,
  một đợt cảnh báo có thể tạm tính là báo nhầm rồi được bỏ ra nếu lỗi thật xuất hiện ngay sau đó.
- Khi chọn một đoạn ngắn, số đợt chỉ tính trong đoạn đó.
- Mô hình nhận biết lỗi tại thời điểm đang xét, không dự báo trước.
- Dữ liệu: UR3 CobotOps, UCI Machine Learning Repository, CC BY 4.0,
  https://doi.org/10.24432/C5J891
""")
