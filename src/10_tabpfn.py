"""Bước 10 (phân tích bổ sung): so sánh Random Forest với TabPFN v2 chạy trên máy.

Đầu vào : data/processed/*.csv, results/04_chia_tap.csv, results/06_kiem_tra_do_ben.csv
Đầu ra  : results/10_tabpfn.csv      điểm trung bình, thời gian và kết luận theo quy tắc
          results/10_theo_luot.csv   điểm từng lượt (trung bình các seed)

Chỉ đọc 80% dữ liệu đầu, dùng đúng 5 lượt và cách chọn ngưỡng của bước 6. Bộ đặc trưng
có nhiệt độ. Mọi tham số để mặc định, không dò thêm.

Bốn phương án:
  (1) Random Forest hiện tại        : 5 seed, lấy trung bình điểm số
  (2) Random Forest tách loại lỗi   : như bước 7, 5 seed
  (3) TabPFN v2                     : một lần chạy với seed mặc định
  (4) Trung bình RF và TabPFN       : trung bình điểm lỗi của (1) và (3), theo từng seed

Quy tắc đặt trước khi chạy: chỉ coi là tốt hơn nếu AP cao hơn (1) ở ít nhất 4/5 lượt.

TabPFN cần môi trường riêng trong .tabpfn/ (không đưa lên GitHub):
  .\\.tabpfn\\venv\\Scripts\\python.exe src\\10_tabpfn.py --tai-mo-hinh   (một lần, cần mạng)
  .\\.tabpfn\\venv\\Scripts\\python.exe src\\10_tabpfn.py                 (chặn mọi kết nối mạng)
Điểm TabPFN của từng phần được lưu tạm trong .tabpfn/diem/ để có thể chạy tiếp nếu bị ngắt.

TabPFN v2: Hollmann et al., Nature 2025, Prior Labs. Trọng số theo Prior Labs License.
"""

import importlib.util
import os
import socket
import sys
import time
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
THU_MUC_TABPFN = GOC / ".tabpfn"
TAI_MO_HINH = "--tai-mo-hinh" in sys.argv

# Phải đặt trước khi nạp tabpfn
os.environ["TABPFN_MODEL_CACHE_DIR"] = str(THU_MUC_TABPFN / "mo_hinh")
os.environ["HF_HOME"] = str(THU_MUC_TABPFN / "hf")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TABPFN_NO_BROWSER"] = "1"
# v2 khuyến nghị tối đa 1000 dòng khi chạy bằng CPU; bật để dùng đủ dữ liệu học
os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "true"


def chan_mang():
    """Mọi kết nối mạng trong chương trình này đều báo lỗi, nên dữ liệu không ra khỏi máy."""
    def cam(*_, **__):
        raise OSError("Bước 10 đã chặn kết nối mạng")

    os.environ["HF_HUB_OFFLINE"] = "1"
    socket.socket.connect = cam
    socket.socket.connect_ex = cam
    socket.create_connection = cam
    socket.getaddrinfo = cam


if not TAI_MO_HINH:
    chan_mang()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

_mo_ta = importlib.util.spec_from_file_location("buoc7", GOC / "src" / "07_tach_loi.py")
buoc7 = importlib.util.module_from_spec(_mo_ta)
_mo_ta.loader.exec_module(buoc7)
buoc6 = buoc7.buoc6

BO = "Có nhiệt độ"
CAC_SEED = buoc6.CAC_SEED
HIEN_TAI, TACH = "Random Forest hiện tại", "Random Forest tách hai loại lỗi"
TABPFN, GOP = "TabPFN v2", "Trung bình Random Forest và TabPFN"
SO_LUOT_CAN = 4


def tao_tabpfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    return TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu")


def diem_rf(x, y, hoc_den, cham_den, seed):
    """Random Forest của bước 5; trả về (điểm, số giây)."""
    mo_hinh = buoc6.tao_mo_hinh(buoc6.RF, buoc6.HIEN_TAI[2], seed).set_params(n_jobs=4)
    bat_dau = time.perf_counter()
    p = mo_hinh.fit(x[:hoc_den], y[:hoc_den]).predict_proba(x[hoc_den:cham_den])[:, 1]
    return p, time.perf_counter() - bat_dau


def diem_tabpfn(x, y, hoc_den, cham_den):
    """TabPFN v2 mặc định; trả về (điểm, số giây), lấy lại từ file nếu đã chạy."""
    file = THU_MUC_TABPFN / "diem" / f"v2_{hoc_den}_{cham_den}.npz"
    if file.exists():
        luu = np.load(file)
        return luu["p"], float(luu["giay"])
    mo_hinh = tao_tabpfn()
    bat_dau = time.perf_counter()
    p = mo_hinh.fit(x[:hoc_den], y[:hoc_den]).predict_proba(x[hoc_den:cham_den])[:, 1]
    giay = time.perf_counter() - bat_dau
    file.parent.mkdir(exist_ok=True)
    np.savez(file, p=p, giay=giay)
    return p, giay


def main():
    if TAI_MO_HINH:
        # Học thử trên số ngẫu nhiên, chỉ để thư viện tải file mô hình về
        rng = np.random.default_rng(0)
        tao_tabpfn().fit(rng.random((40, 3)), np.arange(40) % 2)
        print("Đã có mô hình trong", THU_MUC_TABPFN / "mo_hinh")
        return

    du_lieu, y, khoi = buoc6.doc_du_lieu()
    x = du_lieu[BO]
    nhan = pd.read_csv(buoc7.FILE_SACH, usecols=["Loi", *buoc7.LOAI.values()], nrows=len(y))
    if not np.array_equal(nhan["Loi"].to_numpy(), y):
        raise ValueError("Nhãn không khớp với bộ đặc trưng")
    cac_phan = range(buoc6.SO_LUOT + 1)  # phần mồi để chọn ngưỡng và 5 phần chấm
    y_phan = [y[khoi[k]:khoi[k + 1]] for k in cac_phan]

    # --- 1. TabPFN ---
    p_tab, giay_tab = [], 0.0
    for k in cac_phan:
        p, giay = diem_tabpfn(x, y, khoi[k], khoi[k + 1])
        p_tab.append(p)
        giay_tab += giay
        print(f"TabPFN phần {k}: học {khoi[k]} dòng, chấm {len(p)} dòng, {giay:.0f} giây",
              flush=True)
        if f"--chi-phan={k}" in sys.argv:  # chạy thử để đo tốc độ, không chấm điểm
            return

    # --- 2. Random Forest, chung và tách, từng seed ---
    bang, giay_rf, giay_tach = [], [], []
    for seed in CAC_SEED:
        chung = [diem_rf(x, y, khoi[k], khoi[k + 1], seed) for k in cac_phan]
        rieng = {t: [diem_rf(x, nhan[c].to_numpy(), khoi[k], khoi[k + 1], seed) for k in cac_phan]
                 for t, c in buoc7.LOAI.items()}
        giay_rf.append(sum(g for _, g in chung))
        giay_tach.append(sum(g for r in rieng.values() for _, g in r))
        p_rf = [p for p, _ in chung]
        p_tach = [1 - (1 - a[0]) * (1 - b[0]) for a, b in zip(*rieng.values())]
        for ten, p in [(HIEN_TAI, p_rf), (TACH, p_tach), (TABPFN, p_tab),
                       (GOP, [(a + b) / 2 for a, b in zip(p_rf, p_tab)])]:
            bang.append(buoc6.cham_cac_luot(y_phan, p).assign(**{"Phương án": ten, "Seed": seed}))
    bang = pd.concat(bang)

    # Random Forest phải cho đúng điểm đã báo ở bước 6
    cu = pd.read_csv(buoc6.THU_MUC_BANG / "06_kiem_tra_do_ben.csv", encoding="utf-8-sig")
    cu = cu.set_index("Phương án").loc[HIEN_TAI]
    moi = bang[bang["Phương án"] == HIEN_TAI][["F1", "AP"]].mean()
    if abs(moi["F1"] - cu["F1 trung bình"]) > 1e-3 or abs(moi["AP"] - cu["AP trung bình"]) > 1e-3:
        raise ValueError(f"Random Forest không khớp bước 6: {moi.to_dict()}")

    # --- 3. So theo quy tắc đặt trước ---
    thu_tu = [HIEN_TAI, TACH, TABPFN, GOP]
    theo_luot = bang.drop(columns="Seed").groupby(["Phương án", "Lượt"]).mean().loc[thu_tu]
    theo_luot.round(4).reset_index().to_csv(
        buoc6.THU_MUC_BANG / "10_theo_luot.csv", index=False, encoding="utf-8-sig")
    giay = {HIEN_TAI: np.mean(giay_rf), TACH: np.mean(giay_tach), TABPFN: giay_tab,
            GOP: np.mean(giay_rf) + giay_tab}
    hang = []
    for ten in thu_tu:
        d, goc = theo_luot.loc[ten], theo_luot.loc[HIEN_TAI]
        chenh = d["AP"] - goc["AP"]
        hon = int((chenh > 0).sum())
        hang.append({
            "Phương án": ten, "AP trung bình": d["AP"].mean(), "F1 trung bình": d["F1"].mean(),
            "Precision trung bình": d["Precision"].mean(), "Recall trung bình": d["Recall"].mean(),
            "Chênh AP so với hiện tại": chenh.mean(),
            "Độ lệch chuẩn của chênh giữa các lượt": chenh.std(ddof=1),
            "Số lượt AP cao hơn": hon, "Số lượt F1 cao hơn": int((d["F1"] > goc["F1"]).sum()),
            "Theo quy tắc 4/5 lượt": "Mốc so sánh" if ten == HIEN_TAI
            else "Tốt hơn" if hon >= SO_LUOT_CAN else "Chưa tốt hơn",
            "Thời gian một lần chạy 6 phần (giây)": giay[ten], "Vai trò": "Phân tích bổ sung",
        })
    kq = pd.DataFrame(hang)
    kq.round(4).to_csv(buoc6.THU_MUC_BANG / "10_tabpfn.csv", index=False, encoding="utf-8-sig")
    print()
    print(kq.drop(columns="Vai trò").round(3).set_index("Phương án").T.to_string())
    for c in ("AP", "F1"):
        print(f"\n{c} từng lượt:")
        print(theo_luot[c].unstack().loc[thu_tu].round(3).to_string())


if __name__ == "__main__":
    main()
