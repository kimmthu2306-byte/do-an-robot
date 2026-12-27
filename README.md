# Phân tích dữ liệu cảm biến và phát hiện lỗi vận hành của robot công nghiệp

Đồ án so sánh Logistic Regression và Random Forest trong việc phát hiện lỗi của cánh tay robot UR3 từ dữ liệu cảm biến (dòng điện, nhiệt độ, tốc độ khớp).

## Kết quả chính

Dữ liệu sạch có 7.355 dòng, trong đó 518 dòng lỗi (7,04%), gồm hai loại: dừng bảo vệ và mất kẹp. Dữ liệu được chia theo thời gian: 4.707 dòng để học, 1.177 dòng validation để chọn bộ đặc trưng và ngưỡng, 1.471 dòng cuối để test.

Kết quả trên tập test (98 dòng lỗi, 51 đợt lỗi), tính cho lớp lỗi:

| Mô hình | F1 | Khoảng 95% của F1 | Precision | Recall | Đợt lỗi bắt được |
|---|---|---|---|---|---|
| **Random Forest** (ngưỡng 0,28) | **0,560** | 0,485–0,629 | 0,508 | 0,622 | 39/51 |
| Logistic Regression (ngưỡng 0,69) | 0,220 | 0,157–0,283 | 0,159 | 0,357 | 24/51 |
| Luôn đoán bình thường | 0 | – | 0 | 0 | 0/51 |

Một đợt lỗi gồm các dòng lỗi liền nhau, và được tính là bắt được khi có ít nhất một dòng cảnh báo đúng trong đợt.

![So sánh hai mô hình trên tập test](images/05_2_so_sanh_mo_hinh_test.png)

![Ma trận nhầm lẫn trên tập test](images/05_1_ma_tran_nham_lan.png)

### Kết luận

- Random Forest tốt hơn Logistic Regression ở mọi chỉ số trong bảng trên.
- Random Forest nhận ra dừng bảo vệ (recall 0,696, 48/69 dòng) tốt hơn mất kẹp (recall 0,448, 13/29 dòng).
- Mô hình dựa nhiều nhất vào dòng điện và tốc độ của các khớp. Khi xáo trộn cả nhóm trên validation, F1 giảm lần lượt 0,511 và 0,349; với nhóm nhiệt độ, F1 gần như không đổi.

![Độ quan trọng của đặc trưng](images/05_4_do_quan_trong_dac_trung.png)

### Phân tích bổ sung: tinh chỉnh mô hình

Bước 6 thử 12 phương án Random Forest và 16 phương án boosting (`HistGradientBoostingClassifier`), chấm bằng cross-validation 5 lượt theo thời gian trên 80% dữ liệu đầu. Tập test không được dùng ở bước này.

| Phương án | F1 trung bình | AP trung bình | Số lượt có F1 cao hơn mô hình hiện tại |
|---|---|---|---|
| Random Forest hiện tại (có nhiệt độ) | 0,362 | **0,434** | – |
| Random Forest tốt nhất (có nhiệt độ) | 0,383 | 0,426 | 3/5 |
| Boosting tốt nhất (không nhiệt độ) | **0,387** | 0,409 | 1/5 |

Ngưỡng của mỗi lượt chỉ được chọn từ dữ liệu đứng trước phần chấm. Lượt 1 chỉ có 3 đợt lỗi để chọn ngưỡng, nên ngưỡng của lượt này kém chắc chắn nhất.

AP (average precision) đo khả năng xếp dòng lỗi lên trên dòng bình thường, không phụ thuộc ngưỡng. Điểm của Random Forest là trung bình 5 seed. Các điểm này không so trực tiếp được với kết quả trên tập test, vì dữ liệu học và dữ liệu chấm khác nhau.

Boosting có F1 trung bình cao hơn 0,024, nhưng chỉ hơn ở 1/5 lượt và AP lại thấp hơn. Random Forest tốt nhất chỉ hơn 0,021, trong khi mức chênh dao động 0,044 giữa các lượt (độ lệch chuẩn). Vì chưa có phương án nào tốt hơn rõ ràng, Random Forest ở bước 5 vẫn là kết quả chính.

### Phân tích bổ sung: tách riêng mô hình cho hai loại lỗi

Bước 7 so sánh một mô hình học chung mọi lỗi với hai mô hình riêng cho dừng bảo vệ và mất kẹp. Cả hai cách đều dùng Random Forest với tham số của bước 5, bộ có nhiệt độ và 5 lượt chia như bước 6. Điểm của hai mô hình riêng được gộp lại và dùng một ngưỡng chung. Tập test không được dùng. Bảng dưới là trung bình 5 lượt và 3 seed:

| Chỉ số | Một mô hình chung | Hai mô hình riêng | Số lượt mô hình riêng tốt hơn |
|---|---|---|---|
| F1, lỗi bất kỳ (tiêu chí chính) | 0,360 | **0,413** | 5/5 |
| AP, lỗi bất kỳ | 0,437 | **0,471** | 4/5 |
| AP dừng bảo vệ | 0,347 | **0,476** | 5/5 |
| AP mất kẹp | 0,327 | **0,459** | 5/5 |
| Precision, lỗi bất kỳ | **0,366** | 0,357 | 3/5 |
| Recall dừng bảo vệ | 0,673 | **0,775** | 3/5 |
| Recall mất kẹp | 0,628 | **0,640** | 4/5 |

Tách riêng cho F1 cao hơn ở cả 5 lượt, nên đây là hướng cải tiến có triển vọng nhất trong các hướng đã thử. Tuy vậy, mức tăng phụ thuộc nhiều vào một lượt (tăng 0,166, bốn lượt còn lại chỉ tăng khoảng 0,00–0,04), và có lượt chỉ có 2 đợt mất kẹp để chấm. Cần dữ liệu mới để xác nhận, nên kết quả chính vẫn là mô hình ở bước 5.

### Phân tích bổ sung: giảm báo nhầm bằng quy tắc xác nhận

Bước 8 giữ nguyên mô hình bước 5 và ngưỡng 0,28, chỉ thử yêu cầu nhiều dòng vượt ngưỡng trước khi cảnh báo. Quy tắc được chọn là quy tắc ít báo nhầm nhất mà không mất quá 10% số đợt lỗi bắt được so với báo ngay. Kết quả trên validation (43 đợt lỗi, 20 phút):

| Quy tắc | Đợt lỗi bắt được | Đợt báo nhầm | Đợt báo nhầm mỗi giờ | Độ trễ trung bình (giây) | Đạt điều kiện |
|---|---|---|---|---|---|
| **Báo ngay** | **38** | 8 | 24,0 | 0,5 | Có |
| 2 trong 3 dòng gần nhất | 30 | 6 | 18,0 | 1,4 | Không |
| 2 dòng liên tiếp | 29 | 7 | 21,0 | 1,5 | Không |
| 3 trong 5 dòng gần nhất | 16 | 9 | 27,0 | 1,8 | Không |

Đợt báo nhầm là các dòng cảnh báo liền nhau mà không có dòng nào là lỗi. Độ trễ chỉ tính trên các đợt bắt được.

Các quy tắc xác nhận **không cải thiện** được kết quả, nên vẫn giữ cách báo ngay. Nhiều đợt lỗi chỉ dài 1–2 dòng (khoảng 1–2 giây), nên khi quy tắc kịp xác nhận thì lỗi thường đã hết. Trên tập test, báo ngay bắt được 39/51 đợt lỗi, có 8 đợt báo nhầm (19,2 đợt mỗi giờ) và độ trễ trung bình 0,3 giây. Số đợt mỗi giờ chỉ là ước lượng thô vì mỗi tập chỉ dài 20–25 phút, và tập test đã được dùng ở bước 5 nên đây không phải là lần kiểm tra độc lập.

### Phân tích bổ sung: đường cong học

Bước 9 giữ Random Forest và bộ đặc trưng của bước 5, lần lượt học với 20% đến 100% số dòng của tập train, lấy các dòng gần validation nhất và không cắt ngang đợt lỗi. Điểm là AP trên validation, trung bình 5 seed. Tập test không được dùng.

| Phần train được dùng | Số dòng | Dòng lỗi | Đợt lỗi | AP trung bình | Khoảng 95% của AP |
|---|---|---|---|---|---|
| 20% | 941 | 63 | 23 | 0,487 | 0,405–0,605 |
| 40% | 1.883 | 100 | 34 | 0,569 | 0,464–0,701 |
| 60% | 2.824 | 161 | 57 | 0,609 | 0,515–0,719 |
| 80% | 3.766 | 225 | 74 | 0,631 | 0,546–0,730 |
| 100% | 4.707 | 305 | 87 | **0,643** | 0,556–0,745 |

![Đường cong học của Random Forest](images/09_duong_cong_hoc.png)

AP tăng ở mọi mức nhưng chậm dần: từ 80% lên 100% chỉ thêm 0,012 (khoảng 95%: 0,001–0,026). Kết quả gợi ý rằng thêm dữ liệu cùng loại có thể còn giúp ích ít nhiều, nhưng cần kiểm chứng trên dữ liệu mới. Validation chỉ có 43 đợt lỗi nên khoảng 95% khá rộng. Các mức lớn hơn cũng có thêm dữ liệu cũ hơn, gồm cả phiên 1, nên không tách được phần tăng là do nhiều dữ liệu hơn hay do dữ liệu đa dạng hơn.

### Phân tích bổ sung: so sánh với TabPFN

Bước 10 so sánh Random Forest với TabPFN v2 (Prior Labs), một mô hình học sẵn cho dữ liệu dạng bảng, trên 5 lượt chia và cách chọn ngưỡng của bước 6. Quy tắc đặt trước khi chạy: chỉ coi là tốt hơn nếu AP cao hơn Random Forest hiện tại ở ít nhất 4/5 lượt. Tập test không được dùng.

Điều kiện chạy TabPFN v2: **chạy trên CPU**, **tham số mặc định**, một lần chạy, chặn kết nối mạng nên dữ liệu không ra khỏi máy. **Dữ liệu học vượt mức khuyến nghị** 1.000 dòng khi chạy bằng CPU ở 4/5 lượt (1.961–4.903 dòng; lượt 1 có 981 dòng).

| Phương án | AP trung bình | F1 trung bình | Số lượt AP cao hơn | Theo quy tắc 4/5 lượt | Thời gian |
|---|---|---|---|---|---|
| Random Forest hiện tại | 0,434 | 0,362 | – | Mốc so sánh | 5,3 giây |
| Random Forest tách hai loại lỗi | **0,471** | **0,414** | 4/5 | Đạt | 8,7 giây |
| TabPFN v2 | 0,408 | 0,386 | 3/5 | Không đạt | 6.558 giây |
| Trung bình điểm Random Forest và TabPFN | 0,438 | 0,397 | 4/5 | Đạt, nhưng mức tăng không đáng kể | 6.564 giây |

Điểm của Random Forest là trung bình 5 seed. Thời gian là tổng thời gian học và chấm của một lần chạy, chỉ để tham khảo vì máy có làm việc khác trong lúc chạy TabPFN.

- **TabPFN v2 không tốt hơn** Random Forest hiện tại theo quy tắc: AP cao hơn ở 3 lượt nhưng thấp hơn nhiều ở lượt 3 (0,235 so với 0,421).
- **Trung bình Random Forest và TabPFN đạt quy tắc nhưng mức tăng không đáng kể:** AP chỉ tăng 0,003, trong khi mức chênh dao động 0,064 giữa các lượt (độ lệch chuẩn), và thời gian chạy lâu hơn khoảng 1.200 lần.
- **Tách hai loại lỗi** vẫn có điểm cao nhất, khớp với bước 7. Đây là cùng 5 lượt chia nên không phải là bằng chứng độc lập.

Kết quả chính vẫn là mô hình ở bước 5. Kết quả này chỉ nói về TabPFN v2 trong điều kiện trên, không phải về các phiên bản khác.

### Hạn chế

- **Báo nhầm còn nhiều:** 59 trong 120 dòng cảnh báo của Random Forest trên tập test là sai, nên chưa phù hợp để dùng trong thực tế.
- **Kết quả phụ thuộc phiên chạy:** khi học trên phiên 1 và test trên phiên 2, F1 của Random Forest chỉ còn 0,447.
- F1 trung bình qua 5 lượt chia theo thời gian chỉ 0,362, nên kết quả dao động nhiều theo thời điểm.
- **Dữ liệu ít:** chỉ có một robot, ghi trong một ngày, và tập test chỉ có 98 dòng lỗi.
- **Chỉ phát hiện, chưa dự báo:** mô hình nhận biết lỗi tại thời điểm đang xét, không cảnh báo trước khi lỗi xảy ra.
- **Vai trò của nhiệt độ chưa rõ:** bộ có nhiệt độ cho F1 validation cao hơn (0,684 so với 0,592), nhưng xáo trộn nhóm nhiệt độ lại gần như không làm F1 giảm.

Số liệu đầy đủ nằm trong thư mục `results/`.

## Nguồn dữ liệu

Bộ dữ liệu **UR3 CobotOps**, UCI Machine Learning Repository, giấy phép CC BY 4.0.

> Tyrovolas, M., Aliev, K., Antonelli, D., & Stylios, C. (2024). *UR3 CobotOps* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891

File gốc `data/raw/dataset_02052023.xlsx` được giữ nguyên, code chỉ đọc file này.

## Cài đặt

Cần Python 3.13 trên Windows. Mở PowerShell tại thư mục dự án và chạy:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Cách chạy

```powershell
.\.venv\Scripts\python.exe src\01_lam_sach.py
.\.venv\Scripts\python.exe src\02_bieu_do.py
.\.venv\Scripts\python.exe src\03_dac_trung.py
.\.venv\Scripts\python.exe src\04_huan_luyen.py
.\.venv\Scripts\python.exe src\05_danh_gia.py
.\.venv\Scripts\python.exe src\06_tinh_chinh.py
.\.venv\Scripts\python.exe src\07_tach_loi.py
.\.venv\Scripts\python.exe src\08_giam_bao_nham.py
.\.venv\Scripts\python.exe src\09_duong_cong_hoc.py
```

Muốn vẽ lại hình của bước 5 mà không chấm lại test, thêm `--chi-ve` vào cuối lệnh.

Bước 6 mất khoảng 5–10 phút tùy máy. Muốn chỉ chạy lại phần kiểm tra nhiều seed (khoảng 2 phút) từ các bảng đã lưu, thêm `--do-ben` vào cuối lệnh.

Bước 10 cần môi trường riêng trong `.tabpfn/` (không đưa lên GitHub) và mất gần 2 tiếng trên CPU. Trọng số TabPFN v2 (29 MB) theo giấy phép của Prior Labs. Lệnh có `--tai-mo-hinh` chỉ chạy một lần và cần mạng; lệnh cuối chặn mọi kết nối mạng.

```powershell
py -3.13 -m venv .tabpfn\venv
.\.tabpfn\venv\Scripts\python.exe -m pip install tabpfn==10.5.0 torch==2.16.0 scikit-learn==1.9.0 pandas==2.3.1 numpy==2.2.5
.\.tabpfn\venv\Scripts\python.exe src\10_tabpfn.py --tai-mo-hinh
.\.tabpfn\venv\Scripts\python.exe src\10_tabpfn.py
```

| Bước | File | Kết quả | Trạng thái |
|---|---|---|---|
| 1. Làm sạch dữ liệu | `src/01_lam_sach.py` | `data/processed/du_lieu_sach.csv`, `results/01_tom_tat_lam_sach.csv` | Xong |
| 2. Vẽ biểu đồ | `src/02_bieu_do.py` | `images/02_*.png`, `results/02_so_sanh_cam_bien.csv`, `results/02_tuong_quan.csv` | Xong |
| 3. Tạo đặc trưng | `src/03_dac_trung.py` | `data/processed/dac_trung_co_nhiet_do.csv`, `data/processed/dac_trung_khong_nhiet_do.csv`, `results/03_danh_sach_dac_trung.csv` | Xong |
| 4. Huấn luyện mô hình | `src/04_huan_luyen.py` | `results/04_chia_tap.csv`, `results/04_so_sanh_mo_hinh.csv` | Xong |
| 5. Đánh giá | `src/05_danh_gia.py` | `results/05_*.csv`, `images/05_*.png` | Xong |
| 6. Tinh chỉnh (bổ sung) | `src/06_tinh_chinh.py` | `results/06_*.csv` | Xong |
| 7. Tách hai loại lỗi (bổ sung) | `src/07_tach_loi.py` | `results/07_*.csv` | Xong |
| 8. Giảm báo nhầm (bổ sung) | `src/08_giam_bao_nham.py` | `results/08_*.csv` | Xong |
| 9. Đường cong học (bổ sung) | `src/09_duong_cong_hoc.py` | `results/09_*.csv`, `images/09_duong_cong_hoc.png` | Xong |
| 10. So sánh với TabPFN (bổ sung) | `src/10_tabpfn.py` | `results/10_*.csv` | Xong |

## Hai ứng dụng

Cả hai đều dùng mô hình Random Forest của bước 5, ngưỡng mặc định 0,28 và báo ngay khi điểm lỗi đạt ngưỡng.

### Phát lại tập test

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ứng dụng phát lại tập test theo thời gian: dòng điện và tốc độ các khớp, điểm lỗi, ngưỡng, cảnh báo so với lỗi thật. **Đây là phát lại dữ liệu UR3 công khai, không phải robot đang chạy.**

Mô hình được lưu trong `models/`; mỗi lần khởi động, ứng dụng kiểm tra F1 trên tập test vẫn là 0,560. Nếu chưa có file mô hình hoặc phiên bản scikit-learn khác, ứng dụng tự huấn luyện lại như bước 4. Ở ngưỡng 0,28, phát hết tập test cho 39/51 đợt lỗi bắt được và 8 đợt báo nhầm, giống bước 8. Các ngưỡng khác chỉ để minh họa.

### Kiểm tra robot sau sửa chữa (bản thử nghiệm)

```powershell
.\.venv\Scripts\python.exe -m streamlit run kiem_tra_robot.py
```

> Cảnh báo chỉ gợi ý đoạn cần xem lại, không kết luận robot hỏng. Mô hình mới kiểm tra trên dữ liệu UR3 công khai.

1. Tải file CSV hoặc Excel (.xlsx) có cột như UR3 CobotOps, hoặc bấm **Dùng file mẫu (tập test)**. Nếu thiếu cột, công cụ báo tên các cột còn thiếu.
2. Xem dòng thời gian các đợt cảnh báo, rồi chọn một đợt để xem dòng điện và tốc độ các khớp quanh lúc đó.
3. Tải phiếu kiểm tra PDF: tên file, thời gian, số đợt cảnh báo, bảng các đợt, ô ghi chú và ô ký tên để trống. Phiếu không ghi kết luận đạt hay không đạt.

Nếu file không ghi khoảng 1 giây mỗi dòng, công cụ cảnh báo rằng kết quả không đáng tin.

Mục **Tham khảo: số liệu từng khớp** ở cuối trang có sơ đồ 6 khớp, so độ lớn dòng điện và tốc độ với các dòng bình thường trong tập train (vàng: vượt mốc 95%, đỏ: vượt mốc 99%). Khớp đổi màu không có nghĩa là khớp hỏng: ở file mẫu, tỉ lệ có khớp đổi màu trong các đợt cảnh báo bằng với các dòng không cảnh báo (27%).

Các cột bắt buộc: `Timestamp`, `Current_J0`–`Current_J5`, `Speed_J0`–`Speed_J5`, `Temperature_J0` (hoặc `Temperature_T0`)–`Temperature_J5` và `Tool_current`. Hai cột nhãn `Robot_ProtectiveStop` và `grip_lost` không bắt buộc; nếu có đủ cả hai, công cụ đối chiếu cảnh báo với lỗi thật.

Dữ liệu được làm sạch và tạo đặc trưng như bước 1 và bước 3. File mẫu cho 39/51 đợt lỗi bắt được và 8 đợt báo nhầm, giống bước 8. Nếu công cụ báo chưa có mô hình, hãy mở `app.py` một lần để tạo.

Chế độ **So sánh hai lần chạy** nhận hai file và đặt cạnh nhau thời lượng, số đợt cảnh báo, số đợt mỗi giờ và phân bố dòng điện từng khớp. Công cụ báo rõ nếu hai file khác nhịp ghi hoặc thời lượng chênh quá 20%. Chỉ so sánh được khi hai lần chạy cùng một bài thử, và công cụ không kết luận robot tốt lên hay xấu đi. Hai file mẫu "Lần chạy A" và "Lần chạy B" là nửa đầu và nửa sau của tập test, không phải dữ liệu trước và sau sửa chữa.

Hạn chế của công cụ:

- Chưa kiểm chứng việc so sánh trước và sau sửa chữa, vì chưa có dữ liệu thật của hai lần chạy cùng một bài thử.
- Chưa thử trên robot khác: mô hình chỉ học và kiểm tra trên dữ liệu của một robot UR3.

## Cấu trúc thư mục

```
data/raw/         dữ liệu gốc, không sửa
data/processed/   dữ liệu đã làm sạch
src/              code, mỗi bước một file
images/           biểu đồ
results/          bảng kết quả
models/           mô hình đã lưu cho hai ứng dụng
app.py            ứng dụng phát lại tập test
kiem_tra_robot.py công cụ kiểm tra robot sau sửa chữa (bản thử nghiệm)
```
