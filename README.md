# Learning-to-Rank chọn tài sản so sánh trong định giá bất động sản

Project môn Data Mining – Machine Learning · Nhóm 18

| Thành viên | MSSV |
|---|---|
| Trần Thanh Phương | 20235810 |
| Lê Vũ Nguyên Hoàng | 20235723 |
| Đinh Hữu Nhật Minh | 20235778 |
| Phạm Đức Anh | 20235652 |
| Tăng Nhật Minh | 20235786 |

## Đề tài

Khi cần định giá quyền sử dụng một thửa đất, chuyên viên có thể tham khảo những tài sản tương tự đã có thông tin giá rao bán
hoặc giao dịch. Chuyên viên so sánh vị trí, diện tích, mặt tiền, đường/ngõ và các điều kiện liên quan, rồi điều chỉnh những khác
biệt để ước tính giá trị tài sản cần định giá. Đây là cách tiếp cận theo phương pháp so sánh.

Tài sản cần định giá được gọi là tài sản thẩm định (TSTĐ). Những tài sản được chọn làm căn cứ đối chiếu gọi là tài sản so sánh
(TSSS). Thông tin về các tài sản có thể dùng để so sánh được lưu trong một kho dữ liệu, gọi tắt là kho TSSS.

Ví dụ giả định: cần định giá một thửa đất rộng khoảng 100 m², nằm trong ngõ rộng 4 m. Kho có nhiều tài sản ở các đường,
diện tích và thời điểm khác nhau. Chuyên viên cần tìm những tài sản phù hợp để đối chiếu, cân nhắc đồng thời nhiều yếu tố.
Một tài sản có thể cùng đường nhưng chênh lệch lớn về diện tích; tài sản khác có kích thước gần hơn nhưng ở đường khác.
Vì vậy, sau bước lọc điều kiện cơ bản, vẫn cần lựa chọn và sắp thứ tự ưu tiên giữa nhiều ứng viên.

Đề tài tập trung hỗ trợ bước lựa chọn này. Đầu vào là thông tin của một TSTĐ và kho tài sản có sẵn tại thời điểm thẩm định;
đầu ra là danh sách tối đa 3 TSSS được đề xuất để chuyên viên xem xét. Nhóm đặt bài toán dưới dạng học xếp hạng
(Learning-to-Rank): mô hình học cách ưu tiên các ứng viên từ những ví dụ lựa chọn, dựa trên mức tương đồng về vị trí, kích thước
và mô tả. Việc điều chỉnh giá và đưa ra kết luận định giá thuộc bước nghiệp vụ tiếp theo.

Trong phạm vi môn học, nhóm xây dựng dữ liệu mô phỏng và tạo các ví dụ lựa chọn bằng luật có nhiễu. Nhóm sử dụng LightGBM
LambdaRank, so sánh với cách chọn ngẫu nhiên và các quy tắc đơn giản, chia tập theo thời gian và số báo cáo mô phỏng.
Mục tiêu là thực hành và đánh giá quy trình học máy trong thiết lập mô phỏng; kết quả chưa phản ánh hiệu quả định giá thực tế.

## Mục tiêu và kế hoạch

Vận dụng kiến thức đã học trong môn Data Mining – Machine Learning, kết hợp với việc tìm hiểu thêm về xử lý dữ liệu và học xếp
hạng (Learning-to-Rank), để xây dựng mô hình hỗ trợ lựa chọn tài sản so sánh trong định giá bất động sản.

Thông qua project, nhóm hướng đến việc thực hành một quy trình học máy từ xác định bài toán, khám phá và làm sạch dữ liệu,
xây dựng đặc trưng đến huấn luyện, đánh giá và phân tích kết quả. Mô hình dự kiến sử dụng LightGBM LambdaRank để xếp hạng
các ứng viên và đề xuất tối đa 3 TSSS cho mỗi TSTĐ. Nhóm sẽ so sánh với các phương pháp cơ sở để đánh giá hiệu quả và nhận diện
những hạn chế của cách tiếp cận.

Kế hoạch dự kiến kéo dài **6 tuần**, có thể điều chỉnh trong khoảng **4–8 tuần** theo lịch môn học. Các tuần được tính từ khi
nhóm bắt đầu triển khai; phạm vi ban đầu mô phỏng bối cảnh HCM bằng địa danh giả, với vài trăm TSTĐ và một notebook chạy xuyên suốt quy trình.

| Thời gian | Công việc chính | Kết quả dự kiến |
|---|---|---|
| Tuần 1 | Thống nhất phạm vi, phân công; tìm hiểu Learning-to-Rank; thiết kế bộ sinh dữ liệu mô phỏng, luật tạo nhãn có nhiễu và điều kiện lọc ứng viên. | Mô tả bài toán, thiết kế dữ liệu và kế hoạch thí nghiệm ban đầu. |
| Tuần 2 | Chuẩn bị dữ liệu; khảo sát giá trị thiếu, trùng lặp và phân phối thuộc tính; làm sạch các trường cần dùng, ghép nhãn và chia train/dev/test theo thời gian, nhóm theo báo cáo. | Notebook khám phá dữ liệu, thống kê các tập và kiểm tra nhãn hợp lệ. |
| Tuần 3 | Sinh ứng viên, đo trần sau lọc; xây dựng phương pháp chọn ngẫu nhiên và xếp hạng theo quy tắc trên cùng tập ứng viên; đánh giá trên dev. | Kết quả cơ sở và báo cáo tiến độ tối đa 3 trang, kèm liên kết mã nguồn. |
| Tuần 4 | Xây dựng đặc trưng cặp về vị trí, kích thước và độ giống văn bản; huấn luyện LightGBM LambdaRank với cấu hình ban đầu. | Mô hình đầu tiên và bảng so sánh với các phương pháp cơ sở trên dev. |
| Tuần 5 | Phân tích các trường hợp lựa chọn chưa phù hợp; so sánh có/không có đặc trưng văn bản trên dev; chốt cấu hình và tiêu chí đánh giá trước khi chạy test một lần. | Kết quả test, nhận xét về đóng góp của đặc trưng và hạn chế của mô hình. |
| Tuần 6 | Kiểm tra notebook chạy từ đầu trên train/dev, sử dụng kết quả test đã lưu; hoàn thiện README, báo cáo cuối kì, slide và bản nộp. | Mã nguồn có hướng dẫn chạy, báo cáo và phần trình bày hoàn chỉnh. |

Chỉ số chính là **Hit@3**, bổ sung **NDCG@3**, trần sau lọc và độ phủ ứng viên để giải thích kết quả. Nhóm ghi nhận rõ nguồn
dữ liệu và các hạn chế; kết luận chỉ giới hạn trong thiết lập mô phỏng.

Nếu thời gian chỉ có 4 tuần, nhóm gộp các bước chuẩn bị và khám phá dữ liệu, giữ một cấu hình LambdaRank và ưu tiên hoàn thành
quy trình cùng các mốc so sánh. Nếu có 7–8 tuần, thời gian bổ sung dành cho xử lý phát sinh, phân tích kết quả và luyện trình bày.
Mốc báo cáo tiến độ sẽ được điều chỉnh theo hạn nộp thực tế của giảng viên, sử dụng các kết quả đã hoàn thành tại thời điểm nộp.

## Trạng thái hoàn thiện

**Hoàn thiện thí nghiệm cuối ngày 13/12/2026.** Bộ sinh v1 và luật nhãn giữ nguyên; đã bổ sung ablation bỏ văn bản,
POC + LambdaRank, đánh giá test một lượt, phân tích lỗi và demo đề xuất từ mô hình lưu. Toàn bộ kết quả là **mô phỏng**.
Mô hình học xấp xỉ luật tạo nhãn; không coi con số dưới đây là độ chính xác chọn TSSS hoặc định giá thực tế.

[Đo — `src/final_experiment.py`, 200 TSTĐ test tháng 10/2026]

| Phương án | Hit@3 (%) | NDCG@3 | APE trung vị (%) |
|---|---:|---:|---:|
| Ngẫu nhiên (seed 8) | 1,0 | 0,010 | 22,9 |
| Luật đơn giản | 43,5 | 0,463 | 12,7 |
| Lọc POC + luật đơn giản | 32,3 | 0,359 | 8,8 |
| LambdaRank (7 đặc trưng, bỏ văn bản) | 34,2 | 0,351 | 7,7 |
| Lọc POC + LambdaRank (8 đặc trưng) | 39,7 | 0,438 | 6,7 |
| LambdaRank (8 đặc trưng) | 57,0 | 0,598 | 8,8 |

LambdaRank 8 đặc trưng tìm đúng **342/600** lựa chọn gốc, luật đơn giản **261/600**: tăng **13,5 điểm phần trăm**;
khoảng bootstrap ghép cặp 95% **[10,2; 17,0]** trên kho cố định. Mô hình đạt tiêu chí đặt trước: Hit hơn luật ít nhất 5 điểm,
NDCG không thấp hơn và độ phủ ≥99%. Cả sáu cách có độ phủ đủ ba ứng viên 100% trên test; APE cùng tính trên 200 hồ sơ.
Trần sau POC chỉ 49,2% (295/600 nhãn còn lại). Giá giả định chỉ phục vụ APE, không là đầu vào.

- [Bảng kết quả và protocol](output/results/) có CSV tổng hợp, kết quả từng hồ sơ, top 3, khoảng bootstrap và mã băm.
- [Báo cáo cuối kì PDF](output/pdf/Group18_Baocao.pdf), tối đa 25 trang theo yêu cầu môn học.
- [Slide PDF](output/pdf/Group18_Slide.pdf), 12 slide; [ghi chú và thời lượng](output/results/presentation_notes.json) tổng 10 phút.
- [Bản Word chỉnh sửa](output/docx/Group18_Baocao.docx). Chỉnh Word không tự đồng bộ lại script/PDF.
- Báo cáo tiến độ và notebook 02 được giữ riêng, phản ánh kết quả dev ở thời điểm tiến độ.

## Cấu trúc và cách chạy

```text
src/data.py                  bộ sinh CSV, lọc ứng viên, đặc trưng cặp và nhãn
src/experiment.py            metric, baseline và thí nghiệm dev ban đầu
src/final_experiment.py      đóng băng dev, test một lượt và cache kết quả
src/predict.py               đề xuất tối đa 3 tài sản từ mô hình đã lưu
notebooks/01_*.ipynb         thiết kế dữ liệu và quy trình ban đầu
notebooks/02_*.ipynb         demo chứng minh bảng kết quả tiến độ trên dev
notebooks/03_*.ipynb         thí nghiệm cuối, phân tích và demo đề xuất
scripts/build_final_artifacts.py   dựng báo cáo Word/PDF và slide từ kết quả đã lưu
scripts/package_submission.py     đóng gói theo danh sách cho phép
tests/                      21 kiểm tra tự động
data/gia_lap/               dữ liệu mô phỏng sinh từ code, gitignore
reports/final/              mô hình, protocol, kết quả làm việc, gitignore
output/results/             bản kết quả mô phỏng để công bố cùng mã nguồn
output/pdf/, output/docx/   báo cáo và slide
```

Môi trường đã kiểm chứng: **Python 3.12.16**, LightGBM 4.7.0, scikit-learn 1.9.0, pandas 3.0.5, NumPy 2.5.2.
Từ thư mục gốc repo, với bản clone mới:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m src.data
python -m unittest discover -s tests -v
python -m src.final_experiment --stage dev
python -m src.final_experiment --stage test
python -m src.predict --query-id SIM_TD_00401
```

Chỉ sinh CSV khi chưa có dữ liệu. Bản ZIP đã kèm dữ liệu mô phỏng, mô hình và cache cuối, có thể bỏ bước sinh dữ liệu.
Sau khi có `reports/final/test_complete.json`, lệnh `--stage test` kiểm tra mã băm và **đọc kết quả cũ**, không gọi dự đoán
hoặc đánh giá lại test. Không xoá marker, sửa nguồn đã đóng băng hoặc đổi seed để thử làm đẹp kết quả. Nếu một lượt chạy
bị gián đoạn, code dừng để kiểm tra thay vì tự chạy lại. Các thí nghiệm mới cần tập holdout mới, không chọn cấu hình theo test này.

Hoặc mở **`notebooks/03_hoan_thien_va_danh_gia_cuoi_ki.ipynb`**, chọn kernel `.venv` và **Run All**. Notebook tự sinh CSV
nếu chưa có, dùng cấu hình cố định, đọc cache khi có và in bảng cuối. Đã chạy từ kernel mới; marker và file kết quả test không đổi.
Mọi notebook/code chạy độc lập với dữ liệu doanh nghiệp; không cần mạng sau khi cài thư viện.

Notebook 01 giới thiệu dữ liệu; notebook 02 chạy rõ từng baseline và mô hình, tính lại công thức metric trên 100 hồ sơ dev,
cell cuối có bảng báo cáo tiến độ. Notebook 03 dành cho phần hoàn thiện, không thay số dev cũ bằng số test.

## Các tập dữ liệu và nhãn

| Bảng | Số dòng | Ý nghĩa |
|---|---:|---|
| `tstd.csv` | 700 | Mỗi báo cáo một TSTĐ; có ngày hiệu lực và cột `Tập` |
| `kho.csv` | 5.000 | Kho dùng chung, thuộc 1.667 báo cáo giả |
| `gui.csv` | 2.800 | Mỗi hồ sơ STT 0 là TSTĐ, STT 1–3 là ba TSSS đã chọn mô phỏng |

`gui.SO_BAO_CAO` nối với `tstd["Số báo cáo định giá"]`; mã ở STT 1–3 nối với `kho["Mã kho"]`.
**STT khác nhãn y.** Với một cặp, y=1 nếu ứng viên thuộc ba lựa chọn của hồ sơ, còn lại y=0.
Một nhóm xếp hạng gồm toàn bộ cặp của một TSTĐ; các dòng cùng nhóm nằm liên tiếp khi fit LightGBM.

| Tập | Vai trò | TSTĐ | Thời gian 2026 | Số cặp | Nhãn dương |
|---|---|---:|---|---:|---:|
| Train | Học mô hình | 400 | Tháng 1–7 | 109.487 | 1.200 |
| Dev | Phân tích trước khi mở test | 100 | Tháng 8–9 | 27.546 | 300 |
| Test | Đánh giá cuối | 200 | Tháng 10 | 56.171 | 600 |

Không chia ngẫu nhiên dòng cặp. TSTĐ/báo cáo tách biệt giữa các tập; kho dùng chung nên một mã ứng viên có thể xuất hiện ở
nhiều nhóm/tập. Điều kiện hợp lệ luôn tính theo ngày của từng TSTĐ, không đưa dữ liệu tương lai vào ứng viên.

**Tham số tổng hợp và giả định được phân biệt:**

- Tham khảo phân vị tổng hợp đất ở HCM: diện tích P5/P25/P50/P75/P95 = 41/68,84/100/150/350 m²; mặt tiền theo nhóm diện tích;
  tỷ lệ KC=0 khoảng 53,19%; phân vị KC dương và ngõ theo KC. Mốc đầy đủ trong `src/data.py` và manifest.
- Giả định: diện tích hai đầu 20–600 m²; đuôi mặt tiền/ngõ 0,5×P5 và 1,5×P95; 10 xã giả × 5 đường lấy đều; đất ở, đ/m²;
  ngày chọn đều theo cửa sổ; 16 mô tả tự viết. Không sao chép dòng thật, địa chỉ, toạ độ, liên hệ.
- Giá hoàn toàn giả định: nền 20–65 triệu đ/m² theo xã giả, hệ số KC/ngõ/diện tích và nhiễu log độ lệch chuẩn 0,08, seed 30.
- Seed thuộc tính 18–26; nhãn train/dev/test riêng 27/28/29. Không đổi bộ sinh v1 theo kết quả mô hình.

Luật điểm nền sinh nhãn:

```text
2*cung_duong + cung_nhom_kc + ct_sim
+ 1/(1+dien_tich_lech) + 0.5/(1+mat_tien_lech) + 0.5/(1+ngo_lech)
+ 0.5/(1+kc_lech/100) + 0.25*(1-do_cu_ngay/365)
```

Cộng nhiễu Uniform(-0,5; 0,5), chọn top 3 trong tập ứng viên hợp lệ. Vì nhãn được sinh từ chính các thuộc tính đầu vào,
ML đang học xấp xỉ luật được cài, không phải lựa chọn của chuyên viên thật. Nhãn 0 cũng không chứng minh ứng viên vô dụng.

## Bộ lọc, đặc trưng và mô hình

Ứng viên phải cùng tỉnh/xã/mục đích/đơn vị, ngày hiệu lực trong `[ngày TSTĐ − 365 ngày, ngày TSTĐ]`, khác báo cáo.
Trần sau lọc cơ bản là 100% theo cách tạo nhãn. POC bổ sung cùng nhóm KC=0/dương và ngõ 0,7–1,5× TSTĐ.

8 cột `FEATURES`: cùng đường, cùng nhóm KC, lệch tương đối diện tích/mặt tiền/ngõ (mẫu số là TSTĐ), lệch KC tuyệt đối (m),
số ngày cũ và TF-IDF cosine của mô tả. TF-IDF chỉ fit mô tả TSTĐ train, unigram + bigram.
Mã, số báo cáo, giá và điểm sinh nhãn không đi vào mô hình. API `recommend` không cần nhãn hoặc giá mục tiêu.

LightGBM `objective="lambdarank"` (LambdaMART) học thứ tự trong nhóm; cấu hình cố định 300 cây, lr 0,05, 15 lá,
min_child_samples=20, seed 8, 2 luồng. Không tuning, early stopping hay refit train+dev. Bỏ văn bản dùng cùng cấu hình 7 cột;
POC + LambdaRank dùng cùng mô hình 8 cột, chỉ thay lọc trước top 3. Điểm xếp hạng không là xác suất hoặc đơn giá.

## Cách đọc kết quả và giới hạn

- **Hit@3** = số lựa chọn gốc nằm trong top 3 / (3 × số TSTĐ). Đây là định nghĩa dùng trong project, tương ứng recall@3
  khi mỗi hồ sơ có đúng ba nhãn dương; không phải tỷ lệ hồ sơ có ít nhất một trúng.
- **NDCG@3** dùng nhãn nhị phân và chiết khấu `1/log2(hạng+1)`, trung bình theo hồ sơ. Mốc lý tưởng giữ nguyên ba nhãn gốc
  kể cả sau POC; hồ sơ lọc hết vẫn tính vào mẫu số với điểm 0.
- **Trần** là tỷ lệ nhãn còn lại sau lọc; **độ phủ ≥3** là tỷ lệ hồ sơ có đủ ứng viên. Hai đại lượng khác nhau.
- **APE** tính từ trung bình đơn giá ba TSSS so với đơn giá TSTĐ, lấy trung vị hồ sơ đủ ba đề xuất; chưa điều chỉnh nghiệp vụ.
- Bootstrap 2.000 lần lấy lại hồ sơ ghép cặp trên dự đoán đã lưu (seed 20261213); khoảng có điều kiện theo kho cố định.

Mô hình chính trúng ít nhất một ở 185/200 hồ sơ (92,5%), đủ cả ba ở 25/200 (12,5%). Bỏ văn bản giảm Hit 22,8 điểm phần trăm;
lọc POC trên cùng mô hình giảm 17,3 điểm. POC + mô hình có APE tốt hơn (6,7%) nhưng Hit thấp hơn (39,7%) so với mô hình
đầy đủ (APE 8,8%, Hit 57,0%). Hai chỉ số không luôn cùng chiều, nhất là khi giá và nhãn sinh theo hai luật khác nhau.

Chỉ 16 mô tả, địa bàn lấy đều, giá giả định, kho dùng chung và không mô phỏng biến động thị trường. Chưa có nhãn chuyên viên,
đánh giá trên địa bàn độc lập hoặc điều chỉnh giá. Kết quả chỉ có ý nghĩa trong thiết lập mô phỏng.

21 kiểm tra tự động bao gồm dữ liệu/nhãn, thời gian và cùng báo cáo, metric khi thiếu nhóm/nhãn, nhóm liên tiếp,
TF-IDF không học holdout, chặn mở test mặc định, hash dữ liệu/mô hình/kết quả, cache không dự đoán lại, API không cần giá/nhãn.

## Báo cáo và đóng gói bản nộp

```bash
python -m pip install -r requirements-report.txt
python scripts/build_final_artifacts.py
python scripts/package_submission.py
```

Builder chỉ đọc kết quả đóng băng, không gọi mô hình. Báo cáo dùng mẫu `templates/report_format.docx`: Times New Roman 14,
lề 2,54 cm, khổ Letter, bảng viền đen theo báo cáo tiến độ của nhóm; máy dựng PDF cần có font Times New Roman. Tạo `output/pdf/Group18_Baocao.pdf`, `output/pdf/Group18_Slide.pdf`
và `output/docx/Group18_Baocao.docx`. Bản PDF giao hiện tại được xuất từ Word theo đúng mẫu; sửa Word trực tiếp thì xuất lại PDF từ Word. Bản tiến độ được giữ nguyên.
ZIP `dist/Group18_FinalProject.zip` kèm code, notebook, dữ liệu mô phỏng, mô hình và kết quả đã kiểm tra theo allowlist.
Không đóng gói dữ liệu doanh nghiệp, `AGENTS.md`, `CLAUDE.md`, `tham_khao/`, cache thật, `.env`, `.git/`, `.venv/` hoặc file tạm.
`data/` và `reports/` vẫn gitignore; bản công bố kết quả được chọn tại `output/results/`.

Mã nguồn: [fuongzz/DM-ML-Project](https://github.com/fuongzz/DM-ML-Project).
Kết quả công bố: [output/results](https://github.com/fuongzz/DM-ML-Project/tree/main/output/results).
**Commit/push code và output mới trước khi nộp để liên kết truy cập được.** Chưa tự đẩy GitHub hoặc nộp Assignment.

## Tài liệu phương pháp

- [Burges (2010), From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
- [LightGBM LGBMRanker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html)
- [scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
