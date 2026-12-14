"""Dựng báo cáo Word/PDF và slide PDF từ kết quả đóng băng; không gọi mô hình.

python -m pip install -r requirements-report.txt
python scripts/build_final_artifacts.py
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.pdfgen.canvas import Canvas
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'reports/final'
OUT = ROOT / 'output'
REPO = 'https://github.com/fuongzz/DM-ML-Project'
RESULT_URL = REPO + '/tree/main/output/results'
NAVY = '#17334D'
TEAL = '#177C80'
PALE = '#EDF5F6'
GRAY = '#536471'
ORANGE = '#AF5B27'
TEAM = [('Trần Thanh Phương', '20235810'), ('Lê Vũ Nguyên Hoàng', '20235723'),
        ('Đinh Hữu Nhật Minh', '20235778'), ('Phạm Đức Anh', '20235652'), ('Tăng Nhật Minh', '20235786')]
SHORT = ['Ngẫu nhiên', 'Luật đơn giản', 'POC + luật', 'LambdaRank bỏ văn bản', 'POC + LambdaRank', 'LambdaRank 8 đặc trưng']


def read_csv(name):
    with (FINAL / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def vi(v, digits=1):
    return f'{float(v):,.{digits}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def register_fonts():
    for name, candidates in [
        ('VI', ['/System/Library/Fonts/Supplemental/Arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']),
        ('VIB', ['/System/Library/Fonts/Supplemental/Arial Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'])]:
        path = next((p for p in candidates if Path(p).exists()), None)
        if not path:
            raise RuntimeError('Cần font Arial hoặc DejaVu Sans hỗ trợ tiếng Việt')
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily('VI', normal='VI', bold='VIB', italic='VI', boldItalic='VIB')


def result_table(rows):
    return [['Phương án', 'Hit@3 (%)', 'NDCG@3', 'APE (%)', 'n APE']] + [
        [SHORT[i], vi(r['Hit@3']), vi(r['NDCG@3'], 3), vi(r['APE_trung_vi_%']), r['n_APE']]
        for i, r in enumerate(rows)]


def build_content():
    dev, test = read_csv('dev_results.csv'), read_csv('test_results.csv')
    ci = read_csv('test_paired_ci.csv')
    importance = read_csv('feature_importance_8.csv')
    complete = json.loads((FINAL / 'test_complete.json').read_text())
    if not complete['test_evaluated']:
        raise ValueError('Chưa có kết quả test cuối')
    # Mỗi mục là một trang nội dung. Word và PDF lấy cùng cấu trúc để tránh lệch số liệu.
    pages = []
    def page(title, *items):
        pages.append((title, list(items)))
    def p(t): return ('p', t)
    def h(t): return ('h', t)
    def table(rows, widths=None): return ('table', rows, widths)
    def link(label, url): return ('link', label, url)
    def note(t): return ('note', t)
    page('BÁO CÁO CUỐI KÌ',
         note('Môn Data Mining – Machine Learning'),
         h('Xây dựng mô hình học xếp hạng (Learning-to-Rank) để chọn tài sản so sánh trong định giá bất động sản'),
         p('Nhóm 18'), table([['Thành viên', 'MSSV'], *TEAM], [310, 165]),
         p('Ngày hoàn thiện: 13/12/2026'),
         p('Phạm vi thực hiện: dữ liệu mô phỏng, 700 tài sản thẩm định và kho 5.000 tài sản. Nhóm thực hành toàn bộ quy trình từ chuẩn bị dữ liệu, xây dựng đặc trưng đến huấn luyện, đánh giá và demo đề xuất.'),
         note('Thay đổi so với đăng ký: thay dữ liệu và lựa chọn thực tế của chuyên viên bằng dữ liệu sinh mới và luật tạo nhãn có nhiễu. Báo cáo nêu rõ thay đổi này; không mặc định đây là sự phê duyệt của giảng viên.'),
         link('Mã nguồn của nhóm', REPO), link('Kết quả thực nghiệm và dữ liệu đầu ra', RESULT_URL))
    page('1. Tổng quan bài toán và kết quả chính',
         h('Bài toán bắt đầu từ một nhu cầu nghiệp vụ'),
         p('Khi định giá quyền sử dụng một thửa đất, chuyên viên cần tìm những tài sản tương tự đã có thông tin giá rao bán hoặc giao dịch để đối chiếu. Thửa đất cần định giá gọi là tài sản thẩm định (TSTĐ); tài sản được chọn làm căn cứ so sánh gọi là tài sản so sánh (TSSS). Kho là tập thông tin tài sản có thể được lựa chọn tại thời điểm làm hồ sơ.'),
         p('Ví dụ: cần định giá đất 100 m², mặt tiền 5 m, nằm trong ngõ 4 m. Một tài sản cùng đường có thể lớn gấp đôi; tài sản khác đường có kích thước gần hơn nhưng dữ liệu đã cũ. Chọn được tài sản thích hợp đòi hỏi cân nhắc đồng thời nhiều thuộc tính.'),
         h('Đầu vào, đầu ra và vai trò của mô hình'),
         table([['Thành phần', 'Ý nghĩa'], ['Đầu vào', 'Một TSTĐ và kho tài sản được biết tại thời điểm thẩm định.'], ['Đầu ra', 'Danh sách tối đa 3 ứng viên, sắp từ ưu tiên cao đến thấp.'], ['Nhãn học', 'Ba lựa chọn mô phỏng cho mỗi hồ sơ; ứng viên được chọn có y=1, còn lại y=0.'], ['Vai trò chuyên viên', 'Xem xét đề xuất, điều chỉnh khác biệt và đưa ra kết luận định giá.']], [110, 365]),
         p('Nhóm đặt bài toán dưới dạng Learning-to-Rank, tức học cách sắp thứ tự ứng viên trong từng hồ sơ. Mô hình chính là LightGBM với objective="lambdarank". Giá của TSTĐ không được đưa vào mô hình; việc ước tính giá thô chỉ là phép kiểm tra bổ sung.'),
         h('Kết quả cuối trong thiết lập mô phỏng'),
         p(f'Trên 200 hồ sơ test, LambdaRank 8 đặc trưng đạt Hit@3 {vi(test[-1]["Hit@3"])}% và NDCG@3 {vi(test[-1]["NDCG@3"],3)}; luật đơn giản đạt Hit@3 {vi(test[1]["Hit@3"])}%. Chênh lệch {vi(ci[0]["chenh_lech_A_tru_B"])} điểm phần trăm vượt tiêu chí đã chốt là ít nhất 5 điểm.'),
         note('Kết quả chứng minh khả năng tái lập pipeline và học luật trong bộ mô phỏng. Chưa có cơ sở suy ra chất lượng chọn TSSS hay độ chính xác định giá trên thị trường thật.'))
    page('2. Các bảng dữ liệu và cách ghép nhãn',
         p('Bộ dữ liệu gồm ba bảng CSV sinh mới hoàn toàn. Mã SIM_TD, SIM_KHO, SIM_BC và địa danh XA_01…XA_10 đều là mã giả. Một hồ sơ được nhận diện bằng số báo cáo; không dùng số này để tính điểm xếp hạng.'),
         table([['Bảng', 'Quy mô', 'Mỗi dòng biểu diễn'], ['tstd.csv', '700 dòng', 'Một tài sản cần định giá; 700 số báo cáo khác nhau.'], ['kho.csv', '5.000 dòng', 'Một ứng viên trong kho dùng chung; thuộc 1.667 báo cáo kho.'], ['gui.csv', '2.800 dòng', 'Một thành phần hồ sơ: STT 0 là TSTĐ, STT 1–3 là ba TSSS được chọn.']], [85, 75, 315]),
         h('Trường thông tin dùng trong project'),
         table([['Nhóm trường', 'Các thuộc tính'], ['Khoá và thời gian', 'Mã kho, Số báo cáo định giá, Thời điểm hiệu lực; Tập chỉ có ở tstd.'], ['Địa bàn, điều kiện', 'Tỉnh/thành, xã/phường, đường, mục đích sử dụng đất, loại đơn giá.'], ['Kích thước, tiếp cận', 'Diện tích (m²), mặt tiền (m), khoảng cách đến đường chính (KC, m), độ rộng đường/ngõ tiếp cận (m).'], ['Mô tả và giá', 'Chi tiết là văn bản; đơn giá giả định (đ/m²) chỉ dùng tính APE.']], [120, 355]),
         h('Từ bảng hồ sơ thành bảng học máy'),
         p('gui.SO_BAO_CAO ghép với số báo cáo của TSTĐ. Với STT 1–3, gui.MA_KHO ghép với mã ứng viên trong kho. STT là vai trò/vị trí trong bảng hồ sơ, không phải nhãn y và không được hiểu thành mức liên quan 1, 2, 3.'),
         p('Với mỗi TSTĐ, hệ thống lọc kho rồi ghép thành các cặp TSTĐ–ứng viên. Nếu mã ứng viên thuộc ba lựa chọn trong gui của hồ sơ đó thì y=1; các cặp còn lại có y=0. Một nhóm xếp hạng (query group) gồm toàn bộ cặp có chung TSTĐ.'),
         note('Ví dụ mô phỏng: SIM_BC_TD_00510 là một hồ sơ; SIM_KHO_04227 là một ứng viên được chọn của hồ sơ đó. Cùng một tài sản kho có thể xuất hiện trong nhiều nhóm khác nhau.'))
    page('3. Thiết kế bộ sinh dữ liệu mô phỏng',
         h('Phân biệt thống kê tham khảo với giả định'),
         p('Nhóm tham khảo các thống kê tổng hợp về đất ở HCM để tạo thuộc tính có phân phối gần bối cảnh bài toán. Bộ sinh chỉ chứa các mốc tổng hợp cố định; không đọc hoặc chép dòng dữ liệu doanh nghiệp. Mô hình phụ thuộc các giả định mô phỏng nêu dưới đây.'),
         table([['Thành phần', 'Thống kê tổng hợp tham khảo', 'Giả định của bộ sinh'], ['Diện tích', 'P5=41; P25=68,84; P50=100; P75=150; P95=350 m².', 'Nội suy theo phân vị, hai đầu 20 và 600 m².'], ['Mặt tiền', 'Phân vị theo 5 nhóm diện tích; trung vị 4 / 5 / 5 / 9 / 16,4 m.', 'Đuôi dưới 0,5×P5, đuôi trên 1,5×P95.'], ['KC và ngõ', 'KC=0 khoảng 53,19%; KC dương trung vị 150 m. Ngõ trung vị 8 m (KC=0) hoặc 4,5 m (KC>0).', 'Ngõ tại KC=0 được hiểu là độ rộng tiếp cận, không khẳng định nằm trong ngõ.'], ['Địa bàn, văn bản', 'Không dùng tên địa chỉ hoặc mô tả của dòng thật.', '10 xã × 5 đường; lấy đều; 8 câu bối cảnh × 2 câu vị trí = 16 mô tả.']], [73, 220, 182]),
         h('Luật tạo nhãn v1'),
         p('Điểm nền = 2×cùng đường + cùng nhóm KC + cosine văn bản + 1/(1+Δ diện tích) + 0,5/(1+Δ mặt tiền) + 0,5/(1+Δ ngõ) + 0,5/(1+Δ KC/100) + 0,25×(1−số ngày cũ/365). Các Δ kích thước là chênh lệch tương đối so với TSTĐ.'),
         p('Cộng nhiễu đều trong [−0,5; 0,5] rồi chọn ba ứng viên có điểm cao nhất trong tập hợp lệ. Nhiễu làm lựa chọn không hoàn toàn xác định theo điểm nền. Cùng đường được ưu tiên nhưng không là điều kiện bắt buộc.'),
         p('Seed thuộc tính 18–26; nhãn train/dev/test lần lượt 27/28/29. Giá có seed 30: mức nền giả định 20–65 triệu đ/m² theo xã, nhân hệ số KC/ngõ/diện tích và nhiễu log có độ lệch chuẩn 0,08. Giá và điểm sinh nhãn không đi vào FEATURES.'),
         note('P95=350 m² nghĩa là khoảng 95% tài sản trong mẫu tham khảo có diện tích không vượt 350 m². Phân vị mẫu sinh có thể lệch do lấy mẫu ngẫu nhiên. Bộ sinh/nhãn v1 được giữ nguyên xuyên suốt thí nghiệm.'))
    page('4. Chia tập, lọc ứng viên và chống rò rỉ',
         p('Train dùng để mô hình học; dev dùng phân tích phương pháp trước khi mở test; test là phép đo cuối trên thời gian muộn hơn. Một hồ sơ luôn nằm trọn trong một tập. Không trộn ngẫu nhiên từng dòng cặp vì sẽ làm cùng hồ sơ xuất hiện cả lúc học và lúc đánh giá.'),
         table([['Tập', 'Thời gian 2026', 'TSTĐ', 'Số cặp', 'Nhãn 1'], ['Train', 'Tháng 1–7', '400', '109.487', '1.200'], ['Dev', 'Tháng 8–9', '100', '27.546', '300'], ['Test', 'Tháng 10', '200', '56.171', '600']], [65, 120, 65, 115, 110]),
         h('Điều kiện ứng viên hợp lệ'),
         p('Cùng tỉnh, xã, mục đích sử dụng đất và đơn vị so sánh; ngày hiệu lực trong đoạn từ ngày TSTĐ trừ 365 ngày đến ngày TSTĐ (gồm hai đầu); khác số báo cáo TSTĐ. Điều kiện thời gian loại tài sản tương lai; điều kiện khác báo cáo tránh dùng tài sản chỉ được nhập kèm chính hồ sơ đang làm.'),
         p('Kho 5.000 tài sản được dùng chung cho cả ba tập. Vì vậy có thể gặp cùng mã ứng viên ở các tập, nhưng không lặp TSTĐ/báo cáo; mỗi lần xét vẫn dùng ngày của TSTĐ để xác định khả năng có mặt trong kho. Thiết kế này mô phỏng sử dụng kho hiện hữu, không đo khả năng chuyển sang địa bàn/kho hoàn toàn mới.'),
         h('Các biện pháp kiểm soát'),
         p('TF-IDF chỉ học từ mô tả TSTĐ train. Chỉ 8 cột FEATURES đi vào mô hình; loại giá TSTĐ, mã tài sản, số báo cáo và điểm sinh nhãn. Mỗi nhóm có đúng 3 nhãn dương, không thiếu thuộc tính, không có nhãn tương lai hoặc cùng báo cáo. Có 21 kiểm tra tự động về dữ liệu, metric, cache và inference.'),
         h('Đóng băng trước khi đánh giá cuối'),
         p('Ngày 13/12/2026 lúc 22:07:23 (giờ Việt Nam), nhóm lưu cấu hình, tiêu chí, mã băm dữ liệu/code/mô hình tại final_protocol.json. Test hoàn thành một lượt lúc 22:08:06. Các lần chạy sau kiểm tra mã băm rồi đọc CSV đã lưu, không dự đoán lại test. Nếu lượt chạy bị gián đoạn, pipeline dừng để kiểm tra.'),
         note('Nhãn được sinh trong tập ứng viên cơ bản nên trần cơ bản là 100% theo thiết kế. Đây không phải bằng chứng bộ lọc có trần 100% trên dữ liệu thực tế.'))
    page('5. Biểu diễn cặp TSTĐ–ứng viên bằng 8 đặc trưng',
         p('Đặc trưng là những con số mô tả một cặp tài sản để mô hình xử lý. Cùng một ứng viên có thể có giá trị đặc trưng khác nhau khi so với hai TSTĐ khác nhau. Gọi q là TSTĐ, c là ứng viên; KC là khoảng cách tới đường chính.'),
         table([['Cột', 'Công thức / ý nghĩa', 'Đơn vị'], ['cung_duong', '1 nếu đường c = đường q, ngược lại 0.', '0 hoặc 1'], ['cung_nhom_kc', '1 nếu cả hai KC=0 hoặc cả hai KC>0.', '0 hoặc 1'], ['dien_tich_lech', '|diện tích c − diện tích q| / diện tích q.', 'Tỷ lệ'], ['mat_tien_lech', '|mặt tiền c − mặt tiền q| / mặt tiền q.', 'Tỷ lệ'], ['ngo_lech', '|độ rộng c − độ rộng q| / độ rộng q.', 'Tỷ lệ'], ['kc_lech', '|KC c − KC q|.', 'Mét'], ['do_cu_ngay', 'Ngày q − ngày c; sau bước lọc thuộc 0–365.', 'Ngày'], ['ct_sim', 'Cosine giữa vector TF-IDF của hai mô tả.', 'Xấp xỉ 0–1']], [115, 300, 60]),
         p('Ví dụ q có diện tích 100 m², c có diện tích 120 m²: dien_tich_lech = |120−100|/100 = 0,2 (20%). Chênh lệch dùng q ở mẫu số, vì vậy không đối xứng nếu đổi vai trò hai tài sản. Các trường ở mẫu số phải dương.'),
         h('TF-IDF và cosine văn bản'),
         p('TF-IDF chuyển mô tả thành vector trọng số từ/cụm hai từ: từ xuất hiện nhiều trong một mô tả nhưng ít phổ biến toàn tập thường có trọng số cao hơn. Cosine đo độ cùng hướng của hai vector: mô tả trùng thường gần 1, ít từ chung thường gần 0. Đây là độ giống từ vựng, không bảo đảm hiểu đồng nghĩa.'),
         link('Tài liệu TF-IDF của scikit-learn', 'https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html'),
         p('Bảng cặp còn chứa y, mã hồ sơ, mã kho và giá để ghép/đánh giá. Giá là metadata, tức thông tin phụ trợ, được giữ bên ngoài ma trận đầu vào. Thí nghiệm bỏ văn bản sử dụng đúng 7 cột còn lại, không thay các thuộc tính khác.'),
         note('Văn bản mô phỏng chỉ có 16 mẫu; độ hữu ích của ct_sim trong thí nghiệm chịu ảnh hưởng trực tiếp của giới hạn này và luật tạo nhãn.'))
    page('6. Phương pháp học xếp hạng và các mốc so sánh',
         h('LightGBM LambdaRank học gì?'),
         p('Mỗi hồ sơ là một nhóm ứng viên. Mô hình trả điểm ưu tiên cho từng cặp, rồi sắp giảm dần trong nhóm. Khi học, các cặp ứng viên liên quan/không liên quan trong cùng nhóm định hướng việc cập nhật mô hình để đưa nhãn 1 lên đầu, có xét tác động đến chất lượng xếp hạng.'),
         p('LightGBM cộng dần nhiều cây quyết định; cây sau sửa phần sai của tổng cây trước. Objective lambdarank triển khai cách học LambdaMART: kết hợp tín hiệu LambdaRank với cây boosting. Điểm mô hình là điểm xếp thứ tự, không là xác suất được chuyên viên chọn và không là đơn giá.'),
         link('Burges (2010), From RankNet to LambdaRank to LambdaMART', 'https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/'),
         p('Dòng cùng số báo cáo phải nằm liên tiếp khi fit. group=[n1,n2,…] cho biết số ứng viên mỗi hồ sơ và tổng group phải bằng số dòng. Nhóm giữ nguyên 400 hồ sơ train; không huấn luyện lại trên train+dev sau khi xem dev.'),
         link('Tài liệu LGBMRanker và tham số group', 'https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html'),
         table([['Cấu hình chung', 'Giá trị cố định'], ['Số cây / learning rate', '300 / 0,05'], ['num_leaves / min_child_samples', '15 / 20'], ['Seed / số luồng', '8 / 2; deterministic=True, force_col_wise=True'], ['Tinh chỉnh', 'Không tìm kiếm tham số, không early stopping.']], [230, 245]),
         table([['Phương án', 'Cách xếp hạng'], ['Ngẫu nhiên', 'Điểm ngẫu nhiên, seed 8; mốc tham chiếu thấp.'], ['Luật đơn giản', 'Ưu tiên cùng đường → cosine văn bản cao → mới hơn.'], ['POC + luật', 'Lọc cùng nhóm KC và ngõ trong 0,7–1,5× TSTĐ rồi dùng luật.'], ['LambdaRank bỏ văn bản', 'Huấn luyện riêng trên 7 đặc trưng, cấu hình giữ nguyên.'], ['POC + LambdaRank', 'Cùng mô hình 8 đặc trưng; chỉ lọc POC trước khi lấy top 3.'], ['LambdaRank 8 đặc trưng', 'Mô hình chính đã chọn trước đánh giá test.']], [155, 320]),
         note('POC là bộ lọc minh hoạ hai điều kiện cứng, không phải toàn bộ hệ thống nghiệp vụ doanh nghiệp.'))
    page('7. Chỉ số đánh giá và thiết kế thí nghiệm',
         h('Hit@3: thu hồi bao nhiêu lựa chọn gốc?'),
         p('Hit@3 = tổng số nhãn 1 nằm trong top 3 / (3 × số hồ sơ) × 100%. Ví dụ có 200 hồ sơ, mô hình tìm đúng 342 tài sản trong 600 lựa chọn gốc thì Hit@3=57,0%. Trong project, tên Hit@3 được dùng theo định nghĩa này; về ý nghĩa đây là recall@3 với đúng ba nhãn dương mỗi hồ sơ.'),
         h('NDCG@3: có đưa đáp án lên trước không?'),
         p('Với nhãn nhị phân y1,y2,y3 ở ba hạng đầu: DCG@3 = y1/log2(2) + y2/log2(3) + y3/log2(4). NDCG@3 = DCG@3 / (1 + 1/log2(3) + 1/log2(4)), sau đó lấy trung bình hồ sơ. Nhãn ở hạng đầu được trọng số lớn hơn. Dãy [1,0,1] có NDCG khoảng 0,704.'),
         p('Mốc lý tưởng luôn là ba nhãn gốc, kể cả khi POC làm mất nhãn. Hồ sơ bị lọc hết vẫn tính vào mẫu số và nhận Hit/NDCG bằng 0. Không chuẩn hoá lại để làm bộ lọc trông tốt hơn.'),
         table([['Chỉ số bổ sung', 'Ý nghĩa'], ['Ít nhất 1 trúng / đủ 3', 'Tỷ lệ hồ sơ có ≥1 / đúng cả 3 lựa chọn gốc.'], ['Trần sau lọc', 'Số nhãn gốc còn trong ứng viên / (3×N); mức Hit tối đa còn khả thi.'], ['Độ phủ ≥3', 'Tỷ lệ hồ sơ có ít nhất ba ứng viên sau lọc.'], ['APE trung vị', 'Mỗi hồ sơ: |trung bình đơn giá 3 TSSS − đơn giá TSTĐ| / đơn giá TSTĐ ×100%; lấy trung vị. Chỉ tính hồ sơ đủ 3 đề xuất.']], [115, 360]),
         h('Câu hỏi và tiêu chí đặt trước'),
         p('Mô hình 8 đặc trưng có hơn luật đơn giản không? Văn bản đóng góp gì? POC làm thay đổi trần/độ phủ thế nào? Tiêu chí mô tả của mô hình chính: Hit@3 hơn luật ít nhất 5 điểm phần trăm, NDCG không thấp hơn, độ phủ ≥99%. Không chọn mô hình theo kết quả test.'),
         p('Ước lượng độ bất định bằng bootstrap ghép cặp: lấy lại 200 hồ sơ có hoàn lại 2.000 lần, so chênh lệch hai phương án trên cùng hồ sơ, dùng phân vị 2,5% và 97,5%. Tính từ dự đoán đã lưu, không chạy lại mô hình; seed 20261213.'),
         note('Kho và luật sinh được giữ cố định. Khoảng bootstrap chỉ mô tả biến động theo hồ sơ trong thiết lập này; không bao quát thay đổi thị trường, bộ sinh hay một kho độc lập. APE chưa có bước điều chỉnh nghiệp vụ.'))
    page('8. Kết quả trên tập dev và đóng góp đặc trưng',
         p('Dev gồm 100 hồ sơ tháng 8–9/2026, 27.546 cặp, 300 nhãn dương. Bốn phương án ban đầu được báo cáo ở lần tiến độ; hai so sánh thành phần được bổ sung trước khi đóng băng lần đánh giá cuối. Cấu hình LambdaRank không thay đổi.'),
         table(result_table(dev), [185, 72, 75, 73, 70]),
         note('Bảng 1. Kết quả dev đo bằng src/final_experiment.py. APE là trung vị, đơn vị %. POC + luật và POC + LambdaRank chỉ tính APE trên 99 hồ sơ đủ ba ứng viên; các cách khác 100.'),
         p('LambdaRank 8 đặc trưng đạt 57,7% Hit@3; bỏ văn bản còn 30,3%. Điều này phù hợp giả thuyết vì cosine văn bản xuất hiện trực tiếp trong luật tạo nhãn. Bộ lọc POC làm trần giảm còn 46,3%, độ phủ đủ ba ứng viên 99%; dùng cùng mô hình sau lọc đạt 38,3% Hit@3.'),
         h('Mô hình sử dụng các đặc trưng như thế nào?'),
         table([['Đặc trưng', 'Tỷ trọng gain (%)']] + [[r['dac_trung'], vi(r['gain_%'])] for r in importance[:5]], [300, 175]),
         p('Bảng trên liệt kê 5 cột có gain cao nhất; ba cột còn lại được cung cấp trong CSV. Gain là tổng mức cải thiện hàm mục tiêu tại các lần chia nhánh dùng đặc trưng. Cùng đường chiếm 62,2%, văn bản 11,2%, cùng nhóm KC 10,3%. Đây là thống kê bên trong mô hình, không phải xác suất quan trọng hay tác động nhân quả. Đặc trưng tương quan có thể thay thế nhau.'),
         note('Để kiểm tra đóng góp, ablation (thí nghiệm bỏ thành phần) đáng chú ý hơn việc chỉ đọc gain. Kết quả này vẫn bị chi phối bởi trọng số cùng đường và văn bản được cài vào bộ sinh nhãn.'))
    page('9. Kết quả đánh giá cuối trên tập test',
         p('Test gồm 200 hồ sơ tháng 10/2026, 56.171 cặp, 600 lựa chọn gốc. Các phương án dùng cùng bộ dữ liệu/nhãn và cùng quy tắc metric. Mọi kết quả dưới đây đọc từ lượt đánh giá đã lưu ngày 13/12/2026.'),
         table(result_table(test), [185, 72, 75, 73, 70]),
         note('Bảng 2. Kết quả test. Cả sáu phương án có độ phủ ≥3 ứng viên là 100%, nên APE của mỗi cách được tính trên cùng 200 hồ sơ. Đơn giá dùng cho APE hoàn toàn giả định.'),
         h('Mô hình chính so với luật đơn giản'),
         p('LambdaRank tìm đúng 342/600 lựa chọn, luật đơn giản tìm đúng 261/600. Chênh lệch Hit@3 là +13,5 điểm phần trăm; khoảng bootstrap 95% là [10,2; 17,0]. NDCG tăng từ 0,463 lên 0,598, chênh +0,135 với khoảng [0,101; 0,168].'),
         table([['Chỉ số theo hồ sơ', 'Luật đơn giản', 'LambdaRank 8'], ['Ít nhất 1 trúng', '169/200 (84,5%)', '185/200 (92,5%)'], ['Đúng cả 3', '10/200 (5,0%)', '25/200 (12,5%)'], ['Trần cơ bản', '100,0%', '100,0%'], ['Độ phủ ≥3 ứng viên', '100,0%', '100,0%']], [205, 135, 135]),
         h('Đối chiếu tiêu chí đã chốt'),
         p('Cả ba tiêu chí đều đạt: tăng Hit@3 ít nhất 5 điểm phần trăm (thực tế +13,5), NDCG không thấp hơn (0,598 so với 0,463), độ phủ ≥99% (thực tế 100%). Đây là tiêu chí kiểm tra trong project, không phải ngưỡng chấp nhận cho triển khai thực tế.'),
         note('Kết quả test không được dùng để sửa seed, bộ sinh, luật nhãn hoặc tham số mô hình. Số thập phân đầy đủ, top 3 theo hồ sơ và dấu vết protocol được cung cấp cùng mã nguồn.'))
    page('10. Phân tích văn bản, bộ lọc và sai số giá',
         h('Văn bản góp phần khớp luật nhãn mô phỏng'),
         p('Trên test, mô hình đủ 8 cột đạt 57,0% Hit@3; bỏ ct_sim còn 34,2%. Chênh lệch +22,8 điểm phần trăm, khoảng bootstrap 95% [17,7; 28,0]. NDCG tương ứng 0,598 và 0,351. Đây là tác động của việc bỏ cột trong cấu hình đã cố định, không chứng minh hiệu quả với mô tả thực tế đa dạng hơn.'),
         h('Bộ lọc POC mất nhãn trước khi xếp hạng'),
         p('POC chỉ giữ 295/600 lựa chọn gốc, khiến trần Hit@3 còn 49,2%. Dùng cùng mô hình 8 cột, kết quả giảm từ 57,0% xuống 39,7%; chênh lệch 17,3 điểm phần trăm với khoảng [13,2; 21,5]. Độ phủ vẫn 100% cho thấy đủ số lượng ứng viên không có nghĩa còn giữ được đáp án.'),
         table([['So sánh test', 'Δ Hit (điểm %)', 'Khoảng bootstrap 95%'], ['8 cột − luật đơn giản', '+13,5', '[10,2; 17,0]'], ['8 cột − bỏ văn bản', '+22,8', '[17,7; 28,0]'], ['8 cột − POC + cùng mô hình', '+17,3', '[13,2; 21,5]']], [235, 100, 140]),
         h('Hit@3 và APE trả lời hai câu hỏi khác nhau'),
         p('POC + LambdaRank có APE trung vị thấp nhất (6,7%) nhưng Hit@3 thấp hơn mô hình đầy đủ (39,7% so với 57,0%). Mô hình đầy đủ có APE 8,8%, luật đơn giản 12,7%. Vì vậy, khớp danh sách lựa chọn và gần về đơn giá không luôn cùng chiều.'),
         p('Nhãn được sinh từ độ giống các thuộc tính cộng nhiễu; giá lại sinh từ xã, KC, ngõ, diện tích và nhiễu riêng. Lọc cùng nhóm KC/ngõ có thể giúp giá gần nhau, dù loại mất lựa chọn theo luật nhãn. APE này chưa có điều chỉnh chênh lệch, chưa xem độ tin cậy nguồn giá và không là sai số định giá chuyên nghiệp.'),
         note('Bộ lọc cứng có thể phù hợp một yêu cầu nghiệp vụ; thí nghiệm chỉ chỉ ra chi phí mất nhãn trong bộ mô phỏng đã định, không đề nghị bỏ điều kiện pháp lý hoặc nghiệp vụ bắt buộc.'))
    cases = read_csv('case_studies.csv')
    case_rows = [['Hồ sơ mô phỏng', 'Nhãn top 3', 'APE giá thô (%)']]
    for report in dict.fromkeys(r['so_bc'] for r in cases):
        sub = [r for r in cases if r['so_bc'] == report]
        target = float(sub[0]['gia_tstd'])
        ape = abs(sum(float(r['gia_ung_vien']) for r in sub)/3-target)/target*100
        case_rows.append([report, ', '.join(r['y'] for r in sub), vi(ape)])
    page('11. Phân tích hồ sơ và demo sử dụng',
         p('Nhóm kiểm tra hai hồ sơ có Hit@3 thấp nhất và hai hồ sơ có Hit@3 cao nhất của mô hình chính; nếu bằng nhau thì lấy theo mã báo cáo. Đây là quy tắc lấy ví dụ sau đánh giá để giải thích, không phải tập dùng chọn tham số.'),
         table(case_rows, [220, 110, 145]),
         p('Ở SIM_BC_TD_00510, cả ba tài sản đều trúng nhãn, nhưng APE vẫn khoảng 42,2%. Đơn giá TSTĐ giả định là 74,49 triệu đ/m², ba TSSS khoảng 99,28; 124,42; 94,14 triệu đ/m². Trúng nhãn lựa chọn không bảo đảm giá trung bình gần giá TSTĐ.'),
         p('Ở SIM_BC_TD_00521, cả ba ứng viên được đề xuất đều có nhãn gốc bằng 0 dù đều cùng đường và cùng nhóm KC. Nhãn có nhiễu và việc mô hình xấp xỉ tổng điểm có thể làm các ứng viên gần nhau đổi thứ tự. Không coi mọi nhãn 0 là tài sản vô dụng trong nghiệp vụ thật.'),
         h('Demo đề xuất cho một hồ sơ dev'),
         p('Lệnh python -m src.predict --query-id SIM_TD_00401 nạp mô hình và bộ TF-IDF đã lưu, lọc kho theo ngày/địa bàn rồi trả tối đa ba tài sản. Hàm recommend không cần biết giá TSTĐ, lựa chọn gốc hay tên tập. Nếu không có ứng viên thì trả bảng rỗng có cấu trúc, không tự nới điều kiện.'),
         table([['Hạng', 'Mã ứng viên mô phỏng', 'Diện tích (m²)', 'Điểm xếp hạng'], ['1', 'SIM_KHO_01332', '84,96', '2,393'], ['2', 'SIM_KHO_02509', '50,25', '2,216'], ['3', 'SIM_KHO_04667', '24,57', '1,913']], [45, 220, 110, 100]),
         note('Các giá trị trong bảng demo lấy từ hồ sơ dev, không mở thêm lượt test. Điểm có thể âm hoặc lớn hơn 1; chỉ dùng sắp thứ tự trong một nhóm. Mã, giá và ví dụ trong trang này đều là mô phỏng.'))
    page('12. Kết luận, giới hạn và hướng phát triển',
         h('Những phần đã hoàn thành'),
         p('Project có bộ sinh độc lập, kiểm tra dữ liệu và nhãn, chia tập thời gian/báo cáo, lọc ứng viên, 8 đặc trưng cặp, các mốc so sánh, LambdaRank, ablation và đánh giá cuối đóng băng. Notebook và giao diện dòng lệnh cho phép học lại quy trình, xem bảng kết quả và thử đề xuất tài sản mà không cần dữ liệu doanh nghiệp.'),
         p('Trong thiết lập này, mô hình chính vượt luật đơn giản và đạt tiêu chí đặt trước. Phần Data Mining thể hiện ở khảo sát thống kê tổng hợp, thiết kế biểu diễn cặp và khai thác mô tả văn bản; phần Machine Learning thể hiện ở học xếp hạng theo nhóm, đối chứng, đánh giá ngoài thời gian train và phân tích sai số.'),
         h('Các giới hạn ảnh hưởng đến kết luận'),
         table([['Giới hạn', 'Hệ quả'], ['Nhãn do luật tự tạo', 'Mô hình học xấp xỉ quy tắc được cài sẵn; không học lựa chọn chuyên viên thật.'], ['Chỉ 16 mô tả và địa bàn giả lấy đều', 'TF-IDF và độ khó xếp hạng đơn giản hơn dữ liệu thực tế.'], ['Dùng chung kho, không mô phỏng biến động thị trường', 'Khoảng bootstrap có điều kiện theo kho; không đo chuyển vùng hoặc thay đổi phân phối.'], ['Giá và quan hệ giữa thuộc tính tự giả định', 'APE chỉ minh hoạ; không thay thế đánh giá nghiệp vụ hoặc điều chỉnh giá.'], ['Một cấu hình, quy mô nhỏ', 'Chưa tối ưu hiệu năng hoặc chứng minh khả năng mở rộng.']], [180, 295]),
         h('Các bước phát triển sau phạm vi môn học'),
         p('Nếu có quyền sử dụng dữ liệu phù hợp, thu thập lựa chọn chuyên viên và lưu thời điểm tài sản thật sự có sẵn; kiểm định nhãn theo hồ sơ. Tiếp theo, đánh giá trên kho/địa bàn độc lập và nhiều mốc thời gian, mở rộng mô tả, so với các cấu hình hoặc mô hình khác trên dev và đo bất định theo các cụm phù hợp.'),
         p('Khi làm sản phẩm, cần chuyên viên đánh giá mức phù hợp của top 3, điều kiện pháp lý, độ tin cậy thông tin và mức điều chỉnh giá. Quyền phê duyệt cuối vẫn thuộc người thực hiện định giá.'),
         note('Không dùng kết quả môn học để tuyên bố mô hình sẵn sàng triển khai hoặc có độ chính xác định giá thực tế.'))
    page('13. Mã nguồn, tái lập và tài liệu tham khảo',
         link('Mã nguồn: fuongzz/DM-ML-Project', REPO),
         link('Kết quả: output/results trên GitHub', RESULT_URL),
         p('Thư mục output/results chứa bảng dev/test, chênh lệch bootstrap, chi tiết theo hồ sơ, top 3, ví dụ và protocol có mã băm. Các tệp được tạo trong bản nộp; để liên kết trên GitHub truy cập được, nhóm cần commit/push cùng phiên bản code và kết quả này trước khi nộp.'),
         h('Chạy từ thư mục gốc repo'),
         table([['Bước', 'Lệnh / tệp'], ['Cài môi trường', 'Python 3.12; python -m pip install -r requirements-reproduce.txt'], ['Sinh CSV nếu chưa có', 'python -m src.data'], ['Kiểm tra', 'python -m unittest discover -s tests -v'], ['Chuẩn bị và đóng băng', 'python -m src.final_experiment --stage dev'], ['Đánh giá cuối / đọc cache', 'python -m src.final_experiment --stage test'], ['Demo', 'python -m src.predict --query-id SIM_TD_00401'], ['Notebook cuối', 'notebooks/03_hoan_thien_va_danh_gia_cuoi_ki.ipynb']], [140, 335]),
         p('Ở máy mới, cùng code và seed tạo lại bộ mô phỏng và thí nghiệm cố định. Với bản nộp đã có reports/final, dùng cache kết quả và mô hình; không xoá marker hoặc sửa dữ liệu để chạy thử cấu hình khác trên test. Notebook 01 trình bày dữ liệu; notebook 02 giữ demo tiến độ trên dev; notebook 03 trình bày phần hoàn thiện.'),
         p('Môi trường đã kiểm chứng: Python 3.12.16, NumPy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, LightGBM 4.7.0. Các phụ thuộc tái lập được cố định trong requirements-reproduce.txt. 21 kiểm tra tự động đều đạt.'),
         h('Tài liệu về phương pháp'),
         link('Burges, C. J. C. (2010). From RankNet to LambdaRank to LambdaMART: An Overview. MSR-TR-2010-82.', 'https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/'),
         link('LightGBM. LGBMRanker API: objective, group và các tham số mô hình.', 'https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html'),
         link('scikit-learn. TfidfVectorizer và cosine_similarity API.', 'https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction'),
         note('Các số liệu thực nghiệm trong báo cáo đều đo từ code của nhóm, không lấy từ các tài liệu phương pháp. Báo cáo và slide cùng dùng kết quả test đã lưu ngày 13/12/2026.'))
    return pages, dev, test


# Mẫu do Phương cung cấp: https://docs.google.com/document/d/1LOqHCCEJuN9nOIWb3F-nzlBSAYk9RFM8AZqL8o5lH9s/edit
# Khổ Letter 612×792 pt, lề 72 pt; Times New Roman 14; giãn dòng 115%.
REPORT_TEMPLATE = ROOT / 'templates/report_format.docx'
REPORT_COURSE = 'MÔN HỌC: Nhập môn Học máy và Khai phá dữ liệu'
REPORT_TITLE = 'BÁO CÁO CUỐI KÌ NHÓM 18'


def report_sections(pages):
    """Bố cục liên tục như mẫu; giữ nội dung cuối kì và chuyển thông tin nhóm về cuối."""
    sections=[(title,list(items)) for title,items in pages[1:]]
    cover=pages[0][1]
    # Tiêu đề đề tài và tên môn xuất hiện ở đầu. Thông tin nhóm không tạo một trang bìa riêng.
    sections[0][1].extend(cover[4:])
    sections[-1][1].extend([('h','Thông tin nhóm thực hiện'),cover[3]])
    return sections


def register_report_fonts():
    regular=['/System/Library/Fonts/Supplemental/Times New Roman.ttf',
             '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
             'C:/Windows/Fonts/times.ttf']
    bold=['/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf',
          '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
          'C:/Windows/Fonts/timesbd.ttf']
    for name,candidates in [('ReportTimes',regular),('ReportTimesBold',bold)]:
        path=next((p for p in candidates if Path(p).is_file()),None)
        if not path:
            raise RuntimeError('Bản báo cáo theo mẫu cần font Times New Roman; cài font rồi chạy lại')
        pdfmetrics.registerFont(TTFont(name,path))
    pdfmetrics.registerFontFamily('ReportTimes',normal='ReportTimes',bold='ReportTimesBold',
                                 italic='ReportTimes',boldItalic='ReportTimesBold')


def pdf_report(pages):
    register_report_fonts()
    dest=OUT/'pdf/Group18_Baocao.pdf'
    body=ParagraphStyle('ReportBody',fontName='ReportTimes',fontSize=14,leading=16.1,
                        spaceAfter=7,textColor=colors.black)
    styles={
        'p':body,
        'note':ParagraphStyle('ReportNote',parent=body),
        'h':ParagraphStyle('ReportSubheading',parent=body,fontName='ReportTimesBold',
                            fontSize=17,leading=19.55,spaceBefore=12,spaceAfter=7,keepWithNext=True),
        'section':ParagraphStyle('ReportSection',parent=body,fontName='ReportTimesBold',
                            fontSize=20,leading=23,spaceBefore=20,spaceAfter=7,leftIndent=18,keepWithNext=True),
        'title':ParagraphStyle('ReportTitle',parent=body,fontName='ReportTimesBold',fontSize=18,
                            leading=21,alignment=1,spaceAfter=4,keepWithNext=True),
        'subject':ParagraphStyle('ReportSubject',parent=body,fontName='ReportTimesBold',fontSize=16,
                            leading=20,alignment=1,spaceBefore=16,spaceAfter=16,keepWithNext=True),
        'cell':ParagraphStyle('ReportCell',parent=body,leading=14,spaceAfter=0),
    }
    story=[Paragraph(REPORT_TITLE,styles['title']),Paragraph(REPORT_COURSE,styles['title']),
           Paragraph(escape(pages[0][1][1][1]),styles['subject'])]
    for title,items in report_sections(pages):
        story.append(Paragraph(escape(title),styles['section']))
        skip=set()
        for item_index,item in enumerate(items):
            if item_index in skip:continue
            kind=item[0]
            if kind in ('p','h','note'):
                story.append(Paragraph(escape(item[1]),styles[kind]))
            elif kind=='link':
                # Liên kết xanh gạch chân, cùng cỡ chữ nội dung như mẫu.
                label=item[2] if item[2] in (REPO,RESULT_URL) else item[1]
                story.append(Paragraph(f'<link href="{escape(item[2])}" color="#1155CC"><u>{escape(label)}</u></link>',body))
            elif kind=='table':
                rows=[[Paragraph(escape(str(v)),styles['cell']) for v in row] for row in item[1]]
                widths=[w*468/475 for w in item[2]] if item[2] else [468/len(rows[0])]*len(rows[0])
                t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
                t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.75,colors.black),
                    ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
                    ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),
                    ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
                grouped=[t,Spacer(1,12)]
                if item_index+1<len(items) and items[item_index+1][0]=='note':
                    grouped.append(Paragraph(escape(items[item_index+1][1]),styles['note']))
                    skip.add(item_index+1)
                story.append(KeepTogether(grouped))
    SimpleDocTemplate(str(dest),pagesize=(612,792),leftMargin=72,rightMargin=72,
                      topMargin=72,bottomMargin=72,title=REPORT_TITLE,author='Nhóm 18').build(story)


def word_report(pages):
    # Dùng bản mẫu native được xuất từ tài liệu người dùng, đã bỏ nội dung cũ.
    d=Document(REPORT_TEMPLATE)
    sec=d.sections[0]
    for name,size in [('normal',14),('Title',18),('Heading 1',20),('Heading 2',17)]:
        st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size)
        st.font.color.rgb=RGBColor(0,0,0);st.font.bold=(name!='normal')
        st.paragraph_format.line_spacing=1.15;st.paragraph_format.space_after=Pt(7)
        st.paragraph_format.space_before=Pt(0)
        rf=st.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
            rf.attrib.pop(qn('w:'+attr),None)
        for attr in ('ascii','hAnsi','eastAsia','cs'):rf.set(qn('w:'+attr),'Times New Roman')
    d.styles['normal'].paragraph_format.keep_with_next=False
    d.styles['normal'].paragraph_format.keep_together=False
    d.styles['normal'].paragraph_format.widow_control=True
    d.styles['Heading 1'].paragraph_format.space_before=Pt(20)
    d.styles['Heading 1'].paragraph_format.left_indent=Pt(18)
    d.styles['Heading 1'].paragraph_format.first_line_indent=Pt(0)
    d.styles['Heading 2'].paragraph_format.space_before=Pt(12)
    for name in ('Title','Heading 1','Heading 2'):
        st=d.styles[name];st.paragraph_format.keep_with_next=True
        st.paragraph_format.keep_together=True
        for border in st.element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
    def centered(value,size,after):
        pp=d.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
        pp.paragraph_format.space_after=Pt(after);pp.paragraph_format.keep_with_next=True
        rr=pp.add_run(value);rr.bold=True;rr.font.size=Pt(size)
        return pp
    centered(REPORT_TITLE,18,3)
    centered(REPORT_COURSE,18,16)
    centered(pages[0][1][1][1],16,16)
    def hyperlink(pp,label,url):
        label=url if url in (REPO,RESULT_URL) else label
        rid=pp.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
        hh=OxmlElement('w:hyperlink');hh.set(qn('r:id'),rid)
        rr=OxmlElement('w:r');pr=OxmlElement('w:rPr')
        for tag,attrs in [('w:color',{'val':'1155CC'}),('w:u',{'val':'single'}),
                          ('w:sz',{'val':'28'}),('w:rFonts',{'ascii':'Times New Roman','hAnsi':'Times New Roman'})]:
            el=OxmlElement(tag)
            for k,v in attrs.items():el.set(qn('w:'+k),v)
            pr.append(el)
        rr.append(pr);tt=OxmlElement('w:t');tt.text=label;rr.append(tt);hh.append(rr);pp._p.append(hh)
    for title,items in report_sections(pages):
        d.add_heading(title,1)
        for item_index,item in enumerate(items):
            kind=item[0]
            if kind in ('p','h','note'):
                d.add_heading(item[1],2) if kind=='h' else d.add_paragraph(item[1])
            elif kind=='link':hyperlink(d.add_paragraph(),item[1],item[2])
            elif kind=='table':
                rows=item[1]
                widths=[w*468/475 for w in item[2]] if item[2] else [468/len(rows[0])]*len(rows[0])
                table=d.add_table(rows=0,cols=len(rows[0]));table.autofit=False
                for col,width in zip(table.columns,widths):col.width=Pt(width)
                borders=OxmlElement('w:tblBorders')
                for side in ('top','left','bottom','right','insideH','insideV'):
                    b=OxmlElement('w:'+side)
                    for attr,value in [('val','single'),('sz','6'),('color','000000')]:b.set(qn('w:'+attr),value)
                    borders.append(b)
                table._tbl.tblPr.append(borders)
                for i,row in enumerate(rows):
                    rr=table.add_row();trpr=rr._tr.get_or_add_trPr()
                    trpr.append(OxmlElement('w:cantSplit'))
                    if i==0:trpr.append(OxmlElement('w:tblHeader'))
                    for j,val in enumerate(row):
                        cell=rr.cells[j];cell.width=Pt(widths[j]);cell.text=str(val)
                        mar=OxmlElement('w:tcMar')
                        for side in ('top','left','bottom','right'):
                            el=OxmlElement('w:'+side);el.set(qn('w:w'),'100');el.set(qn('w:type'),'dxa');mar.append(el)
                        cell._tc.get_or_add_tcPr().append(mar)
                        for pp in cell.paragraphs:
                            pp.paragraph_format.space_after=Pt(0);pp.paragraph_format.space_before=Pt(0)
                            pp.paragraph_format.line_spacing=1
                            pp.paragraph_format.keep_with_next=(i<len(rows)-1 or (item_index+1<len(items) and items[item_index+1][0]=='note'))
                            for run in pp.runs:run.font.name='Times New Roman';run.font.size=Pt(14);run.bold=False
                pp=d.add_paragraph();pp.paragraph_format.space_after=Pt(0);pp.paragraph_format.line_spacing=Pt(6)
                pp.paragraph_format.keep_with_next=(item_index+1<len(items) and items[item_index+1][0]=='note')
    d.core_properties.author='Nhóm 18';d.core_properties.last_modified_by='Nhóm 18'
    d.core_properties.title='Báo cáo cuối kì – Học xếp hạng chọn tài sản so sánh'
    d.save(OUT/'docx/Group18_Baocao.docx')


def slides(test):
    dest=OUT/'pdf/Group18_Slide.pdf'
    w,h=960,540
    c=Canvas(str(dest),pagesize=(w,h));c.setTitle('Nhóm 18 – Học xếp hạng chọn TSSS');c.setAuthor('Nhóm 18')
    notes=[]
    def text(s,x,y,width=850,size=23,bold=False,color=NAVY,leading=None):
        st=ParagraphStyle('slide',fontName='VIB' if bold else 'VI',fontSize=size,leading=leading or size*1.25,textColor=colors.HexColor(color))
        pp=Paragraph(escape(s),st);_,height=pp.wrap(width,1000);pp.drawOn(c,x,h-y-height);return height
    def start(title,sub=''):
        c.setFillColor(colors.white);c.rect(0,0,w,h,fill=1,stroke=0)
        text(title,48,35,width=864,size=31,bold=True)
        if sub:text(sub,48,91,width=864,size=16,color=GRAY)
    def end(sec,cue):
        number=len(notes)+1
        text('NHÓM 18   DỮ LIỆU MÔ PHỎNG',48,508,size=10,color=GRAY)
        c.setFillColor(colors.HexColor(GRAY));c.setFont('VI',11);c.drawRightString(912,20,f'{number:02d} / 12')
        notes.append({'slide':number,'seconds':sec,'speaker_cue':cue});c.showPage()
    def bullets(lines,y=145,size=23):
        for i,s in enumerate(lines):
            text(f'{i+1:02d}',48,y,width=45,size=17,bold=True,color=TEAL)
            height=text(s,104,y-3,width=790,size=size)
            y+=height+27
    def slide_table(rows,widths,y=145,size=18):
        st=ParagraphStyle('st',fontName='VI',fontSize=size,leading=size*1.25,textColor=colors.HexColor(NAVY))
        sth=ParagraphStyle('sth',parent=st,fontName='VIB',textColor=colors.white)
        ts=Table([[Paragraph(escape(str(v)),sth if i==0 else st) for v in row] for i,row in enumerate(rows)],colWidths=widths)
        ts.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(NAVY)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor(PALE)]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),11),('BOTTOMPADDING',(0,0),(-1,-1),11)]))
        _,height=ts.wrap(864,500);ts.drawOn(c,48,h-y-height);return height
    start('Học xếp hạng để chọn tài sản so sánh','Data Mining – Machine Learning, Nhóm 18')
    text('Đề xuất tối đa 3 tài sản cho một hồ sơ định giá',48,165,width=810,size=36,bold=True)
    text('LightGBM LambdaRank trên bộ dữ liệu mô phỏng',48,280,width=840,size=24,color=TEAL)
    text('Trần Thanh Phương, Lê Vũ Nguyên Hoàng, Đinh Hữu Nhật Minh, Phạm Đức Anh, Tăng Nhật Minh',48,358,width=830,size=17)
    text('13/12/2026',48,448,size=17,color=GRAY)
    end(30,'Giới thiệu bài toán và nói rõ toàn bộ thí nghiệm dùng dữ liệu mô phỏng.')
    start('Tìm tài sản nào để đối chiếu?','TSTĐ: tài sản cần định giá. TSSS: tài sản được chọn làm căn cứ so sánh.')
    bullets(['Đầu vào: TSTĐ 100 m², mặt tiền 5 m, ngõ 4 m và kho nhiều tài sản.', 'Lọc điều kiện hợp lệ, rồi xếp hạng theo vị trí, kích thước, mô tả và thời gian.', 'Đầu ra: tối đa 3 TSSS để chuyên viên xem xét; bước điều chỉnh và kết luận giá thực hiện sau.'],size=23)
    end(55,'Giải thích TSTĐ, kho, TSSS; ví dụ cùng đường chưa chắc gần kích thước. Phân biệt đề xuất tài sản và kết luận giá.')
    start('Ba bảng dữ liệu, toàn bộ được sinh mới','Giữ cấu trúc nghiệp vụ; mã, địa danh, giá và nhãn đều mô phỏng.')
    slide_table([['Bảng','Số dòng','Vai trò'],['tstd','700','Tài sản cần định giá'],['kho','5.000','Ứng viên dùng chung'],['gui','2.800','Mỗi hồ sơ: 1 TSTĐ + 3 TSSS']], [150,150,564])
    text('Ghép theo số báo cáo và mã kho → mỗi cặp có y=1 nếu được chọn, còn lại y=0.',48,380,width=840,size=23,color=TEAL)
    end(50,'Nêu ba bảng và STT khác nhãn y. Chỉ tham khảo phân vị tổng hợp; nhãn do luật cộng nhiễu tạo ra, không phải chuyên viên thật.')
    start('Chia theo thời gian và báo cáo','Mỗi TSTĐ cùng toàn bộ ứng viên tạo thành một nhóm xếp hạng.')
    slide_table([['Tập','Thời gian 2026','Hồ sơ','Số cặp'],['Train','Tháng 1–7','400','109.487'],['Dev','Tháng 8–9','100','27.546'],['Test','Tháng 10','200','56.171']], [135,280,170,279])
    text('Cùng địa bàn; ngày ứng viên không sau TSTĐ và trong 365 ngày; khác báo cáo.',48,382,width=850,size=21)
    text('Chốt cấu hình trước test. Các lần chạy sau đọc kết quả đã lưu.',48,444,width=850,size=20,color=TEAL)
    end(55,'Train để học, dev để phân tích, test để đo cuối. Kho dùng chung nhưng lọc ngày cho từng hồ sơ, không chia ngẫu nhiên dòng.')
    start('8 con số mô tả mức giống của một cặp','Mã hồ sơ, điểm sinh nhãn và giá TSTĐ không là đầu vào.')
    slide_table([['Nhóm','Đặc trưng'],['Vị trí','Cùng đường; cùng nhóm KC=0/dương; lệch KC'],['Kích thước','Lệch tương đối diện tích, mặt tiền, độ rộng ngõ'],['Văn bản, thời gian','TF-IDF cosine mô tả; số ngày cũ']], [240,624])
    text('Ví dụ: 100 m² so với 120 m² → lệch diện tích = 0,2.',48,373,width=840,size=24,color=TEAL)
    text('TF-IDF chỉ fit mô tả train; cosine đo độ giống từ vựng.',48,439,width=840,size=21)
    end(55,'Giải thích đặc trưng là đầu vào số. TF-IDF chuyển từ thành vector, cosine so hướng; không phải mô hình hiểu ngữ nghĩa.')
    start('LambdaRank học thứ tự trong từng nhóm','LightGBM cộng nhiều cây; objective lambdarank dùng cách học LambdaMART.')
    bullets(['Một nhóm: khoảng 270 ứng viên, 3 nhãn 1; các nhãn khác bằng 0.', 'Mô hình học đưa ứng viên liên quan lên đầu; group cho biết ranh giới từng hồ sơ.', 'Cố định 300 cây, learning rate 0,05, 15 lá, seed 8; chỉ học trên train.'],size=24)
    text('Điểm xếp hạng không phải xác suất và không phải đơn giá.',104,447,width=790,size=20,color=TEAL)
    end(55,'Giải thích cây sửa sai dần, học so sánh trong cùng hồ sơ. Không tuning hoặc train lại với dev. Dữ liệu mất cân bằng được xét qua bài toán nhóm.')
    start('Đối chứng và chỉ số được chốt trước test','Cùng tập nhãn và cùng quy tắc tính cho tất cả phương án.')
    slide_table([['So sánh','Câu hỏi'],['Ngẫu nhiên / luật đơn giản','ML có cải thiện so với mốc cơ sở?'],['Bỏ văn bản / lọc POC','Thành phần nào đóng góp hoặc làm mất nhãn?'],['Hit@3 / NDCG@3','Tìm đúng bao nhiêu và đưa đáp án lên trước?'],['Trần / độ phủ / APE','Còn bao nhiêu đáp án, đủ ứng viên và gần giá?']], [370,494],size=19)
    text('Hit@3 = số đáp án trúng / (3 × số hồ sơ). Mục tiêu: hơn luật ≥5 điểm %.',48,453,width=850,size=19,color=TEAL)
    end(55,'Nói rõ Hit định nghĩa recall trên ba nhãn, NDCG ưu tiên hạng đầu. POC cùng nhóm KC và ngõ 0,7–1,5 lần; APE là phụ, giá thô giả định.')
    start('LambdaRank đạt 57,0% Hit@3 trên test','200 hồ sơ mô phỏng, 600 lựa chọn gốc; nguồn: test_results.csv.')
    names=['Ngẫu nhiên','Luật đơn giản','POC + luật','Bỏ văn bản','POC + LambdaRank','LambdaRank 8']
    for i,(name,row) in enumerate(zip(names,test)):
        yy=155+i*46
        text(name,48,yy,width=250,size=19,bold=i==5)
        val=float(row['Hit@3']);c.setFillColor(colors.HexColor(TEAL if i==5 else '#B7C8D4'))
        c.rect(309,h-yy-24,val/60*474,24,fill=1,stroke=0)
        text(vi(val)+'%',795,yy,width=115,size=20,bold=i==5)
    text('342/600 trúng. NDCG@3 = 0,598. Luật đơn giản: 261/600.',48,453,width=855,size=21,color=TEAL)
    end(65,'Đọc mô hình chính và luật trước; tăng 13,5 điểm phần trăm. Không cần đọc cả sáu dòng. Tất cả phương án đủ ba ứng viên trên test.')
    start('Văn bản giúp khớp nhãn; POC làm mất đáp án','Thí nghiệm thành phần giữ nguyên cấu hình và bộ sinh.')
    slide_table([['Phương án','Hit@3 test'],['LambdaRank 8 đặc trưng','57,0%'],['Bỏ văn bản','34,2%'],['POC + cùng mô hình','39,7%']], [640,224],size=22)
    text('POC giữ 295/600 nhãn → trần còn 49,2%, dù độ phủ vẫn 100%.',48,392,width=860,size=22,color=TEAL)
    text('Luật sinh nhãn có dùng cosine: đóng góp văn bản mang tính mô phỏng.',48,454,width=860,size=19)
    end(55,'Nhấn mạnh đủ ứng viên khác với còn đáp án. 8 so 7 là ablation; không suy rộng hiệu quả mô tả thật từ 16 mẫu câu.')
    start('Độ tin cậy và giới hạn cần đọc cùng kết quả','Bootstrap ghép cặp theo hồ sơ, 2.000 lần, trên dự đoán đã lưu.')
    text('+13,5 điểm phần trăm',48,155,width=860,size=42,bold=True,color=TEAL)
    text('So với luật đơn giản; khoảng bootstrap 95%: [10,2; 17,0].',48,224,width=860,size=23)
    bullets(['Hit@3 và giá không luôn cùng chiều: POC + ML có APE 6,7%, mô hình đầy đủ 8,8%.', 'Nhãn từ luật, giá giả định, 16 mô tả và kho dùng chung: kết luận giới hạn trong thiết lập này.'],y=303,size=22)
    end(55,'Khoảng này có điều kiện theo kho cố định, không là bảo đảm thực tế. Kể ví dụ trúng cả ba nhưng APE42,2%. Không tuyên bố độ chính xác định giá.')
    start('Demo: nạp mô hình và đề xuất tối đa 3 tài sản','Hồ sơ dev SIM_TD_00401; không cần nhãn hoặc giá TSTĐ để suy luận.')
    slide_table([['Hạng','Mã TSSS mô phỏng','Diện tích','Điểm'],['1','SIM_KHO_01332','84,96 m²','2,393'],['2','SIM_KHO_02509','50,25 m²','2,216'],['3','SIM_KHO_04667','24,57 m²','1,913']], [80,390,190,204],size=22)
    text('Chạy: python -m src.predict --query-id SIM_TD_00401',48,397,width=860,size=19,color=TEAL)
    text('Notebook 03: dữ liệu → mô hình → cache test → phân tích → demo.',48,451,width=860,size=21)
    end(40,'Demo dòng lệnh hoặc bảng notebook đã chạy. Có thể chỉ ra điểm và đặc trưng, không chạy lại test tại buổi trình bày.')
    start('Hoàn thành pipeline; bước tiếp là kiểm định thực tế','Kết quả trong thiết lập mô phỏng, không thay thế quyết định chuyên viên.')
    bullets(['Đã có dữ liệu, đặc trưng, mô hình, đối chứng, test đóng băng và demo tái lập.', 'Muốn suy rộng: cần nhãn chuyên viên hợp lệ, kho/địa bàn mới và đánh giá nghiệp vụ.'],y=155,size=24)
    text('Mã nguồn: github.com/fuongzz/DM-ML-Project',48,370,width=860,size=21,bold=True,color=TEAL)
    c.linkURL(REPO,(48,h-410,912,h-363),relative=0)
    text('Kết quả: cùng repo, thư mục output/results',48,423,width=860,size=21,color=TEAL)
    c.linkURL(RESULT_URL,(48,h-463,912,h-417),relative=0)
    end(30,'Kết luận một thông điệp: mô hình giúp khớp lựa chọn mô phỏng, cần dữ liệu và chuyên viên thật trước ứng dụng. Mời câu hỏi.')
    assert len(notes)==12 and sum(r['seconds'] for r in notes)==600
    c.save()
    (OUT/'results/presentation_notes.json').write_text(json.dumps({'total_seconds':600,'slides':notes},ensure_ascii=False,indent=2)+'\n')


def export_results():
    # Danh sách cho phép: chỉ kết quả mô phỏng. Không copy cả reports/.
    allow = ['dev_results.csv','dev_per_query.csv','dev_top3.csv','dev_paired_ci.csv',
             'test_results.csv','test_per_query.csv','test_top3.csv','test_paired_ci.csv','case_studies.csv',
             'feature_importance_8.csv','feature_importance_7.csv','data_summary.csv','versions.json',
             'dev_started.json','final_protocol.json','test_started.json','test_complete.json']
    for name in allow:shutil.copy2(FINAL/name,OUT/'results'/name)


def main():
    for directory in ['pdf','docx','results']:(OUT/directory).mkdir(parents=True,exist_ok=True)
    register_fonts()
    complete=json.loads((FINAL/'test_complete.json').read_text())
    for name,digest in complete['result_sha256'].items():
        if hashlib.sha256((FINAL/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Kết quả test khác bản đóng băng: '+name)
    export_results()
    pages,dev,test=build_content()
    pdf_report(pages);word_report(pages);slides(test)
    import pymupdf
    report=pymupdf.open(OUT/'pdf/Group18_Baocao.pdf');deck=pymupdf.open(OUT/'pdf/Group18_Slide.pdf')
    assert len(report)<=25 and len(deck)<=15
    print(f'Báo cáo: {len(report)} trang; slide: {len(deck)} trang; thời lượng: 600 giây')
    print('Đã tạo bản Word cùng nội dung; cần kiểm tra render Word trước khi giao.')


if __name__=='__main__':main()
