# **Giải thích thực nghiệm TSFM theo mô hình 5W–1H**

Phần này dùng để hiểu bản chất bài thực nghiệm và trả lời khi giảng viên hỏi: **Data lấy ở đâu? Model là gì? Tại sao dùng model này mà không dùng mô hình truyền thống?**

## **1. WHAT – Thực nghiệm này làm gì?**

Đề tài thực hiện **dự báo chuỗi thời gian (Time Series Forecasting)** bằng các mô hình TSFM (Time Series Foundation Models).

Cụ thể, bài thực nghiệm sử dụng dữ liệu nhiệt độ theo thời gian trong quá khứ để dự đoán nhiệt độ trong tương lai.

Ví dụ:

- Có dữ liệu nhiệt độ từng giờ trong quá khứ.
- Đưa dữ liệu này vào mô hình.
- Mô hình dự báo nhiệt độ trong 96 giờ tiếp theo, 192 giờ, 336 giờ hoặc 720 giờ.
- Sau đó so sánh kết quả dự báo với nhiệt độ thực tế để đánh giá độ chính xác.

**Bản chất:** Input là dữ liệu quá khứ → Model xử lý → Output là dự báo tương lai.

## **2. WHY – Tại sao phải làm và tại sao sử dụng TSFM?**

### **Tại sao cần dự báo chuỗi thời gian?**

Trong thực tế, nhiều dữ liệu biến động theo thời gian, ví dụ:

- Nhiệt độ, thời tiết.
- Giá cổ phiếu.
- Điện năng tiêu thụ.
- Lưu lượng giao thông.
- Doanh thu.
- Số lượng bệnh nhân.

Nếu dự báo được tương lai, chúng ta có thể chủ động lập kế hoạch, tối ưu tài nguyên và ra quyết định.

### **Tại sao sử dụng TSFM thay vì model truyền thống?**

Các mô hình truyền thống như ARIMA thường cần điều chỉnh mô hình và tham số phù hợp với từng bộ dữ liệu. Các mô hình deep learning như LSTM thường cần huấn luyện trên dữ liệu của bài toán cụ thể.

TSFM được huấn luyện trước trên lượng lớn dữ liệu chuỗi thời gian từ nhiều nguồn, nhằm học những quy luật tổng quát của chuỗi.

| Model thường                              | TSFM                                             |
| ----------------------------------------- | ------------------------------------------------ |
| Thường phải fit/train theo dataset cụ thể | Đã pretrain trước trên dữ liệu lớn               |
| Cần điều chỉnh mô hình cho từng bài toán  | Có thể Zero-shot hoặc Fine-tuning                |
| Học chủ yếu từ dữ liệu bài toán hiện tại  | Có thể tận dụng kiến thức từ dữ liệu pretraining |
| Thường cần pipeline huấn luyện riêng      | Có thể dự báo trực tiếp bằng pretrained model    |

**Lý do chọn TSFM:** Kiểm tra xem các mô hình đã được pretrained có thể dự báo dữ liệu mới tốt đến đâu mà không cần huấn luyện lại từ đầu.

Lưu ý: TSFM không đảm bảo lúc nào cũng tốt hơn model truyền thống. Đó chính là điều thực nghiệm cần kiểm chứng.

## **3. WHO – Ai tạo ra dữ liệu, ai phát triển model?**

### **Ai tạo ra dataset?**

Dataset ETT (Electricity Transformer Temperature) là bộ dữ liệu benchmark công khai dùng trong nghiên cứu dự báo chuỗi thời gian, được giới thiệu trong nghiên cứu Informer.

Dữ liệu thu thập từ hệ thống máy biến áp điện, bao gồm thông tin về tải điện và nhiệt độ dầu máy biến áp.

Dataset được cộng đồng nghiên cứu sử dụng để benchmark, so sánh các thuật toán dự báo.

### **Ai phát triển các model?**

| Model          | Đơn vị / nhóm phát triển               | Bản chất                                |
| -------------- | -------------------------------------- | --------------------------------------- |
| ARIMA          | Mô hình thống kê truyền thống          | Phân tích quan hệ theo thời gian        |
| Chronos        | Amazon                                 | Foundation Model dự báo chuỗi thời gian |
| TimesFM        | Google Research                        | Foundation Model cho forecasting        |
| Lag-Llama      | Nhóm nghiên cứu phát triển mã nguồn mở | Foundation Model dự báo xác suất        |
| Seasonal Naive | Baseline truyền thống                  | Lặp lại giá trị theo chu kỳ             |

Trong bài này, chúng ta không tự xây dựng các Foundation Model từ đầu mà sử dụng các model đã được huấn luyện trước, sau đó đưa dữ liệu ETT vào để đánh giá.

## **4. WHERE – Dữ liệu lấy ở đâu?**

Dataset lấy từ bộ dữ liệu ETT công khai, thường được sử dụng trong các nghiên cứu dự báo chuỗi thời gian.

Nguồn dữ liệu gốc:

- Repository Informer: [GitHub – Informer](https://github.com/zhouhaoyi/Informer?utm_source=chatgpt.com)
- Dataset ETT được lưu dưới dạng CSV.
- Hai file sử dụng trong thực nghiệm: `ETTh1.csv` và `ETTh2.csv`.
6

### **Dataset có những thông tin gì?**

Mỗi dataset gồm 8 cột:

| Cột  | Ý nghĩa                        |
| ---- | ------------------------------ |
| date | Thời điểm ghi dữ liệu          |
| HUFL | High Useful Load               |
| HULL | High Useful Load (Lower)       |
| MUFL | Middle Useful Load             |
| MULL | Middle Useful Load (Lower)     |
| LUFL | Low Useful Load                |
| LULL | Low Useful Load (Lower)        |
| OT   | Oil Temperature – nhiệt độ dầu |

Dataset có khoảng 17.420 dòng, ghi nhận theo từng giờ.

### **Trong bài thực nghiệm sử dụng dữ liệu nào?**

Mặc dù dataset có 8 cột, nhưng bài thực nghiệm chọn riêng cột:

**OT = Oil Temperature**

Lý do là bài đang thực hiện bài toán dự báo đơn biến (Univariate Forecasting), tức dùng một biến trong quá khứ để dự báo chính biến đó trong tương lai.

Ví dụ:

\\[ OT\_{t-511}, OT\_{t-510}, \ldots, OT_t \\]

→ Dự báo:

\\[ OT\_{t+1}, OT\_{t+2}, \ldots, OT\_{t+96} \\]

Nói đơn giản: đưa nhiệt độ dầu của 512 giờ trước cho model để dự báo nhiệt độ 96 giờ tiếp theo.

## **5. WHEN – Dữ liệu được thu thập khi nào, dự báo thời điểm nào?**

### **Thời gian dữ liệu**

Dữ liệu gốc ghi nhận từ:

- **Ngày bắt đầu:** 01/07/2016
- **Ngày kết thúc:** 26/06/2018
- **Tần suất:** Mỗi 1 giờ có một quan sát.

Trong thí nghiệm, code lấy 14.400 dòng đầu của dataset để thực nghiệm, tương ứng khoảng 600 ngày dữ liệu theo giờ, kết thúc khoảng 20/02/2018.

### **Model dự báo tương lai bao xa?**

| Horizon | Ý nghĩa         | Quy đổi |
| ------- | --------------- | ------- |
| 96      | Dự báo 96 bước  | 4 ngày  |
| 192     | Dự báo 192 bước | 8 ngày  |
| 336     | Dự báo 336 bước | 14 ngày |
| 720     | Dự báo 720 bước | 30 ngày |

Tại sao phải thử nhiều Horizon?

Để kiểm tra mô hình dự báo tốt ở ngắn hạn nhưng có còn chính xác khi dự báo xa hay không.

## **6. HOW – Thực hiện thí nghiệm như thế nào?**

### **Quy trình thực nghiệm**

**Bước 1 – Thu thập dữ liệu**

ETTh1.csv và ETTh2.csv

**Bước 2 – Tiền xử lý**

Chọn cột OT, sắp xếp theo thời gian

**Bước 3 – Chia dữ liệu**

Train 60% – Validation 20% – Test 20%

**Bước 4 – Input vào model**

512 giờ dữ liệu lịch sử (Context Length)

**Bước 5 – Dự báo**

96 / 192 / 336 / 720 giờ tiếp theo

**Bước 6 – Đánh giá**

MAE, RMSE, MSE, MAPE, R²

### **Context Length là gì?**

Context Length = 512.

Có nghĩa model được nhìn lại dữ liệu của 512 giờ trước khi dự báo.

\\[ 512\text{ giờ}\approx21.3\text{ ngày} \\]

Ví dụ:

| Input                | Output             |
| -------------------- | ------------------ |
| OT của 512 giờ trước | Dự báo 96 giờ tới  |
| OT của 512 giờ trước | Dự báo 192 giờ tới |
| OT của 512 giờ trước | Dự báo 336 giờ tới |
| OT của 512 giờ trước | Dự báo 720 giờ tới |

Context là dữ liệu quá khứ model được quan sát; Horizon là khoảng tương lai model cần dự báo.

# **7. Model sử dụng gồm những gì? Tại sao chọn?**

## **Model 1 – ARIMA**

**ARIMA là gì?**

ARIMA là mô hình dự báo thống kê truyền thống, sử dụng giá trị quá khứ, sai phân và cấu trúc tự tương quan để dự báo tương lai.

**Tại sao sử dụng?**

Để làm baseline – một mốc so sánh. Vì TSFM muốn chứng minh có tốt hơn cách dự báo truyền thống không, nên phải có một mô hình truyền thống để đối chiếu.

## **Model 2 – Chronos**

Chronos của Amazon là Foundation Model cho chuỗi thời gian.

Đặc điểm:

- Biến chuỗi số thành các token thông qua quá trình lượng tử hóa.
- Sử dụng kiến trúc Transformer đã pretrained.
- Có thể dự báo Zero-shot, không cần train lại trên dataset ETT.
- Có thể đưa ra dự báo xác suất.

**Tại sao sử dụng?**

Để kiểm tra liệu một mô hình pretrained theo hướng Transformer có thể hiểu được chuỗi nhiệt độ của máy biến áp mà không cần huấn luyện riêng hay không.

Model được dùng trong thực nghiệm: `amazon/chronos-t5-small`.

## **Model 3 – TimesFM**

TimesFM được phát triển bởi Google Research.

Đặc điểm:

- Được pretrained trên lượng lớn dữ liệu chuỗi thời gian.
- Kiến trúc decoder-only Transformer.
- Sử dụng cơ chế chia chuỗi thành các patch để xử lý.
- Hỗ trợ Zero-shot forecasting.
- Không cần huấn luyện lại trên ETTh1/ETTh2 trong thí nghiệm này.

**Tại sao sử dụng?**

Để đánh giá một Foundation Model có khả năng dự báo tổng quát mạnh trên dữ liệu mới.

Trong kết quả thực nghiệm của chúng ta, TimesFM đạt MAE tốt nhất ở phần lớn các cấu hình, nên đây là model nổi bật nhất trong kết quả.

## **Model 4 – Lag-Llama**

Lag-Llama là một Foundation Model dự báo chuỗi thời gian sử dụng kiến trúc causal decoder và các đặc trưng lag.

Đặc điểm:

- Học các mối quan hệ giữa các giá trị ở những thời điểm quá khứ.
- Hỗ trợ dự báo xác suất.
- Sử dụng pretrained model.
- Có thể dự báo mà không cần train từ đầu cho dataset cụ thể.

**Tại sao sử dụng?**

Để so sánh thêm một hướng kiến trúc TSFM khác, không chỉ giới hạn ở Chronos và TimesFM.

Đặc biệt, kết quả thực nghiệm cho thấy Lag-Llama đạt kết quả tốt ở ETTh1 tại Horizon 720.

## **Model 5 – Seasonal Naive**

Đây là baseline rất đơn giản.

Với dữ liệu theo giờ có chu kỳ ngày, Seasonal Naive có thể dự báo bằng cách lặp lại giá trị của chu kỳ trước.

Ví dụ:

Nhiệt độ lúc 8 giờ ngày hôm nay được dự báo bằng nhiệt độ lúc 8 giờ ngày hôm trước.

**Tại sao sử dụng?**

Để kiểm tra liệu các model phức tạp có thực sự mang lại cải thiện so với cách dự báo đơn giản dựa vào tính chu kỳ không.

Nếu TSFM không tốt hơn Seasonal Naive, thì việc sử dụng model lớn và phức tạp có thể không mang lại lợi ích thực tế.

# **8. Model TSFM hơn model thường ở điểm nào?**

| Tiêu chí                    | Model truyền thống                       | TSFM                                                         |
| --------------------------- | ---------------------------------------- | ------------------------------------------------------------ |
| Huấn luyện                  | Thường fit trên từng dataset             | Pretrained trước trên dữ liệu lớn                            |
| Khả năng tổng quát          | Phụ thuộc dữ liệu đã train               | Có khả năng áp dụng zero-shot                                |
| Dataset mới                 | Có thể phải fit/train lại                | Có thể dự báo trực tiếp                                      |
| Kiến trúc                   | Thống kê hoặc neural network chuyên biệt | Transformer/Foundation Model                                 |
| Khả năng tận dụng kiến thức | Học từ dataset cụ thể                    | Tận dụng kiến thức từ pretraining                            |
| Chi phí ban đầu             | Training có thể nhẹ                      | Pretraining tốn tài nguyên lớn, inference vẫn cần tài nguyên |
| Độ chính xác                | Có thể rất tốt với dữ liệu phù hợp       | Không đảm bảo luôn tốt hơn                                   |

Điểm quan trọng: **TSFM không phải mô hình thần kỳ, cũng không chắc chắn thắng mọi model truyền thống.** Ưu điểm đáng nghiên cứu nhất là khả năng sử dụng pretrained model cho nhiều dataset, giảm nhu cầu huấn luyện riêng.

# **9. Kết quả thực nghiệm chứng minh điều gì?**

Từ kết quả của bài thực nghiệm:

- TimesFM tốt nhất ở 7/8 cấu hình theo MAE.
- TimesFM cải thiện MAE trung bình khoảng 18,36% so với ARIMA.
- Lag-Llama tốt nhất tại ETTh1, Horizon 720.
- Khi dự báo càng xa, sai số nhìn chung tăng.
- ETTh2 có sai số cao hơn ETTh1 ở các cấu hình tương ứng.

Điều này cho thấy TSFM có tiềm năng áp dụng vào dữ liệu chuỗi thời gian mới mà không cần huấn luyện từ đầu, nhưng hiệu quả vẫn phụ thuộc vào dataset và Horizon.

# **10. Kịch bản trả lời giảng viên – khoảng 2 phút**

> “Bài thực nghiệm của chúng em nghiên cứu ứng dụng Time Series Foundation Model trong dự báo chuỗi thời gian. Dataset sử dụng là ETTh1 và ETTh2, lấy từ bộ dữ liệu ETT công khai được sử dụng trong nghiên cứu dự báo điện năng và nhiệt độ máy biến áp.
>
> Dataset chứa các biến về tải điện và nhiệt độ, trong đó chúng em lựa chọn biến OT, tức Oil Temperature, để thực hiện dự báo đơn biến. Dữ liệu được ghi nhận theo giờ.
>
> Chúng em lựa chọn TSFM vì các mô hình này đã được pretrained trên lượng lớn dữ liệu chuỗi thời gian, có khả năng áp dụng Zero-shot, tức là không cần huấn luyện lại trên dataset thực nghiệm. Mục tiêu là kiểm tra xem kiến thức đã học trước đó có thể được áp dụng cho dataset mới hay không.
>
> Các model được so sánh gồm ARIMA, Seasonal Naive, Chronos, TimesFM và Lag-Llama. ARIMA và Seasonal Naive đóng vai trò baseline truyền thống, trong khi Chronos, TimesFM và Lag-Llama là các Foundation Model.
>
> Chúng em sử dụng 512 giờ dữ liệu lịch sử để dự báo 96, 192, 336 và 720 giờ tương lai, sau đó đánh giá bằng MAE, RMSE và các chỉ số khác.
>
> Kết quả cho thấy TimesFM đạt hiệu quả tốt nhất ở phần lớn cấu hình, cải thiện MAE trung bình khoảng 18,36% so với ARIMA. Qua đó cho thấy Foundation Model có tiềm năng trong dự báo chuỗi thời gian, đặc biệt khi cần áp dụng mô hình pretrained lên dữ liệu mới mà không cần huấn luyện từ đầu.”

## **Sơ đồ nhớ nhanh để khi bị hỏi không quên**

## **5W–1H của bài TSFM**

1. **What:** Dự báo nhiệt độ dầu máy biến áp.
2. **Why:** Kiểm tra khả năng dự báo của Foundation Model và so sánh với model truyền thống.
3. **Who:** Dataset ETT công khai; các model do Amazon, Google và cộng đồng nghiên cứu phát triển.
4. **Where:** Dataset ETTh1, ETTh2 – bộ benchmark ETT.
5. **When:** Dữ liệu 2016–2018, dự báo tương lai 4, 8, 14 và 30 ngày.
6. **How:** Input 512 giờ OT → model dự báo → so sánh kết quả bằng MAE, RMSE, MSE, MAPE, R².

**Câu quan trọng nhất cần nhớ khi bảo vệ:**

> “Chúng em không huấn luyện Foundation Model từ đầu. Chúng em sử dụng các model đã pretrained và đánh giá khả năng Zero-shot forecasting trên dữ liệu ETTh1, ETTh2, qua đó so sánh với các baseline truyền thống để kiểm chứng hiệu quả của mô hình.”

Nếu cần, mình có thể tiếp tục viết phần **bộ câu hỏi giảng viên có thể hỏi khi bảo vệ và câu trả lời mẫu (20–30 câu)** dựa đúng thí nghiệm này.