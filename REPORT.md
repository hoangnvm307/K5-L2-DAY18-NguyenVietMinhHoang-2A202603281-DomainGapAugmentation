# Báo cáo Day 18

Mã số: 2A202603281

Link fork GitHub: https://github.com/hoangnvm307/K5-L2-DAY18-NguyenVietMinhHoang-2A202603281-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA Tesla T4. Notebook ghi Ultralytics 8.4.214, Python 3.13.16 và PyTorch 2.14.1+cu130.

## 1. Dữ liệu và rà nhãn

Bài sử dụng 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic để chọn mẫu train và 24 ảnh synthetic để đo domain gap. Các lượt chạy dùng cùng bộ XML đã rà và seed 0. Tập test_real chỉ phục vụ đánh giá và chọn cấu hình, nguồn ảnh được giữ trong dữ liệu của lớp.

| Tập ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | Car sau rà | Person sau rà |
|---|---:|---:|---:|---:|---:|---:|
| test_real, 24 ảnh | 129 | 0 | 4 | 14 | 107 | 26 |
| real_train, 30 ảnh | 145 | 1 | 8 | 31 | 139 | 15 |

Một lỗi của nhãn sơ bộ là gán các vùng trên nắp ca-pô xe gắn camera thành car. Chẳng hạn, r047.jpg đã bỏ hai box sát mép dưới ảnh. Ở r016.jpg, bộ nhãn bổ sung car nhỏ bên trái, khoảng (69,139)–(96,159). Ở r011.jpg, nhãn person bổ sung quanh (219,149)–(230,171) bao quanh người đứng gần lề đường, đồng thời hai box person phía phải đã được loại bỏ. Các ví dụ cho thấy cần rà cả nhãn thiếu lẫn nhãn thừa.

Trường hợp khó là phân biệt người đi bộ với người đang đi xe và xác định box của người bị che. Ở r011.jpg cần phân biệt người gần lề với người đang đi xe phía phải. Ở r058.jpg, người qua đường ở bên phải có mức che khuất khác nhau, bộ nhãn đã bổ sung và chỉnh box tại đây. Tiêu chí là gán person cho người đi bộ hoặc đứng, box sát phần nhìn thấy, bỏ người đang đi xe và cân nhắc ngưỡng khoảng 12×12 pixel. Các vật rất nhỏ vẫn tạo bất định khi đánh giá.

Bằng chứng gồm [XML test](results/test_labels.xml), [XML train](results/train_labels.xml), [ảnh soát test](results/test_labels.jpg) và [ảnh soát train](results/train_labels.jpg).

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.8 | 61.9 | 35.6 | 86.3 |
| synth_only | 31.5 | 39.1 | 23.9 | 95.5 |

Domain gap của synth_only bằng 95.5 − 31.5 = 64.0 điểm AP50. real_only cao hơn synth_only 17.3 điểm trên ảnh thật. Giá trị 9.2 bằng 95.5 − 86.3, là chênh lệch giữa hai baseline trên ảnh synthetic. Công thức domain gap dùng hai miền của cùng synth_only.

Trong ảnh bỏ sót, ô r028.jpg ở góc trên trái có nhiều khung đỏ quanh xe và người, kể cả xe bạc lớn ở tiền cảnh bên phải. Ảnh thật có bóng cây đậm, nhiều xe xa, vật bị che và giao lộ phức tạp. Các ảnh synthetic trong batch thu1 thường có người rõ trước xe buýt, bề mặt và ánh sáng của simulator. Khác biệt về bố cục, độ tương phản và kích thước vật có thể góp phần gây bỏ sót. Đây là giải thích từ quan sát, chưa có phép thử tách riêng nguyên nhân. [Ảnh bỏ sót synth_only](results/synth_only_misses.jpg), [batch thu1](results/thu1_batch.jpg).

Recall của synth_only trên ảnh thật chỉ đạt 25.6%, trong khi precision đạt 81.0% tại ngưỡng tin cậy 0.25, phù hợp với hiện tượng bỏ sót nhiều vật. AP50 trong báo cáo dùng cách tính của scripts/lab.py, với IoU 0.5 và dự đoán đã lưu.

## 3. Quá trình thử nghiệm

Bốn thử nghiệm giữ YOLO26n, 400 iterations, imgsz 480, freeze 10, seed 0 và một lượt của 30 ảnh thật. Synthetic được chọn bằng synth.count từ 448 ảnh, không đặt điều kiện ngày/đêm, mưa, sương, số vật hay tệp exclude. Cách chọn giữ cùng nguồn để so lượng 200 và 100 ảnh. Chưa có thử nghiệm riêng về lọc chất lượng nên chưa xác định được điều kiện synthetic nào đóng góp nhiều nhất. Danh sách ảnh thực tế nằm trong datasets/<tên>/train.txt.

| Lượt | Thay đổi so với lượt đối chiếu | AP50 thật | Chênh so với lượt đối chiếu | Quyết định |
|---|---|---:|---:|---|
| thu1 | Thêm 200 synthetic vào real_only | 53.6 | +4.8 | Thử lượng synthetic thấp hơn |
| thu2 | Giảm 200 xuống 100 synthetic so với thu1 | 55.8 | +2.2 | Giữ 100 synthetic để thử augmentation |
| thu3 | Thêm fliplr=0.5 vào thu2 | 53.0 | −2.8 | Đối chiếu thêm tổ hợp có mosaic |
| thu4 | Thêm mosaic=0.5 vào thu3 | 56.3 | +3.3 | Chọn thu4 theo AP50 thật, đối chiếu với thu2 |

Giả thuyết thu1 là thêm synthetic tăng đa dạng khi chỉ có 30 ảnh thật. AP50 car tăng từ 61.9 lên 65.7, person từ 35.6 lên 41.5 và AP50 chung tăng 4.8 điểm. Trong batch thu1, vật thể và box còn nhận ra được ở cảnh mưa, sương và tối. train-s-04-0058.jpg có box person bám người đứng trước xe buýt. Kết quả dẫn tới thử giảm synthetic để tăng tỷ lệ ảnh thật. [Batch thu1](results/thu1_batch.jpg).

Thu2 kiểm tra giả thuyết 100 synthetic cân bằng miền tốt hơn 200. AP50 thật đạt 55.8, car 70.1, person 41.6. Precision tăng từ 80.2% lên 82.4%. Batch có r059.jpg và r046.jpg cùng cảnh synthetic ngày/đêm, box car bám các xe kể cả xe xa. Lượng 100 được giữ cho các lượt sau. Note của thu2 trong notebook gốc ghi nhầm 200 ảnh. Phần mô tả trong cấu hình và bản ghi kết quả đã được sửa thành 100 ảnh, khớp synth.count và train.txt. Thay đổi này chỉ sửa văn bản mô tả sau khi chạy, các tham số train và số liệu được giữ nguyên. [Batch thu2](results/thu2_batch.jpg).

Thu3 thử giả thuyết lật ngang giúp học vị trí vật thể đa dạng hơn. Thay đổi duy nhất so với thu2 là fliplr=0.5. Ảnh r046.jpg đổi hướng trong batch thu3, box đi cùng xe sau phép lật, người và xe vẫn nhận ra được. AP50 thật giảm 2.8 điểm xuống 53.0, car còn 65.0 và person 41.0. Recall tăng từ 52.6% lên 54.1% nhưng precision giảm từ 82.4% xuống 79.1%. Lật ngang riêng chưa cho lợi ích về AP50 trong lần chạy này. [Batch thu3](results/thu3_batch.jpg).

Thu4 thêm mosaic=0.5 vào thu3 để kiểm tra ghép ảnh. Batch thể hiện cảnh được ghép thành nhiều vùng, vật thể đổi tỷ lệ và bị cắt tại ranh giới. Người trước xe buýt và xe trong phần ảnh thật vẫn có box tương ứng, nhưng mảnh sát biên có thể mất ngữ cảnh. AP50 thật đạt 56.3, tăng 3.3 điểm so với thu3. Person đạt 44.6, cao nhất sáu lượt. So với thu2, tổ hợp lật và mosaic chỉ hơn 0.5 điểm, car giảm 2.0 điểm, person tăng 3.0 điểm, precision giảm 10.0 điểm phần trăm. Lợi ích ở AP50 person đi kèm đánh đổi về dự đoán thừa tại ngưỡng 0.25. [Batch thu4](results/thu4_batch.jpg).

Các lượt dùng augmentation online, không tạo bản sao offline, nên cột Aug bằng 0. Note của thu3 và thu4 mô tả chung việc thêm 100 synthetic, còn phân tích trên ghi phép biến đổi thực tế. Cấu hình và bản ghi kết quả được giữ đồng nhất với lần train. Các giả thuyết chi tiết ở đây diễn giải câu hỏi của từng cấu hình từ notebook và kết quả đã chạy.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.8 | 61.9 | 35.6 | 52.6 | 72.2 | 86.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.5 | 39.1 | 23.9 | 25.6 | 81.0 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 56.3 | 68.1 | 44.6 | 53.4 | 72.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.8 | 70.1 | 41.6 | 52.6 | 82.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.6 | 65.7 | 41.5 | 51.9 | 80.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 53.0 | 65.0 | 41.0 | 54.1 | 79.1 | 99.8 |

Cấu hình được chọn là thu4 trong experiments/thu4.json, gồm 30 ảnh thật, 100 synthetic, fliplr=0.5 và mosaic=0.5. Tiêu chí chọn là AP50 chung trên 24 ảnh thật. Mức cải thiện so với real_only bằng 56.3 − 48.8 = 7.5 điểm AP50. Car tăng 6.2 điểm, person tăng 9.0 điểm. Thu2 có precision 82.4%, cao hơn 72.4% của thu4 tại ngưỡng 0.25, nên lựa chọn theo AP50 có đánh đổi khi dùng ngưỡng cố định.

Giới hạn chính là dùng cùng 24 ảnh để so nhiều cấu hình và chọn cấu hình cuối, có thể làm kết quả lạc quan trên tập này. Bộ nhãn test chỉ có 26 person, vật nhỏ và bị che làm điểm nhạy với quyết định nhãn. Mỗi cấu hình mới chạy seed 0 một lần, mức hơn 0.5 điểm của thu4 so với thu2 chưa chứng minh lợi ích ổn định. Kết quả tập chấm riêng của Coach chưa được đo.

Bằng chứng cho thấy trộn lượng synthetic vừa phải giúp cải thiện so với chỉ có 30 ảnh thật, trong khi tăng số ảnh hay thêm augmentation không luôn tăng AP50. Nếu tiếp tục nghiên cứu, cần thử nhiều seed, lọc synthetic theo điều kiện và đánh giá trên tập độc lập để xác nhận khả năng khái quát hóa.
