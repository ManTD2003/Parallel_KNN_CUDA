# KNN - Parallel Computing

Dự án triển khai lại thuật toán K-Nearest Neighbors (KNN) tuần tự trên CPU và hai phiên bản song song hóa bằng GPU (CUDA) để so sánh tốc độ và hiệu năng.

## Cấu Trúc Thư Mục

- `CUDA/`: Chứa các file mã nguồn C++ và CUDA (`.cu`).
  - `knn_seq.cu`: Mã nguồn chạy tuần tự trên CPU.
  - `knn_v1.cu`: Phiên bản song song tính toán trực tiếp, tối ưu bộ nhớ cục bộ bằng thanh ghi (Registers-based).
  - `knn_v2.cu`: Phiên bản song song lưu trữ khoảng cách vào ma trận toàn cục (Global Memory / Matrix-based).
- `benchmark/`: Chứa các script Python để chạy thống kê, đo thời gian tự động và vẽ biểu đồ.
- `data/`: Chứa tập dữ liệu train và test format CSV (`credit_train.csv`, `credit_test.csv`). Đầu vào của CUDA code yêu cầu tập dữ liệu đặt ở thư mục tương đối `../data/`.

## Yêu cầu Hệ Thống (Prerequisites)

1. **CUDA Toolkit**: Cần có sẵn compiler `nvcc` để dịch mã nguồn CUDA.
2. **Python 3.10+**: Dành cho việc chạy script thống kê vẽ biểu đồ.
3. Cài đặt các thư viện Python cần thiết:
   ```bash
   pip install -r requirements.txt
   ```

---

## Hướng Dẫn Chạy

Các file thực thi nên được biên dịch ra ở cùng thư mục `CUDA/` (hoặc `benchmark/`) để đường dẫn file tập dữ liệu `../data/...` trong code C++ được trỏ chính xác.

### Bước 1: Biên dịch (Compile)
Mở terminal và di chuyển vào thư mục `CUDA/`:
```bash
cd CUDA
```
Sau đó sử dụng `nvcc` để biên dịch với option tối ưu hóa `-O3`:

- **Bản Tuần Tự (CPU)**
  ```bash
  nvcc knn_seq.cu -o knn_seq -O3
  ```
- **Bản CUDA V1 (Registers-based)**
  ```bash
  nvcc knn_v1.cu -o knn_v1 -O3
  ```
- **Bản CUDA V2 (Global Matrix-based)**
  ```bash
  nvcc knn_v2.cu -o knn_v2 -O3
  ```

### Bước 2: Chạy thực thi (Execute)
Cú pháp chạy chung cho cả 3 file thực thi là:
```bash
./<tên_file_thực_thi> <n_train> <n_test> <k>
```
Trong đó:
- `n_train`: Số lượng bản ghi dùng để huấn luyện.
- `n_test`: Số lượng bản ghi test.
- `k`: Số lượng láng giềng k (ví dụ: 5).

Ví dụ chạy bản CPU:
```bash
./knn_seq 1000 5000 5
```
Ví dụ chạy bản CUDA V1:
```bash
./knn_v1 100000 50000 5
```
Ví dụ chạy bản CUDA V2:
```bash
./knn_v2 100000 50000 5
```

---

## Đánh Giá Hiệu Năng (Benchmarks)

Thư mục `benchmark/` cung cấp sẵn các kịch bản kiểm thử (scripts Python) nhằm tự động hóa toàn bộ quy trình: từ việc biên dịch lại mã nguồn CUDA, thực thi trên các điều kiện dữ liệu/tham số khác nhau, cho đến kết xuất số liệu (CSV) và trực quan hóa thành biểu đồ (PNG).

### 1. Đánh giá tính mở rộng theo kích thước dữ liệu (Scalability Test)
Script này đánh giá mức độ chịu tải của từng phiên bản khi quy mô dữ liệu tăng lên. Số lượng mẫu test (`n_test`) và láng giềng k (`k`) được giữ cố định, trong khi số lượng mẫu dữ liệu Train (`n_train`) liên tục tăng dần.

```bash
cd benchmark
python run_stat1_scalability.py
```
### 2. Đánh giá độ trễ theo tham số K (K-Value Test)
Script này phục vụ mục đích kiểm tra khả năng duy trì tốc độ khi tham số $K$ (số lượng láng giềng cần tìm) thay đổi. Quy mô tập dữ liệu Train/Test đều được giữ cố định, trong khi thay đổi dần biến số $K$ (k từ 3 đến 25).

```bash
cd benchmark
python run_stat2_kvalue.py
```