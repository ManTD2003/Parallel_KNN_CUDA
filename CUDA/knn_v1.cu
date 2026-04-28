/*
 * knn_v1.cu - Thuật toán K-Nearest Neighbors tối ưu hóa song song bằng CUDA (Phiên bản 1)
 * ==================================================================================
 * LUỒNG HOẠT ĐỘNG:
 *   - Phân rã song song theo tập Test: Mỗi điểm dữ liệu trong tập Test sẽ được phân công 
 *     cho một luồng (thread) GPU riêng biệt xử lý. Ví dụ, nếu có 50.000 điểm Test, thuật toán 
 *     sẽ khởi tạo 50.000 luồng.
 *   - Xử lý độc lập: Mỗi thread thực hiện tính toán độc lập cho điểm Test được phân công. 
 *     Nó sẽ duyệt qua toàn bộ tập Train để tính khoảng cách, lưu giữ danh sách K láng giềng 
 *     gần nhất, và tự thực hiện đếm phần lớn nhãn (majority vote) để ra kết quả cuối cùng.
 *   - Không yêu cầu đồng bộ: Vì kết quả của từng điểm Test không phụ thuộc vào nhau, các 
 *     luồng không cần giao tiếp hoặc đồng bộ trạng thái, giúp tối đa hóa hiệu năng luồng.
 * 
 * PHƯƠNG THỨC LƯU TRỮ TRÊN GPU:
 *   - Bộ nhớ toàn cục (Global Memory): Dùng để chứa tập dữ liệu X_train và X_test với 
 *     trạng thái chỉ đọc (Read-Only) để tối ưu băng thông.
 *   - Thanh ghi (Registers): Quá trình tìm kiếm K điểm gần nhất được tối ưu bằng cách lưu 
 *     khoảng cách và chỉ số tạm thời vào mảng tĩnh cục bộ `kd[K_MAX]` và `ki[K_MAX]`. Do K nhỏ (thường K <= 25), 
 *     trình biên dịch sẽ tự động cấp phát các mảng này trực tiếp lên không gian Thanh ghi (Registers)
 *     của vi xử lý mảng (SM). Việc này giúp các thao tác chèn, xóa và hoán vị phần tử diễn ra với tốc độ 
 *     rất nhanh và giảm thiểu truy xuất chậm từ bộ nhớ toàn cục.
 * ==================================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define N_FEATURES   29
#define K_MAX        31  // Ngưỡng tối đa cho k để trình biên dịch có thể cấp phát tĩnh cấu trúc Thanh ghi
#define BLOCK_1D     256
#define CSV_TOTAL_COLS 30

#define CUDA_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { exit(EXIT_FAILURE); } } while (0)

// Hàm hỗ trợ nạp dữ liệu từ file CSV
static int load_csv(const char *path, float *X, int *y, int max_rows, int n_f, int total_cols) {
    FILE *f = fopen(path, "r"); if (!f) return -1;
    char line[32768]; if (!fgets(line, sizeof(line), f)) { fclose(f); return 0; }
    int row = 0; while (row < max_rows && fgets(line, sizeof(line), f)) {
        char *p = line, *end; float v = 0; int col = 0;
        while (col < total_cols) {
            v = strtof(p, &end); if (end == p) break;
            if (col < n_f) X[row * n_f + col] = v;
            col++; p = end; if (*p == ',') p++; else break;
        } y[row] = (int)v; row++;
    } fclose(f); return row;
}

__global__ void knn_kernel_v1(const float * __restrict__ d_Xtr, const int * __restrict__ d_ytr, int n_train,
                              const float * __restrict__ d_Xte, int n_test, int n_features, int k, int *d_pred)
{
    // Xác định ID nội tại (tid) của từng luồng (Thread ID).
    // Mỗi luồng sẽ gánh chịu việc xử lý một Điểm Test duy nhất có chỉ số bằng tid.
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_test) return;

    // Lấy địa chỉ cụ thể của đặc trưng (features) dành phần tử Test đó trên bộ nhớ VRAM.
    const float *xt = d_Xte + tid * n_features;

    // CẤP PHÁT LÊN THANH GHI (REGISTERS) - BỘ NHỚ LÕI NHANH NHẤT LƯU DANH SÁCH TOP K
    float kd[K_MAX]; 
    int   ki[K_MAX];

    // Thiết lập K giá trị ban đầu (khoảng cách giữa Test với K điểm Train đầu tiên)
    for (int i = 0; i < k; i++) {
        const float *xr = d_Xtr + i * n_features;
        float s = 0.0f;
        for (int f = 0; f < n_features; f++) {
            float d = xt[f] - xr[f]; s += d * d;
        }
        kd[i] = sqrtf(s); ki[i] = i;
    }

    // Tìm và ghi nhận phần tử có khoảng cách lớn nhất (xa nhất) trong danh sách Top K vừa tính.
    float max_d = kd[0]; int max_pos = 0;
    for (int i = 1; i < k; i++)
        if (kd[i] > max_d) { max_d = kd[i]; max_pos = i; }

    // Duyệt qua tất cả các điểm Train còn lại (chỉ quét tuần tự 1 lần, không cần sắp xếp tổng thể).
    for (int j = k; j < n_train; j++) {
        const float *xr = d_Xtr + j * n_features;
        float s = 0.0f;
        for (int f = 0; f < n_features; f++) {
            float d = xt[f] - xr[f]; s += d * d;
        }
        float dist = sqrtf(s);

        // NẾU tìm thấy điểm Train có khoảng cách nhỏ hơn điểm xa nhất trong danh sách
        // Việc thay thế phần tử và tìm lại điểm xa nhất mới diễn ra bằng vận tốc trên Thanh ghi.
        if (dist < max_d) {
            kd[max_pos] = dist; ki[max_pos] = j;
            
            // Tái định vị lại nhãn xa nhất trong danh sách K
            max_d = kd[0]; max_pos = 0;
            for (int i = 1; i < k; i++)
                if (kd[i] > max_d) { max_d = kd[i]; max_pos = i; }
        }
    }

    // Tiến hành đếm phần lớn nhãn (Majority Vote) để ra dự đoán cuối cùng
    int cnt[2] = {0, 0};
    for (int i = 0; i < k; i++) {
        int lbl = d_ytr[ki[i]];
        if (lbl == 0 || lbl == 1) cnt[lbl]++;
    }
    // Lệnh cho Thread ghi trực tiếp nhãn dự đoán chung cuộc ra Global VRAM.
    d_pred[tid] = (cnt[1] > cnt[0]) ? 1 : 0;
}

int main(int argc, char **argv) {
    int n_train = (argc > 1) ? atoi(argv[1]) : 220000;
    int n_test_max = (argc > 2) ? atoi(argv[2]) : 50000;
    int k = (argc > 3) ? atoi(argv[3]) : 5;
    float *X_train = (float *)malloc(n_train * N_FEATURES * sizeof(float));
    int   *y_train = (int   *)malloc(n_train * sizeof(int));
    float *X_test  = (float *)malloc(n_test_max * N_FEATURES * sizeof(float));
    int   *y_test  = (int   *)malloc(n_test_max * sizeof(int));
    int   *pred_v1 = (int  *)malloc(n_test_max * sizeof(int));

    n_train = load_csv("../data/credit_train.csv", X_train, y_train, n_train, N_FEATURES, CSV_TOTAL_COLS);
    int n_test = load_csv("../data/credit_test.csv", X_test, y_test, n_test_max, N_FEATURES, CSV_TOTAL_COLS);

    // Cấp phát bộ nhớ tổng trên Card đồ họa (GPU - Device)
    float *d_Xtr, *d_Xte; int *d_ytr, *d_pred;
    CUDA_CHECK(cudaMalloc(&d_Xtr, n_train * N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ytr, n_train * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_Xte, n_test  * N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pred, n_test * sizeof(int)));

    // Chuyển toàn bộ dữ liệu cấu thành từ RAM máy tính (Host) sang bộ nhớ GPU (Device)
    CUDA_CHECK(cudaMemcpy(d_Xtr, X_train, n_train * N_FEATURES * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ytr, y_train, n_train * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Xte, X_test,  n_test  * N_FEATURES * sizeof(float), cudaMemcpyHostToDevice));

    // Số lượng khối xử lý (Grid), phân tách sao cho mỗi điểm Test nạp cho một luồng (Thread) 1 chiều.
    int grid = (n_test + BLOCK_1D - 1) / BLOCK_1D;
    
    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    
    printf("Running CUDA v1 (1D block, Register caching)...\n");
    // Lệnh khởi chạy Kernel song song
    knn_kernel_v1<<<grid, BLOCK_1D>>>(d_Xtr, d_ytr, n_train, d_Xte, n_test, N_FEATURES, k, d_pred);
    
    cudaEventRecord(ev1); cudaEventSynchronize(ev1);
    float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);

    // Đưa kết quả trích luận từ VRAM quay ngược về mảng RAM CPU để báo cáo số liệu.
    CUDA_CHECK(cudaMemcpy(pred_v1, d_pred, n_test * sizeof(int), cudaMemcpyDeviceToHost));

    int ok = 0; for (int i = 0; i < n_test; i++) ok +=(pred_v1[i] == y_test[i]);
    printf("Time = %.4f s | Accuracy = %.2f%%\n", ms / 1000.0, 100.0f * ok / n_test);

    cudaFree(d_Xtr); cudaFree(d_ytr); cudaFree(d_Xte); cudaFree(d_pred);
    return 0;
}
