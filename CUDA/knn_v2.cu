/*
 * knn_v2.cu - Thuật toán K-Nearest Neighbors dựa trên Ma trận Khoảng cách bằng CUDA (Phiên bản 2)
 * ==============================================================================================
 * LUỒNG HOẠT ĐỘNG (Phân tách hai Kernel):
 *   - Phương pháp Ma trận Khoảng cách (Distance Matrix): Thuật toán sẽ phân chia quá trình 
 *     thành hai Kernel thực thi nối tiếp trên GPU.
 *   - Giai đoạn 1 (Kernel Tính khoảng cách): Một lưới cấu trúc 2 chiều (2D Grid) được khởi tạo. 
 *     Mỗi thread GPU chịu trách nhiệm tính toán khoảng cách Euclidean giữa một điểm Test và 
 *     một điểm Train bất kỳ, sau đó ghi trực tiếp vào một ô tương ứng trong Ma trận khoảng cách chung.
 *   - Giai đoạn 2 (Kernel Sắp xếp và Dự đoán): Một lưới 1 chiều (1D Grid) đọc lại các dòng tương 
 *     ứng trong Ma trận khoảng cách để lọc ra K giá trị nhỏ nhất, từ đó sử dụng phương pháp đếm nhãn 
 *     (majority vote) nhằm dự đoán nhãn cho toàn bộ tập Test.
 * 
 * PHƯƠNG THỨC LƯU TRỮ VÀ QUẢN LÝ BỘ NHỚ TRÊN GPU:
 *   - Vấn đề dung lượng bộ nhớ: Ma trận khoảng cách chứa kết quả của toàn bộ các phép thử (ví dụ 
 *     50.000 điểm test x 220.000 điểm train) yêu cầu phân bổ dung lượng bộ nhớ lên tới hơn 40 GB.
 *   - Kỹ thuật chia lô dữ liệu (Batching): Để linh hoạt kiểm soát bộ nhớ, thuật toán sẽ tự động 
 *     đánh giá giới hạn bộ nhớ VRAM thực tế của GPU (thông qua biến DIST_BUDGET_MB) nhằm giới hạn số lượng 
 *     điểm Test phân tách để xử lý trong một chu kỳ (chunk_size). 
 *   - Nút thắt hiệu năng (Bottleneck): Do ma trận `d_dist` được cấp phát toàn cục từ bộ nhớ (Global Memory), 
 *     việc GPU phải ghi và đọc liên tục một khối lượng lớn dữ liệu thông qua cấu trúc bộ nhớ dạng này  
 *     thường bị cản trở bởi tốc độ băng thông (Memory Bandwidth), làm cho hiệu năng tổng thể 
 *     chậm hơn phiên bản sử dụng thanh ghi (Phiên bản 1).
 * ==============================================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define N_FEATURES   29
#define K_MAX        31
#define BLOCK_1D     256
#define TILE_DIM     16     // Cấu hình luồng 2 Chiều: 16x16 = 256 threads / block
#define CSV_TOTAL_COLS 30
#define DIST_BUDGET_MB 16384 

#define CUDA_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { exit(EXIT_FAILURE); } } while (0)

static int load_csv(const char *path, float *X, int *y, int max_rows, int n_f, int total_cols) { /* Tương tự */
    FILE *f=fopen(path, "r"); if (!f) return -1;
    char line[32768]; if(!fgets(line,sizeof(line),f)) {fclose(f); return 0;}
    int row=0; while(row<max_rows && fgets(line,sizeof(line),f)) {
        char *p=line, *end; float v=0; int col=0;
        while(col<total_cols) { v=strtof(p,&end); if(end==p) break; if(col<n_f) X[row*n_f+col]=v; col++; p=end; if(*p==',') p++; else break; }
        y[row]=(int)v; row++; } fclose(f); return row;
}

// ------------------------------------------------------------------------------------------------
// KERNEL A: Tính ma trận khoảng cách M x N
// Nhiệm vụ của 1 Thread: Chỉ tính khoảng cách Euclidean giữa 1 điểm Test[x] và 1 điểm Train[y]
// Ký hiệu toán học: d_dist(x, y) = ||Test[x] - Train[y]||
// ------------------------------------------------------------------------------------------------
__global__ void compute_dist_matrix(const float * __restrict__ d_Xtr, const float * __restrict__ d_Xte,
                                    float *d_dist, int n_train, int n_test, int n_features)
{
    // Xác định chỉ số cột (tương ứng với 1 điểm Train) và chỉ số hàng (tương ứng với 1 điểm Test).
    int train_idx = blockIdx.x * blockDim.x + threadIdx.x; 
    int test_idx  = blockIdx.y * blockDim.y + threadIdx.y; 
    if (train_idx >= n_train || test_idx >= n_test) return;

    const float *xr = d_Xtr + train_idx * n_features;
    const float *xt = d_Xte + test_idx  * n_features;

    float s = 0.0f;
    for (int f = 0; f < n_features; f++) {
        float d = xt[f] - xr[f]; s += d * d;
    }
    // NÚT THẮT HIỆU NĂNG (Bottleneck): Quá trình ghi 1 con số nhỏ bé này cần được đưa lên Global VRAM
    // Càng có nhiều điểm Train (N lớn), quá trình truyền và ghi băng thông tốn dồn dập hàng tỷ tác vụ nhỏ.
    d_dist[(size_t)test_idx * n_train + train_idx] = sqrtf(s);
}

// ------------------------------------------------------------------------------------------------
// KERNEL B: Đọc lại ma trận của Kernel A để đếm K
// ------------------------------------------------------------------------------------------------
__global__ void knn_select_from_dist_matrix(const float * __restrict__ d_dist, const int * __restrict__ d_ytr,
                                            int n_train, int n_test, int k, int *d_pred)
{
    // ID của luồng 1D này quy chiếu tương ứng một điểm Test cần tìm láng giềng.
    int tid = blockIdx.x * blockDim.x + threadIdx.x; 
    if (tid >= n_test) return;

    // Tiến hành chiếu điểm bắt đầu dọc theo ma trận khoảng cách `d_dist` 
    // đến vị trí mảng chứa khoảng cách của điểm Test hiện tại.
    const float *row = d_dist + (size_t)tid * n_train;

    float kd[K_MAX]; int ki[K_MAX];
    for (int i = 0; i < k; i++) { kd[i] = row[i]; ki[i] = i; }

    float max_d = kd[0]; int max_pos = 0;
    for (int i = 1; i < k; i++) if (kd[i] > max_d) { max_d = kd[i]; max_pos = i; }

    // Duyệt dọc trên toàn bộ hàng ngang (toàn bộ điểm Train của Test hiện hành) để tìm ra top K.
    for (int j = k; j < n_train; j++) {
        // NÚT THẮT HIỆU NĂNG 2: Mảng row[j] được gọi thông qua VRAM (Global Memory) thay vì Registers.
        if (row[j] < max_d) { 
            kd[max_pos] = row[j]; ki[max_pos] = j;
            max_d = kd[0]; max_pos = 0;
            for (int i = 1; i < k; i++) if (kd[i] > max_d) { max_d = kd[i]; max_pos = i; }
        }
    }

    int cnt[2] = {0, 0};
    for (int i = 0; i < k; i++) { int lbl = d_ytr[ki[i]]; if (lbl == 0 || lbl == 1) cnt[lbl]++; }
    d_pred[tid] = (cnt[1] > cnt[0]) ? 1 : 0;
}

int main(int argc, char **argv) {
    int n_train = (argc > 1) ? atoi(argv[1]) : 220000;
    int n_test = (argc > 2) ? atoi(argv[2]) : 50000;
    int k = (argc > 3) ? atoi(argv[3]) : 5;
    float *X_train = (float *)malloc(n_train * N_FEATURES * sizeof(float));
    int   *y_train = (int   *)malloc(n_train * sizeof(int));
    float *X_test  = (float *)malloc(n_test * N_FEATURES * sizeof(float));
    int   *y_test  = (int   *)malloc(n_test * sizeof(int));
    int   *pred_v2 = (int  *)malloc(n_test * sizeof(int));

    load_csv("../data/credit_train.csv", X_train, y_train, n_train, N_FEATURES, CSV_TOTAL_COLS);
    load_csv("../data/credit_test.csv", X_test, y_test, n_test, N_FEATURES, CSV_TOTAL_COLS);

    // Xây dựng giới hạn (Chunk Limits) - Cơ chế "Batching" phân bổ bộ nhớ linh hoạt.
    // Nếu card đồ họa có N GB, chương trình cần biết làm sao để nhét số điểm vừa đủ cho N GB.
    size_t bytes_per_test = (size_t)n_train * sizeof(float) + N_FEATURES * sizeof(float) + sizeof(int);
    size_t budget_user = (size_t)DIST_BUDGET_MB * 1024 * 1024;
    int chunk_size = (int)(budget_user / bytes_per_test);
    if (chunk_size > n_test) chunk_size = n_test;
    int n_chunks = (n_test + chunk_size - 1) / chunk_size;

    printf("Running CUDA v2 (chunk_size=%d pts/chunk, steps=%d)...\n", chunk_size, n_chunks);

    float *d_Xtr; int *d_ytr;
    CUDA_CHECK(cudaMalloc(&d_Xtr, n_train * N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ytr, n_train * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_Xtr, X_train, n_train * N_FEATURES * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ytr, y_train, n_train * sizeof(int), cudaMemcpyHostToDevice));

    // Tập ma trận VRAM d_Xte và d_dist được điều chỉnh quy mô liên tục dựa theo chu kỳ Chunk.
    float *d_Xte, *d_dist; int *d_pred;
    CUDA_CHECK(cudaMalloc(&d_Xte, chunk_size * N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dist, (size_t)chunk_size * n_train * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pred, chunk_size * sizeof(int)));

    cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float total_ms = 0.0f;

    // TIẾN TRÌNH XỬ LÝ (CHUNKING) KÉO DÀI THEO TỪNG CHU KỲ (STEPS)
    for (int start = 0; start < n_test; start += chunk_size) {
        int this_chunk = (start + chunk_size > n_test) ? n_test - start : chunk_size;
        
        // [1] Tiến hành đẩy khối điểm Test của Chunk (lô dữ liệu) đó lên bộ nhớ VRAM.
        CUDA_CHECK(cudaMemcpy(d_Xte, X_test + start * N_FEATURES, this_chunk * N_FEATURES * sizeof(float), cudaMemcpyHostToDevice));

        dim3 block2d(TILE_DIM, TILE_DIM);
        dim3 grid2d((n_train + TILE_DIM - 1) / TILE_DIM, (this_chunk + TILE_DIM - 1) / TILE_DIM);
        int grid1d = (this_chunk + BLOCK_1D - 1) / BLOCK_1D;

        cudaEventRecord(ev0);
        // [2] Thực thi KERNEL A: Tính toán đổ dữ liệu vào toàn bộ biến d_dist của 2D Grid.
        compute_dist_matrix<<<grid2d, block2d>>>(d_Xtr, d_Xte, d_dist, n_train, this_chunk, N_FEATURES);
        // [3] Thực thi KERNEL B: Chờ Kernel A điền xong ma trận, đọc từ d_dist rút bộ lọc K từ 1D Grid.
        knn_select_from_dist_matrix<<<grid1d, BLOCK_1D>>>(d_dist, d_ytr, n_train, this_chunk, k, d_pred);
        cudaEventRecord(ev1); cudaEventSynchronize(ev1);
        
        float chunk_ms = 0.0f; cudaEventElapsedTime(&chunk_ms, ev0, ev1);
        total_ms += chunk_ms;

        // [4] Lưu lại kết quả số liệu phân tích của điểm Test nằm trong lô Chunk đó xuống RAM CPU.
        CUDA_CHECK(cudaMemcpy(pred_v2 + start, d_pred, this_chunk * sizeof(int), cudaMemcpyDeviceToHost));
    }

    int ok = 0; for (int i = 0; i < n_test; i++) ok +=(pred_v2[i] == y_test[i]);
    printf("Time = %.4f s | Accuracy = %.2f%%\n", total_ms / 1000.0, 100.0f * ok / n_test);

    cudaFree(d_Xtr); cudaFree(d_ytr); cudaFree(d_Xte); cudaFree(d_dist); cudaFree(d_pred);
    return 0;
}
