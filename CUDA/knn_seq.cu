/*
 * knn_seq.cu - Thuật toán K-Nearest Neighbors chạy tuần tự (Sequential) trên CPU
 * ==================================================================================
 * LUỒNG HOẠT ĐỘNG:
 *   - Xử lý tuần tự: Một luồng (thread) duy nhất của CPU sẽ thực hiện toàn bộ các bước tính toán.
 *   - Vòng lặp chính: Lặp qua từng điểm dữ liệu trong tập kiểm tra (tập Test). Đối với mỗi 
 *     điểm Test, chương trình tiếp tục lặp qua toàn bộ các điểm trong tập huấn luyện (tập Train) 
 *     để tính khoảng cách (sử dụng khoảng cách Euclidean).
 *   - Tìm kiếm K láng giềng: Sau khi tính xong khoảng cách từ 1 điểm Test đến tất cả các 
 *     điểm Train, thuật toán "Sắp xếp chọn từng phần" (Partial Selection Sort) được sử dụng 
 *     để trích xuất ra K điểm có khoảng cách nhỏ nhất.
 *   - Dự đoán nhãn: Tiến hành đếm số lượng (Majority Vote) các nhãn của K láng giềng gần nhất 
 *     để đưa ra dự đoán nhãn cuối cùng cho điểm Test.
 * 
 * PHƯƠNG THỨC LƯU TRỮ:
 *   - Lưu trữ dữ liệu chuẩn: Toàn bộ tập dữ liệu (X_train, y_train, X_test, y_test) được lưu 
 *     vào bộ nhớ RAM chính (Host Memory) của máy tính.
 *   - Bộ nhớ phụ trợ: Quá trình tính toán cần cấp phát thêm 2 mảng động là `dists` (lưu khoảng cách) 
 *     và `indices` (lưu chỉ số gốc) với kích thước bằng tổng số điểm trong tập Train (n_train).
 * ==================================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define N_FEATURES   29
#define N_TRAIN_MAX  250001
#define N_TEST_MAX   50001
#define CSV_TOTAL_COLS 30

/* Hàm đọc file CSV */
static int load_csv(const char *path, float *X, int *y, int max_rows, int n_features, int total_cols) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[32768];
    if (!fgets(line, sizeof(line), f)) { fclose(f); return 0; }
    int row = 0;
    while (row < max_rows && fgets(line, sizeof(line), f)) {
        char *p = line, *end; float v = 0.0f; int col = 0;
        while (col < total_cols) {
            v = strtof(p, &end);
            if (end == p) break;
            if (col < n_features) X[row * n_features + col] = v;
            col++; p = end;
            if (*p == ',') p++; else if (*p == '\n' || *p == '\r' || *p == '\0') break;
        }
        y[row] = (int)v; row++;
    }
    fclose(f); return row;
}

/* K-NN Tuần tự CPU */
void knn_sequential(const float *X_train, const int *y_train, int n_train,
                    const float *X_test,  int n_test, int n_features, int k, int *predictions)
{
    // Cấp phát mảng động để lưu trữ trạng thái của khoảng cách và chỉ số.
    // Việc phải tạo mảng dung lượng bằng toàn bộ tập Train tiêu tốn bộ nhớ đáng kể.
    float *dists   = (float *)malloc(n_train * sizeof(float));
    int   *indices = (int   *)malloc(n_train * sizeof(int));

    // Bước 1: Duyệt tuần tự qua từng điểm trong tập Test
    for (int i = 0; i < n_test; i++) {
        const float *xt = X_test + i * n_features;

        // Bước 2: Tính toán khoảng cách Euclidean đến TOÀN BỘ các điểm Train
        for (int j = 0; j < n_train; j++) {
            const float *xr = X_train + j * n_features;
            float s = 0.0f;
            for (int f = 0; f < n_features; f++) {
                float d = xt[f] - xr[f];
                s += d * d;
            }
            dists[j]   = sqrtf(s);
            indices[j] = j;
        }

        // Bước 3: Tìm ra K điểm gần nhất (Sắp xếp chọn từng phần - Partial Selection Sort)
        // Nhằm tối ưu thời gian, thuật toán không sắp xếp toàn bộ dữ liệu mẫu, 
        // mà chỉ tìm và nhặt ra chính xác K láng giềng gần nhất lên đầu mảng.
        for (int ki = 0; ki < k; ki++) {
            int mi = ki;
            for (int j = ki + 1; j < n_train; j++)
                if (dists[j] < dists[mi]) mi = j;
            // Hoán vị phần tử nhỏ nhất tìm được lên vị trí đang xét
            float td = dists[ki]; dists[ki] = dists[mi]; dists[mi] = td;
            int   ti = indices[ki]; indices[ki] = indices[mi]; indices[mi] = ti;
        }

        // Bước 4: Đếm nhãn (Majority Vote) để dự đoán nhãn cuối cùng
        int cnt[2] = {0, 0};
        for (int ki = 0; ki < k; ki++) {
            int lbl = y_train[indices[ki]];
            if (lbl == 0 || lbl == 1) cnt[lbl]++;
        }
        predictions[i] = (cnt[1] > cnt[0]) ? 1 : 0;
    }

    free(dists);
    free(indices);
}

int main(int argc, char **argv) {
    int n_train = (argc > 1) ? atoi(argv[1]) : 220000;
    int n_test_max = (argc > 2) ? atoi(argv[2]) : 50000;
    int k = (argc > 3) ? atoi(argv[3]) : 5;

    float *X_train = (float *)malloc(n_train * N_FEATURES * sizeof(float));
    int   *y_train = (int   *)malloc(n_train * sizeof(int));
    float *X_test  = (float *)malloc(n_test_max * N_FEATURES * sizeof(float));
    int   *y_test  = (int   *)malloc(n_test_max * sizeof(int));
    int   *pred_seq = (int  *)malloc(n_test_max * sizeof(int));

    printf("Loading data...\n");
    n_train = load_csv("../data/credit_train.csv", X_train, y_train, n_train, N_FEATURES, CSV_TOTAL_COLS);
    int n_test = load_csv("../data/credit_test.csv", X_test,  y_test,  n_test_max, N_FEATURES, CSV_TOTAL_COLS);

    printf("Running Sequential CPU (n_train=%d, n_test=%d, k=%d)...\n", n_train, n_test, k);
    clock_t c0 = clock();
    knn_sequential(X_train, y_train, n_train, X_test, n_test, N_FEATURES, k, pred_seq);
    clock_t c1 = clock();
    
    double time_seq = (double)(c1 - c0) / CLOCKS_PER_SEC;
    int ok = 0; for (int i = 0; i < n_test; i++) ok +=(pred_seq[i] == y_test[i]);
    printf("Time = %.4f s | Accuracy = %.2f%%\n", time_seq, 100.0f * ok / n_test);

    free(X_train); free(y_train); free(X_test); free(y_test); free(pred_seq);
    return 0;
}
