import os
import subprocess
import matplotlib.pyplot as plt
import pandas as pd

def compile_cuda():
    print("Đang biên dịch lại các file C/C++ CUDA...")
    subprocess.run(["nvcc", "../CUDA/knn_seq.cu", "-o", "knn_seq", "-O3"], check=True)
    subprocess.run(["nvcc", "../CUDA/knn_v1.cu", "-o", "knn_v1", "-O3"], check=True)
    subprocess.run(["nvcc", "../CUDA/knn_v2.cu", "-o", "knn_v2", "-O3"], check=True)
    print("Biên dịch hoàn tất!\n")

def get_time(executable, n_train, n_test, k):
    cmd = [f"./{executable}", str(n_train), str(n_test), str(k)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if "Time =" in line:
            # Tách chuỗi để lấy số giây: "Time = 0.4501 s | "
            time_str = line.split("Time =")[1].split("s")[0].strip()
            return float(time_str)
    return 0.0

if __name__ == "__main__":
    compile_cuda()

    # THỐNG KÊ 1: Scalability Test 
    # Cố định K=5, Test=50000, nhưng thay đổi Train Size để xem độ trễ mô hình
    n_test = 50000
    k = 5
    data_records = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000,
                    10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 
                    100000, 150000, 200000, 227844]

    seq_times = []
    v1_times = []
    v2_times = []

    print(f"--- BẮT ĐẦU CHẠY THỐNG KÊ (n_test={n_test}, k={k}) ---")
    for rec in data_records:
        print(f"Đang xử lý n_train = {rec} bản ghi...")
        seq_times.append(get_time("knn_seq", rec, n_test, k))
        v1_times.append(get_time("knn_v1", rec, n_test, k))
        v2_times.append(get_time("knn_v2", rec, n_test, k))

    # 1. Lưu bảng ra CSV
    df = pd.DataFrame({
        'Dataset Size': data_records,
        'CPU Sequential': seq_times,
        'CUDA v1 (Registers)': v1_times,
        'CUDA v2 (Distance Matrix)': v2_times
    })
    # Thêm cột Speedup để tính % tăng tốc của GPU V1 so với CPU
    df['Speedup (CPU / V1)'] = (df['CPU Sequential'] / df['CUDA v1 (Registers)']).round().astype(int)
    # Thêm cột Speedup để tính % tăng tốc của GPU V2 so với CPU
    df['Speedup (CPU / V2)'] = (df['CPU Sequential'] / df['CUDA v2 (Distance Matrix)']).round().astype(int)
    df.to_csv("stat1_scalability_results.csv", index=False)
    print("\n=> Đã lưu file kết quả: stat1_scalability_results.csv")
    print(df)

    # 2. Vẽ biểu đồ (Line chart)
    plt.figure(figsize=(10, 6))
    plt.plot(df['Dataset Size'], df['CPU Sequential'], marker='o', color='green', label='CPU Sequential')
    plt.plot(df['Dataset Size'], df['CUDA v1 (Registers)'], marker='x', color='red', label='CUDA v1 (Fastest)')
    plt.plot(df['Dataset Size'], df['CUDA v2 (Distance Matrix)'], marker='s', color='blue', label='CUDA v2 (Memory-Heavy)')
    
    plt.xlabel('Số lượng bản ghi tập Train (Dataset Size)')
    plt.ylabel('Thời gian thực thi (Giây)')
    plt.title(f'Độ trễ theo quy mô tập dữ liệu (n_test={n_test}, k={k})')
    plt.legend()
    plt.grid(True)
    plt.savefig("stat1_scalability_chart.png")
    print("=> Đã lưu biểu đồ: stat1_scalability_chart.png")