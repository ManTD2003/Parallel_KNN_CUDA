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
            time_str = line.split("Time =")[1].split("s")[0].strip()
            return float(time_str)
    return 0.0

if __name__ == "__main__":
    compile_cuda()
    # Đảm bảo bạn đã biên dịch C++ qua script Thống kê 1 trước đó.

    # THỐNG KÊ 2: K-Value Test 
    # Cố định n_train=220000, n_test=5000, nhưng thay đổi chỉ số K (phải <= 31 vì K_MAX = 31)
    n_train = 220000
    n_test = 50000
    k_values = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]

    seq_times = []
    v1_times = []
    v2_times = []

    print(f"--- BẮT ĐẦU CHẠY THỐNG KÊ 2 (Fixed n_train={n_train}, n_test={n_test}) ---")
    for kv in k_values:
        print(f"Đang xử lý k tìm kiếm = {kv} ...")
        seq_times.append(get_time("knn_seq", n_train, n_test, kv))
        v1_times.append(get_time("knn_v1", n_train, n_test, kv))
        v2_times.append(get_time("knn_v2", n_train, n_test, kv))

    # 1. Lưu bảng ra CSV
    df = pd.DataFrame({
        'K Neighbors': k_values,
        'CPU Sequential': seq_times,
        'CUDA v1 (Registers)': v1_times,
        'CUDA v2 (Distance Matrix)': v2_times
    })
    
    df['Speedup (CPU / V1)'] = (df['CPU Sequential'] / df['CUDA v1 (Registers)']).round().astype(int)
    df['Speedup (CPU / V2)'] = (df['CPU Sequential'] / df['CUDA v2 (Distance Matrix)']).round().astype(int)
    df.to_csv("stat2_kvalue_results.csv", index=False)
    print("\n=> Đã lưu file kết quả: stat2_kvalue_results.csv")
    print(df)

    # 2. Vẽ biểu đồ (Line chart)
    plt.figure(figsize=(10, 6))
    plt.plot(df['K Neighbors'], df['CPU Sequential'], marker='o', color='green', label='CPU Sequential')
    plt.plot(df['K Neighbors'], df['CUDA v1 (Registers)'], marker='x', color='red', label='CUDA v1')
    plt.plot(df['K Neighbors'], df['CUDA v2 (Distance Matrix)'], marker='s', color='blue', label='CUDA v2')
    
    plt.xlabel('Số lượng láng giềng k')
    plt.ylabel('Thời gian thực thi (Giây)')
    plt.title(f'Độ trễ dựa theo giá trị K (n_train={n_train}, n_test={n_test})')
    plt.legend()
    plt.grid(True)
    plt.savefig("stat2_kvalue_chart.png")
    print("=> Đã lưu biểu đồ: stat2_kvalue_chart.png")