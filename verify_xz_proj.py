#Presented by KeJi
#Date : 2026-01-04

"""
验证C代码XZ投影输出与Python参考输出是否一致
"""

import os
import numpy as np

def Main():
    data_dir = os.path.join(os.path.dirname(__file__), 'mamba_data')
    
    # 加载Python参考输出
    ref_file = os.path.join(data_dir, 'xz_proj_ref.bin')
    if not os.path.exists(ref_file):
        print("Error: xz_proj_ref.bin not found. Run gen_xz_proj_ref.py first.")
        return
    
    ref_data = np.fromfile(ref_file, dtype=np.float32).reshape(1, 8, 64)
    
    # 加载C代码输出
    c_file = os.path.join(data_dir, 'xz_output.bin')
    if not os.path.exists(c_file):
        print("Error: xz_output.bin not found. Run test_xz_proj first.")
        return
    
    c_data = np.fromfile(c_file, dtype=np.float32).reshape(1, 8, 64)
    
    # 比较
    diff = np.abs(ref_data - c_data)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print("=== XZ Projection Verification ===\n")
    print(f"Python ref shape: {ref_data.shape}")
    print(f"C output shape: {c_data.shape}")
    print(f"\nMax difference: {max_diff:.10f}")
    print(f"Mean difference: {mean_diff:.10f}")
    
    # 判断是否通过
    TOLERANCE = 1e-5
    if max_diff < TOLERANCE:
        print(f"\n✓ PASS: Max diff ({max_diff:.2e}) < tolerance ({TOLERANCE:.0e})")
    else:
        print(f"\n✗ FAIL: Max diff ({max_diff:.2e}) >= tolerance ({TOLERANCE:.0e})")
        print("\nFirst mismatch positions:")
        mismatch = np.where(diff > TOLERANCE)
        for i in range(min(5, len(mismatch[0]))):
            idx = (mismatch[0][i], mismatch[1][i], mismatch[2][i])
            print(f"  [{idx}]: ref={ref_data[idx]:.6f}, c={c_data[idx]:.6f}, diff={diff[idx]:.6f}")
    
    print("\n=== Sample Output (position 0) ===")
    print(f"Python ref: {ref_data[0, 0, :8]}...")
    print(f"C output:   {c_data[0, 0, :8]}...")

if __name__ == "__main__":
    Main()
