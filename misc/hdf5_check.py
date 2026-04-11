import h5py

def print_h5_structure(name, obj):
    print(f"路径: {name}")
    if isinstance(obj, h5py.Dataset):
        print(f"  类型: Dataset")
        print(f"  形状: {obj.shape}")
        print(f"  数据类型: {obj.dtype}")
    elif isinstance(obj, h5py.Group):
        print(f"  类型: Group")
    
    if obj.attrs:
        print("  属性:")
        for key, value in obj.attrs.items():
            print(f"    {key}: {value}")
    print("-" * 40)

def explore_hdf5(file_path):
    with h5py.File(file_path, 'r') as f:
        print(f"正在读取文件: .{file_path[-7:]}")
        f.visititems(print_h5_structure)

# 示例调用
file_path = '/sda1/yanghuoshan/tmp/datasets_hdf5/airway/train/ex1.h5'
explore_hdf5(file_path)
