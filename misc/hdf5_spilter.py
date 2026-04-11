import h5py
import os

def split_hdf5_groups_flatten(input_file, output_dir):
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(input_file, 'r') as f:
        for group_name in f:
            group = f[group_name]
            output_path = os.path.join(output_dir, f"{group_name}.h5")

            with h5py.File(output_path, 'w') as out_f:
                # 遍历 group 内部的所有内容，并复制到根目录
                for sub_name in group:
                    source_path = f"{group_name}/{sub_name}"
                    f.copy(source_path, out_f, name=sub_name)

            print(f"已保存 group '{group_name}' 下的内容到: {output_path}")

# 示例调用
input_file = '/sda1/yanghuoshan/tmp/datasets_hdf5/new_airway/train/dataset.h5'
output_dir = '/sda1/yanghuoshan/tmp/datasets_hdf5/synthetic_airway_split/train'
split_hdf5_groups_flatten(input_file, output_dir)
