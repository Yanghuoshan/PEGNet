import pickle

def read_dat_file(file_path):
    with open(file_path, "rb") as f:
        m_mesh = pickle.load(f)
        for k,v in m_mesh.items():
            print(k,' : ')
            for a in v:
                print(a.shape)


# 示例调用
file_path = '/sda1/yanghuoshan/tmp/datasets_hdf5/airway/train/ex34.h5_mmesh_layer_5.dat'
read_dat_file(file_path)
