import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import matplotlib
from matplotlib.animation import FuncAnimation
from scipy.interpolate import griddata
from matplotlib.tri import Triangulation
from scipy.spatial import Delaunay
import matplotlib.animation as animation
matplotlib.use('Agg')  # 使用无图形界面的渲染后端

def renderer(node_pos, flag_edges, save_path="mesh_render.png"):
    """
    绘制三维网格图形

    参数:
    - node_pos: numpy array, 形状 [N, 3]，每行是一个点的 (x, y, z) 坐标
    - flag_edges: numpy array, 形状 [2, E]，每列是一个边的两个端点索引
    """
    # 确保是 numpy 格式
    node_pos = np.array(node_pos)
    flag_edges = np.array(flag_edges)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制所有节点
    ax.scatter(node_pos[:, 0], node_pos[:, 1], node_pos[:, 2], c='b', s=5, label='Nodes')

    # 绘制所有边
    for i in range(flag_edges.shape[1]):
        start_idx, end_idx = flag_edges[:, i]
        start = node_pos[start_idx]
        end = node_pos[end_idx]
        xs, ys, zs = zip(start, end)
        ax.plot(xs, ys, zs, c='k', linewidth=0.2)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Mesh Rendering')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 图像已成功保存：{save_path}")



def renderer_animation(node_pos, flag_edges, velocity, save_path="mesh_animation.gif"):
    """
    绘制三维动图，每一帧显示不同时间步的速度热力图（不绘制边）

    参数:
    - node_pos: numpy array, 形状 [N, 3]，每行是一个点的 (x, y, z) 坐标
    - flag_edges: numpy array, 形状 [2, E]，每列是一个边的两个端点索引（虽然不使用，但保留参数）
    - velocity: numpy array, 形状 [time_steps, N, 3]，各时间步各顶点的速度
    - save_path: 动图保存路径（建议 .gif 或 .mp4）
    """
    node_pos = np.array(node_pos)
    velocity = np.array(velocity)
    time_steps = velocity.shape[0]
    
    # 计算每个时间步的速度大小
    speeds = np.linalg.norm(velocity, axis=2)  # 形状 [time_steps, N]
    
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    # 初始化散点图（颜色基于速度）
    sc = ax.scatter(
        node_pos[:, 0], 
        node_pos[:, 1], 
        node_pos[:, 2], 
        c=speeds[0],       # 初始使用第 0 时间步的速度
        cmap='viridis',    # 颜色映射
        s=20,
        vmin=speeds.min(), # 固定颜色范围
        vmax=speeds.max()
    )
    
    # 添加颜色条
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5)
    cbar.set_label('Velocity Magnitude')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Velocity Heatmap Animation')
    
    # 更新函数（用于动画）
    def update(frame):
        sc.set_array(speeds[frame])  # 更新颜色数据
        ax.set_title(f'3D Velocity Heatmap (Frame {frame}/{time_steps})')
        return sc,
    
    # 创建动画
    ani = FuncAnimation(
        fig, 
        update, 
        frames=time_steps, 
        interval=100,  # 每帧间隔（毫秒）
        blit=False
    )
    
    # 保存为 GIF（需要 pillow 库）
    ani.save(save_path, writer='pillow', fps=10, dpi=100)
    plt.close()
    print(f"✅ 动图已成功保存：{save_path}")


def renderer_animation_slice_auto_faces(node_pos, flag_edges, velocity, save_path="mesh_faces_animation.gif", min=None, max=None):
    """
    在z=-0.30截面上插值生成速度热力图动画
    """
    node_pos = np.array(node_pos)
    flag_edges = np.array(flag_edges)
    
    z_slice = -0.29
    threshold = 0.001  # 截面厚度
    
    # 提取截面点
    mask = np.abs(node_pos[:, 2] - z_slice) < threshold
    proj_pos = node_pos[mask]
    x = proj_pos[:, 0]
    y = proj_pos[:, 1]

    # 计算每一帧的速度模长
    speed = np.linalg.norm(velocity[:, mask, :], axis=2)  # [T, N_slice]
    if max is not None:
        vmin = min
        vmax = max
    else:
        vmin, vmax = speed.min(), speed.max()

    # 创建规则网格
    xi = np.linspace(x.min(), x.max(), 300)
    yi = np.linspace(y.min(), y.max(), 300)
    Xi, Yi = np.meshgrid(xi, yi)

    # 初始化图像
    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(np.zeros_like(Xi), extent=(xi.min(), xi.max(), yi.min(), yi.max()),
                        origin='lower', cmap='jet', vmin=vmin, vmax=vmax, aspect='auto')
    
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Velocity Magnitude on z={:.2f} plane".format(z_slice))
    cbar = plt.colorbar(heatmap, ax=ax)
    cbar.set_label("Velocity Magnitude")

    # 更新函数
    def update(frame):
        grid_val = griddata((x, y), speed[frame], (Xi, Yi), method='linear', fill_value=np.nan)
        heatmap.set_data(grid_val)
        ax.set_title(f"Time Step: {frame}")
        return [heatmap]

    ani = animation.FuncAnimation(fig, update, frames=velocity.shape[0], interval=100, blit=True)

    # 保存动画
    if save_path.endswith(".gif"):
        ani.save(save_path, writer='pillow', fps=15, dpi=100)
    elif save_path.endswith(".mp4"):
        ani.save(save_path, writer='ffmpeg', fps=15, dpi=100)
    else:
        raise ValueError("Unsupported save format. Use .gif or .mp4")

    plt.close()
    return vmin, vmax
# 示例调用（需要实际数据）
# renderer_animation(node_pos, flag_edges, velocity, "animation.gif")

def renderer_animation_slice_auto_faces_x(node_pos, flag_edges, velocity, save_path="mesh_faces_animation.gif", min=None, max=None):
    """
    在x=0截面上插值生成速度热力图动画
    """
    node_pos = np.array(node_pos)
    flag_edges = np.array(flag_edges)
    
    x_slice = 0.001  # 截面位置在x=0
    threshold = 0.001  # 截面厚度
    
    # 提取截面点
    mask = np.abs(node_pos[:, 0] - x_slice) < threshold  # 在x=0的截面上
    proj_pos = node_pos[mask]
    y = proj_pos[:, 1]
    z = proj_pos[:, 2]

    # 计算每一帧的速度模长
    speed = np.linalg.norm(velocity[:, mask, :], axis=2)  # [T, N_slice]
    if max is not None:
        vmin = min
        vmax = max
    else:
        vmin, vmax = speed.min(), speed.max()

    # 创建规则网格
    yi = np.linspace(y.min(), y.max(), 300)
    zi = np.linspace(z.min(), z.max(), 300)
    Yi, Zi = np.meshgrid(yi, zi)

    # 初始化图像
    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(np.zeros_like(Yi), extent=(yi.min(), yi.max(), zi.min(), zi.max()),
                        origin='lower', cmap='jet', vmin=vmin, vmax=vmax, aspect='auto')
    
    ax.set_xlabel("Y")
    ax.set_ylabel("Z")
    ax.set_title("Velocity Magnitude on x={:.2f} plane".format(x_slice))
    cbar = plt.colorbar(heatmap, ax=ax)
    cbar.set_label("Velocity Magnitude")

    # 更新函数
    def update(frame):
        grid_val = griddata((y, z), speed[frame], (Yi, Zi), method='linear', fill_value=np.nan)
        heatmap.set_data(grid_val)
        ax.set_title(f"Time Step: {frame}")
        return [heatmap]

    ani = animation.FuncAnimation(fig, update, frames=velocity.shape[0], interval=100, blit=True)

    # 保存动画
    if save_path.endswith(".gif"):
        ani.save(save_path, writer='pillow', fps=15, dpi=100)
    elif save_path.endswith(".mp4"):
        ani.save(save_path, writer='ffmpeg', fps=15, dpi=100)
    else:
        raise ValueError("Unsupported save format. Use .gif or .mp4")

    plt.close()
    return vmin, vmax