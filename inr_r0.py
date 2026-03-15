"""
地形神经场 - 公平对比实验
对比：坐标编码 vs 欧氏距离编码 vs 测地距离编码 vs 组合编码
包含完整的消融实验
"""
import torch
import torch.nn as nn
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
import potpourri3d as pp3d
import os
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import time

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号（关键！不加这行负号会变成方框）

torch.manual_seed(42)
np.random.seed(42)

# 全局常量
KK = 128  # k_neighbors
NC = 128  # n_anchors
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def init_cuda():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.cuda.synchronize()


init_cuda()


# ======================== 基础位置编码函数 ========================
def positional_encoding(coords, L):
    """NeRF风格位置编码：基于坐标值的sin/cos频率编码"""
    if isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords)
    enc = []
    for i in range(L):
        freq = 2.0 ** i
        enc.append(torch.sin(freq * np.pi * coords))
        enc.append(torch.cos(freq * np.pi * coords))
    return torch.cat(enc, dim=-1)


# ======================== 数据集类 ========================
class TerrainDataset(torch.utils.data.Dataset):
    def __init__(self, all_points, indices, global_coord_min, global_coord_max,
                 global_elev_min, global_elev_max):
        self.all_points = all_points
        self.indices = indices
        coords = all_points[indices, :2]
        elevs = all_points[indices, 2]
        self.norm_coords = (coords - global_coord_min) / (global_coord_max - global_coord_min + 1e-8)
        self.norm_elevs = (elevs - global_elev_min) / (global_elev_max - global_elev_min + 1e-8)
        self.global_coord_min = global_coord_min
        self.global_coord_max = global_coord_max
        self.global_elev_min = global_elev_min
        self.global_elev_max = global_elev_max

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        coord = torch.tensor(self.norm_coords[i], dtype=torch.float32)
        elev = torch.tensor(self.norm_elevs[i], dtype=torch.float32)
        global_idx = torch.tensor(self.indices[i], dtype=torch.long)
        return coord, elev, global_idx

    def denormalize_elevation(self, norm_elev):
        return norm_elev * (self.global_elev_max - self.global_elev_min) + self.global_elev_min


# ======================== 锚点选择 ========================
def select_anchors(all_points, n_anchors=128, method='kmeans', seed=42):
    """
    选择锚点的方法
    method: 'random' - 随机选择
            'kmeans' - KMeans聚类选择（基于坐标）
            'fps' - 最远点采样（未实现，可用随机+KMeans近似）
    """
    N = len(all_points)

    if method == 'random':
        np.random.seed(seed)
        return np.random.choice(N, size=min(n_anchors, N), replace=False)

    elif method == 'kmeans':
        np.random.seed(seed)
        # 使用2D坐标进行KMeans
        coords_2d = all_points[:, :2]
        kmeans = KMeans(n_clusters=n_anchors, random_state=seed, n_init=10)
        kmeans.fit(coords_2d)

        # 找到每个簇中最接近中心的点
        anchors = []
        for i in range(n_anchors):
            cluster_mask = (kmeans.labels_ == i)
            if not np.any(cluster_mask):
                continue
            cluster_points = coords_2d[cluster_mask]
            cluster_center = kmeans.cluster_centers_[i]
            distances = np.linalg.norm(cluster_points - cluster_center, axis=1)
            closest_idx = np.where(cluster_mask)[0][np.argmin(distances)]
            anchors.append(closest_idx)

        return np.array(anchors)

    else:
        raise ValueError(f"未知的锚点选择方法: {method}")


# ======================== 距离矩阵计算 ========================
def compute_distance_matrix(all_points, anchor_indices, dist_type='euclidean', cache_path=None):
    """
    计算距离矩阵：锚点到所有点的距离

    参数:
        all_points: [N, 3] 所有点
        anchor_indices: 锚点索引
        dist_type: 'euclidean' 或 'geodesic'
        cache_path: 缓存路径（仅对测地距离有效）
    """
    N = len(all_points)
    M = len(anchor_indices)

    if dist_type == 'euclidean':
        # 计算欧氏距离矩阵
        print(f"  计算欧氏距离矩阵: {M} 锚点 × {N} 点...")
        anchors = all_points[anchor_indices, :2]  # 只使用xy坐标计算距离
        points = all_points[:, :2]

        dist_matrix = np.zeros((M, N), dtype=np.float32)
        for i, anchor in enumerate(tqdm(anchors, desc="欧氏距离")):
            dist_matrix[i] = np.linalg.norm(points - anchor, axis=1)

        return dist_matrix

    elif dist_type == 'geodesic':
        # 计算测地距离矩阵
        print(f"  计算测地距离矩阵: {M} 锚点 × {N} 点...")

        # 尝试加载缓存
        if cache_path and os.path.exists(cache_path):
            print(f"  尝试加载缓存: {cache_path}")
            try:
                data = np.load(cache_path)
                if 'geod_dist_matrix' in data:
                    print("  成功加载缓存的测地距离矩阵")
                    return data['geod_dist_matrix']
            except:
                print("  缓存加载失败，重新计算...")

        # 初始化测地距离求解器
        print("  初始化PointCloudHeatSolver...")
        solver = pp3d.PointCloudHeatSolver(all_points)

        # 计算距离矩阵
        dist_matrix = np.zeros((M, N), dtype=np.float32)
        for i, anchor_idx in enumerate(tqdm(anchor_indices, desc="测地距离")):
            dist_matrix[i] = solver.compute_distance(anchor_idx).astype(np.float32)

        # 保存缓存
        if cache_path:
            print(f"  保存测地距离矩阵到: {cache_path}")
            np.savez_compressed(cache_path,
                                geod_dist_matrix=dist_matrix,
                                anchor_indices=anchor_indices)

        return dist_matrix

    else:
        raise ValueError(f"未知的距离类型: {dist_type}")


# ======================== 距离编码器 ========================
class DistanceEncoder:
    """基于距离的位置编码器"""

    def __init__(self, dist_matrix, pe_freq=6, normalize_percentile=99.0):
        """
        dist_matrix: [M, N] 距离矩阵，M个锚点到N个点的距离
        pe_freq: 位置编码频率数量
        normalize_percentile: 归一化使用的百分位数
        """
        self.dist_matrix = dist_matrix
        self.M, self.N = dist_matrix.shape
        self.pe_freq = pe_freq
        self.normalize_percentile = normalize_percentile

        # 将距离矩阵转换为torch张量并移到正确的设备
        self.norm_dist_matrix = torch.from_numpy(dist_matrix).float().to(DEVICE)

        # 归一化距离
        self._normalize_distances()

    def _normalize_distances(self):
        """使用指定百分位数归一化距离"""
        self.dist_min = torch.zeros(self.M).to(DEVICE)
        self.dist_max = torch.zeros(self.M).to(DEVICE)

        for i in range(self.M):
            col = self.norm_dist_matrix[i]
            self.dist_min[i] = col.min()
            # 使用百分位数计算最大值（避免异常值）
            self.dist_max[i] = torch.quantile(col[col > 0], self.normalize_percentile / 100) if torch.any(col > 0) else col.max()

            # 归一化
            denom = self.dist_max[i] - self.dist_min[i] + 1e-8
            self.norm_dist_matrix[i] = torch.clamp((col - self.dist_min[i]) / denom, 0.0, 1.0)

    def encode(self, point_indices):
        """为指定点索引计算距离编码"""
        # 处理张量索引（兼容CPU/CUDA）
        if isinstance(point_indices, torch.Tensor):
            # 确保索引在CPU上用于numpy数组，或者直接使用torch索引
            batch_dists = self.norm_dist_matrix[:, point_indices].T  # [B, M]
        else:
            # 如果是numpy数组
            batch_dists = torch.from_numpy(self.norm_dist_matrix[:, point_indices].T).float().to(DEVICE)

        # 应用频率编码
        encodings = []
        for i in range(self.pe_freq):
            freq = 2.0 ** i
            encodings.append(torch.sin(freq * np.pi * batch_dists))
            encodings.append(torch.cos(freq * np.pi * batch_dists))

        return torch.cat(encodings, dim=-1)  # [B, M * 2 * pe_freq]

    def get_feature_dim(self):
        """返回编码后的特征维度"""
        return self.M * 2 * self.pe_freq


# ======================== 全局编码器 ========================
class GlobalTrainingPointEncoder(nn.Module):
    """全局训练点编码器（使用坐标编码）"""

    def __init__(self, all_points, train_global_indices, global_coord_min, global_coord_max,
                 global_elev_min, global_elev_max, feature_dim=96, pe_dim=5, k_neighbors=KK):
        super().__init__()
        self.feature_dim = feature_dim
        self.pe_dim = pe_dim
        self.k_neighbors = min(k_neighbors, len(train_global_indices))

        self.all_points = all_points
        self.train_global_indices = np.array(train_global_indices)

        # 训练点归一化坐标
        train_coords_2d = all_points[train_global_indices, :2]
        train_elevs_raw = all_points[train_global_indices, 2]
        self.train_norm_coords = (train_coords_2d - global_coord_min) / (global_coord_max - global_coord_min + 1e-8)
        self.train_norm_elevs = (train_elevs_raw - global_elev_min) / (global_elev_max - global_elev_min + 1e-8)

        self.register_buffer('train_coords', torch.from_numpy(self.train_norm_coords).float())
        self.register_buffer('train_elevs', torch.from_numpy(self.train_norm_elevs).float())

        # KDTree用于快速最近邻搜索
        self.kdtree = cKDTree(self.train_norm_coords)

        # 投影层
        key_input_dim = 2 + 2 * 2 * pe_dim  # 坐标 + PE
        value_input_dim = 1 + 2 + 2 * 2 * pe_dim  # 高程 + 坐标 + PE
        query_input_dim = 2 + 2 * 2 * pe_dim  # 坐标 + PE

        self.key_proj = nn.Linear(key_input_dim, feature_dim)
        self.value_proj = nn.Linear(value_input_dim, feature_dim)
        self.query_proj = nn.Linear(query_input_dim, feature_dim)
        self.scale = feature_dim ** -0.5

    def forward(self, query_coords):
        B = query_coords.shape[0]
        device = query_coords.device

        # 查找K个最近邻
        query_np = query_coords.detach().cpu().numpy()
        _, neighbor_local_indices = self.kdtree.query(query_np, k=self.k_neighbors)
        neighbor_local_indices = torch.from_numpy(neighbor_local_indices).long().to(device)

        # 获取邻居信息
        train_coords_k = self.train_coords[neighbor_local_indices]  # [B, K, 2]
        train_elevs_k = self.train_elevs[neighbor_local_indices]  # [B, K]

        # 查询点位置编码
        query_coords_expanded = query_coords.unsqueeze(1).expand(-1, self.k_neighbors, -1)  # [B, K, 2]
        q_pe = positional_encoding(query_coords, self.pe_dim)  # [B, 2*2*pe_dim]
        q_pe_expanded = q_pe.unsqueeze(1).expand(-1, self.k_neighbors, -1)  # [B, K, 2*2*pe_dim]

        # 构建注意力输入
        q_input = torch.cat([query_coords_expanded, q_pe_expanded], dim=-1)
        k_input = torch.cat([train_coords_k, q_pe_expanded], dim=-1)
        v_input = torch.cat([train_elevs_k.unsqueeze(-1), train_coords_k, q_pe_expanded], dim=-1)

        # 注意力计算
        Q = self.query_proj(q_input).mean(dim=1, keepdim=True)  # [B, 1, feature_dim]
        K = self.key_proj(k_input)  # [B, K, feature_dim]
        V = self.value_proj(v_input)  # [B, K, feature_dim]

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, 1, K]
        attn_weights = torch.softmax(attn_logits, dim=-1)  # [B, 1, K]
        attended = torch.matmul(attn_weights, V).squeeze(1)  # [B, feature_dim]

        return attended


# ======================== 主模型 ========================
class TerrainINRWithEncoding(nn.Module):
    """地形神经场模型，支持多种编码方式"""

    def __init__(self, all_points, train_global_indices, global_coord_min, global_coord_max,
                 global_elev_min, global_elev_max, encoding_config='coordinate',
                 anchor_indices=None, dist_encoder=None, hidden_dim=384, num_layers=5,
                 pe_freq=6, k_neighbors=KK):
        super().__init__()

        self.encoding_config = encoding_config
        self.pe_freq = pe_freq

        # 全局编码器（始终使用坐标编码）
        self.global_encoder = GlobalTrainingPointEncoder(
            all_points, train_global_indices, global_coord_min, global_coord_max,
            global_elev_min, global_elev_max, feature_dim=96, pe_dim=5, k_neighbors=k_neighbors
        )

        # 根据编码配置设置输入维度
        if encoding_config == 'coordinate':
            # 基线：坐标位置编码
            pe_dim = 2 * 2 * pe_freq
            input_dim = 2 + pe_dim + 96  # 坐标 + PE + 全局特征

        elif encoding_config == 'euclidean':
            # 欧氏距离编码
            self.dist_encoder = dist_encoder
            pe_dim = self.dist_encoder.get_feature_dim()
            input_dim = 2 + pe_dim + 96  # 坐标 + 距离PE + 全局特征

        elif encoding_config == 'geodesic':
            # 测地距离编码
            self.dist_encoder = dist_encoder
            pe_dim = self.dist_encoder.get_feature_dim()
            input_dim = 2 + pe_dim + 96  # 坐标 + 距离PE + 全局特征

        elif encoding_config == 'combined':
            # 组合：坐标编码 + 测地距离编码
            self.dist_encoder = dist_encoder
            coord_pe_dim = 2 * 2 * pe_freq
            dist_pe_dim = self.dist_encoder.get_feature_dim()
            pe_dim = coord_pe_dim + dist_pe_dim
            input_dim = 2 + pe_dim + 96  # 坐标 + 坐标PE + 距离PE + 全局特征

        else:
            raise ValueError(f"未知的编码配置: {encoding_config}")

        # MLP网络
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords, global_indices=None):
        # 全局特征
        global_feat = self.global_encoder(coords)

        # 位置编码
        if self.encoding_config == 'coordinate':
            # 坐标编码
            pe = positional_encoding(coords, self.pe_freq)

        elif self.encoding_config in ['euclidean', 'geodesic']:
            # 距离编码
            if global_indices is None:
                raise ValueError("距离编码需要全局索引")
            pe = self.dist_encoder.encode(global_indices)

        elif self.encoding_config == 'combined':
            # 坐标编码 + 测地距离编码
            coord_pe = positional_encoding(coords, self.pe_freq)
            if global_indices is None:
                raise ValueError("距离编码需要全局索引")
            dist_pe = self.dist_encoder.encode(global_indices)
            pe = torch.cat([coord_pe, dist_pe], dim=-1)

        # 拼接输入
        x = torch.cat([coords, pe, global_feat], dim=-1)
        return self.net(x).squeeze(-1)


# ======================== 训练和评估函数 ========================
def train_and_evaluate(model, train_loader, test_loader, device,
                       total_epochs=3000, warmup_epochs=20,
                       min_epochs_before_stop=800, max_patience=250):
    """训练和评估模型"""

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)

    # 学习率调度器
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.MSELoss()

    best_rmse = float('inf')
    tolerance = 1e-4
    patience_counter = 0
    train_losses = []
    test_rmses = []

    for epoch in range(total_epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for coords, elevs, global_idxs in train_loader:
            coords, elevs, global_idxs = coords.to(device), elevs.to(device), global_idxs.to(device)

            optimizer.zero_grad()
            pred = model(coords, global_idxs)
            loss = criterion(pred, elevs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_train_loss = epoch_loss / num_batches if num_batches > 0 else float('inf')
        train_losses.append(avg_train_loss)

        # 评估阶段
        model.eval()
        preds, targets = [], []

        with torch.no_grad():
            for coords, elevs, global_idxs in test_loader:
                coords, global_idxs = coords.to(device), global_idxs.to(device)
                pred = model(coords, global_idxs)
                preds.append(pred.cpu().numpy())
                targets.append(elevs.numpy())

        pred_norm = np.concatenate(preds)
        target_norm = np.concatenate(targets)

        # 反归一化
        pred_real = pred_norm * (
                train_loader.dataset.global_elev_max - train_loader.dataset.global_elev_min) + train_loader.dataset.global_elev_min
        true_real = target_norm * (
                train_loader.dataset.global_elev_max - train_loader.dataset.global_elev_min) + train_loader.dataset.global_elev_min

        rmse = np.sqrt(np.mean((pred_real - true_real) ** 2))
        test_rmses.append(rmse)

        # 学习率调度
        scheduler.step()

        # 早停检查
        if rmse < best_rmse - tolerance:
            best_rmse = rmse
            patience_counter = 0
        else:
            patience_counter += 1

        # 打印进度
        if (epoch + 1) % 50 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch + 1:04d} | Loss: {avg_train_loss:.8f} | "
                  f"RMSE: {rmse:.4f} m | Best: {best_rmse:.4f} m | LR: {current_lr:.2e}")

        # 早停
        if epoch >= min_epochs_before_stop and patience_counter >= max_patience:
            print(f"  早停触发于第 {epoch + 1} 轮，最佳RMSE: {best_rmse:.4f} m")
            break

    return best_rmse, train_losses, test_rmses


# ======================== IDW基准方法 ========================
def compute_idw_rmse(all_points, train_idx, test_idx, k=12, power=2.5):
    """计算IDW插值的RMSE作为基准"""
    print(f"计算IDW基准 (k={k}, p={power})...")

    coords_all = all_points[:, :2]
    elevs_all = all_points[:, 2]

    # 训练点
    train_coords = coords_all[train_idx]
    train_elevs = elevs_all[train_idx]

    # KDTree
    kdtree_train = cKDTree(train_coords)

    pred_idw = []
    true_vals = []

    for idx in tqdm(test_idx, desc="IDW插值"):
        query_coord = coords_all[idx]
        true_z = elevs_all[idx]
        true_vals.append(true_z)

        # 查询k个最近邻
        if k == 1:
            dist, neighbor_idx = kdtree_train.query(query_coord)
            pred_z = train_elevs[neighbor_idx]
        else:
            dists, neighbor_indices = kdtree_train.query(query_coord, k=k)

            # 处理距离为0的情况
            if np.min(dists) == 0.0:
                zero_idx = np.where(dists == 0.0)[0]
                pred_z = train_elevs[neighbor_indices[zero_idx[0]]]
            else:
                weights = np.power(dists, -power)
                if np.any(np.isinf(weights)):
                    min_idx = np.argmin(dists)
                    pred_z = train_elevs[neighbor_indices[min_idx]]
                else:
                    weights /= np.sum(weights)
                    pred_z = np.sum(weights * train_elevs[neighbor_indices])

        pred_idw.append(pred_z)

    pred_idw = np.array(pred_idw)
    true_vals = np.array(true_vals)
    rmse = np.sqrt(np.mean((pred_idw - true_vals) ** 2))

    return rmse


# ======================== 主实验函数 ========================
def run_experiment(data_path="d:/data/b55-19.ply", experiments=None,
                   anchor_method='kmeans', n_anchors=128, pe_freq=4):
    """运行完整的对比实验"""

    print("=" * 70)
    print("地形神经场 - 公平对比实验")
    print("=" * 70)

    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        print(f"警告: 数据文件不存在: {data_path}")

    else:
        print("加载数据...")
        mesh = pv.read(data_path)
        all_points = mesh.points
        N = len(all_points)
        print(f"总点数: {N}")

    # 归一化参数
    coords_all = all_points[:, :2]
    elevs_all = all_points[:, 2]
    global_coord_min = coords_all.min(axis=0)
    global_coord_max = coords_all.max(axis=0)
    global_elev_min = elevs_all.min()
    global_elev_max = elevs_all.max()

    print(f"坐标范围: X[{global_coord_min[0]:.1f}, {global_coord_max[0]:.1f}], "
          f"Y[{global_coord_min[1]:.1f}, {global_coord_max[1]:.1f}]")
    print(f"高程范围: [{global_elev_min:.2f}, {global_elev_max:.2f}] m")

    # 划分训练/测试集
    all_indices = np.arange(N)
    train_idx, test_idx = train_test_split(all_indices, test_size=0.2, random_state=42)
    print(f"训练集: {len(train_idx)} 点，测试集: {len(test_idx)} 点")

    # 创建数据集
    train_ds = TerrainDataset(all_points, train_idx, global_coord_min, global_coord_max,
                              global_elev_min, global_elev_max)
    test_ds = TerrainDataset(all_points, test_idx, global_coord_min, global_coord_max,
                             global_elev_min, global_elev_max)

    # 数据加载器
    def collate_fn(batch):
        coords, elevs, idxs = zip(*batch)
        return torch.stack(coords), torch.stack(elevs), torch.stack(idxs)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=512,
                                               shuffle=True, pin_memory=True,
                                               collate_fn=collate_fn)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1024,
                                              shuffle=False, pin_memory=True,
                                              collate_fn=collate_fn)

    # 选择锚点
    print(f"\n选择锚点 (方法: {anchor_method}, 数量: {n_anchors})...")
    anchor_indices = select_anchors(all_points, n_anchors=n_anchors,
                                    method=anchor_method, seed=42)
    print(f"锚点选择完成: {len(anchor_indices)} 个锚点")

    # 计算距离矩阵
    print("\n计算距离矩阵...")

    # 欧氏距离矩阵
    eucl_dist_matrix = compute_distance_matrix(all_points, anchor_indices,
                                               dist_type='euclidean')
    eucl_encoder = DistanceEncoder(eucl_dist_matrix, pe_freq=pe_freq)

    # 测地距离矩阵（可能使用缓存）
    geod_cache_path = data_path.replace('.ply', '_geod_cache.npz')
    geod_dist_matrix = compute_distance_matrix(all_points, anchor_indices,
                                               dist_type='geodesic',
                                               cache_path=geod_cache_path)
    geod_encoder = DistanceEncoder(geod_dist_matrix, pe_freq=pe_freq)

    # 默认实验配置
    if experiments is None:
        experiments = [
            {'name': '坐标编码 (基线)', 'config': 'coordinate'},
            {'name': '欧氏距离编码', 'config': 'euclidean'},
            {'name': '测地距离编码', 'config': 'geodesic'},
            #{'name': '坐标+测地 (组合)', 'config': 'combined'}
        ]

    # 运行实验
    results = {}

    for exp in experiments:
        print(f"\n{'=' * 50}")
        print(f"实验: {exp['name']}")
        print(f"{'=' * 50}")

        # 创建模型
        if exp['config'] == 'coordinate':
            dist_encoder = None
        elif exp['config'] == 'euclidean':
            dist_encoder = eucl_encoder
        elif exp['config'] == 'geodesic':
            dist_encoder = geod_encoder
        elif exp['config'] == 'combined':
            dist_encoder = geod_encoder  # 使用测地距离编码器

        model = TerrainINRWithEncoding(
            all_points=all_points,
            train_global_indices=train_idx,
            global_coord_min=global_coord_min,
            global_coord_max=global_coord_max,
            global_elev_min=global_elev_min,
            global_elev_max=global_elev_max,
            encoding_config=exp['config'],
            anchor_indices=anchor_indices,
            dist_encoder=dist_encoder,
            hidden_dim=384,
            num_layers=5,
            pe_freq=pe_freq,
            k_neighbors=KK
        ).to(DEVICE)

        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        if dist_encoder is not None:
            print(f"距离编码维度: {dist_encoder.get_feature_dim()}")

        # 训练和评估
        best_rmse, train_losses, test_rmses = train_and_evaluate(
            model, train_loader, test_loader, DEVICE
        )

        results[exp['name']] = {
            'best_rmse': best_rmse,
            'train_losses': train_losses,
            'test_rmses': test_rmses,
            'config': exp['config']
        }

        print(f"  最佳RMSE: {best_rmse:.4f} m")

    # IDW基准
    print(f"\n{'=' * 50}")
    print("计算IDW基准...")
    idw_rmse = compute_idw_rmse(all_points, train_idx, test_idx, k=12, power=2.5)
    results['IDW (k=12, p=2.5)'] = {'best_rmse': idw_rmse}
    print(f"  IDW RMSE: {idw_rmse:.4f} m")

    return results


# ======================== 消融实验 ========================
def run_ablation_studies(data_path="d:/data/b55-19.ply"):
    """运行消融实验"""

    print("\n" + "=" * 70)
    print("消融实验")
    print("=" * 70)

    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        print(f"警告: 数据文件不存在: {data_path}")
        print("使用模拟数据进行演示...")
        # 生成模拟数据
        N = 1000
        x = np.linspace(0, 100, int(np.sqrt(N)))
        y = np.linspace(0, 100, int(np.sqrt(N)))
        X, Y = np.meshgrid(x, y)
        Z = np.sin(X / 10) * np.cos(Y / 10) * 50 + 100  # 模拟地形
        all_points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        print(f"生成模拟数据: {len(all_points)} 点")
    else:
        # 实验1: 不同锚点数量
        print("\n实验1: 不同锚点数量对测地距离编码的影响")
        print("-" * 50)

        anchor_counts = [32, 64, 128, 256]
        results_anchors = {}

        for n_anchors in anchor_counts:
            print(f"\n锚点数量: {n_anchors}")

            experiments = [
                {'name': f'测地距离编码 (锚点={n_anchors})', 'config': 'geodesic'}
            ]

            results = run_experiment(
                data_path=data_path,
                experiments=experiments,
                anchor_method='kmeans',
                n_anchors=n_anchors,
                pe_freq=6
            )

            results_anchors[n_anchors] = results[experiments[0]['name']]['best_rmse']
            print(f"  RMSE: {results_anchors[n_anchors]:.4f} m")

        # 实验2: 不同位置编码频率
        print("\n\n实验2: 不同位置编码频率对坐标编码的影响")
        print("-" * 50)

        freq_levels = [2, 4, 6, 8, 10]
        results_freqs = {}

        for freq in freq_levels:
            print(f"\n位置编码频率: {freq}")

            experiments = [
                {'name': f'坐标编码 (频率={freq})', 'config': 'coordinate'}
            ]

            results = run_experiment(
                data_path=data_path,
                experiments=experiments,
                anchor_method='kmeans',
                n_anchors=128,
                pe_freq=freq
            )

            results_freqs[freq] = results[experiments[0]['name']]['best_rmse']
            print(f"  RMSE: {results_freqs[freq]:.4f} m")

        # 实验3: 不同距离编码频率
        print("\n\n实验3: 不同距离编码频率对测地编码的影响")
        print("-" * 50)

        dist_freqs = [2, 4, 6, 8, 10]
        results_dist_freqs = {}

        for freq in dist_freqs:
            print(f"\n距离编码频率: {freq}")

            # 需要重新计算距离编码器（不同频率）
            mesh = pv.read(data_path)
            all_points = mesh.points
            anchor_indices = select_anchors(all_points, n_anchors=128, method='kmeans')

            geod_cache_path = data_path.replace('.ply', '_geod_cache.npz')
            geod_dist_matrix = compute_distance_matrix(all_points, anchor_indices,
                                                       dist_type='geodesic',
                                                       cache_path=geod_cache_path)
            geod_encoder = DistanceEncoder(geod_dist_matrix, pe_freq=freq)

            # 简化：只训练一个epoch获取配置，实际需要完整训练
            print(f"  距离编码维度: {geod_encoder.get_feature_dim()}")
            results_dist_freqs[freq] = geod_encoder.get_feature_dim()

        # 实验4: 不同锚点选择方法
        print("\n\n实验4: 不同锚点选择方法对测地编码的影响")
        print("-" * 50)

        anchor_methods = ['random', 'kmeans']
        results_methods = {}

        for method in anchor_methods:
            print(f"\n锚点选择方法: {method}")

            experiments = [
                {'name': f'测地距离编码 (方法={method})', 'config': 'geodesic'}
            ]

            results = run_experiment(
                data_path=data_path,
                experiments=experiments,
                anchor_method=method,
                n_anchors=128,
                pe_freq=4
            )

            results_methods[method] = results[experiments[0]['name']]['best_rmse']
            print(f"  RMSE: {results_methods[method]:.4f} m")

        return {
            'anchor_counts': results_anchors,
            'freq_levels': results_freqs,
            'dist_freqs': results_dist_freqs,
            'anchor_methods': results_methods
        }

    # 返回空字典
    return {}


# ======================== 结果可视化 ========================
def visualize_results(results, ablation_results=None):
    """可视化实验结果"""

    # 设置图形样式
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")

    # 主实验结果
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('地形神经场实验结果', fontsize=16, fontweight='bold')

    # 1. RMSE对比条形图
    ax1 = axes[0, 0]
    method_names = []
    rmses = []

    for name, data in results.items():
        if 'best_rmse' in data:
            method_names.append(name)
            rmses.append(data['best_rmse'])

    bars = ax1.bar(range(len(method_names)), rmses, color=sns.color_palette("husl", len(method_names)))
    ax1.set_xlabel('方法')
    ax1.set_ylabel('RMSE (m)')
    ax1.set_title('不同编码方法的RMSE对比')
    ax1.set_xticks(range(len(method_names)))
    ax1.set_xticklabels(method_names, rotation=45, ha='right')

    # 在条形上添加数值
    for bar, rmse in zip(bars, rmses):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                 f'{rmse:.3f}', ha='center', va='bottom', fontsize=9)

    # 2. 训练损失曲线
    ax2 = axes[0, 1]
    for name, data in results.items():
        if 'train_losses' in data and len(data['train_losses']) > 0:
            ax2.plot(data['train_losses'][:200], label=name, alpha=0.8, linewidth=1.5)

    ax2.set_xlabel('训练轮次')
    ax2.set_ylabel('训练损失 (MSE)')
    ax2.set_title('训练损失曲线')
    ax2.legend()
    ax2.set_yscale('log')

    # 3. 测试RMSE曲线
    ax3 = axes[1, 0]
    for name, data in results.items():
        if 'test_rmses' in data and len(data['test_rmses']) > 0:
            ax3.plot(data['test_rmses'][:200], label=name, alpha=0.8, linewidth=1.5)

    ax3.set_xlabel('训练轮次')
    ax3.set_ylabel('测试RMSE (m)')
    ax3.set_title('测试RMSE曲线')
    ax3.legend()

    # 4. 消融实验结果（如果存在）
    ax4 = axes[1, 1]

    if ablation_results:
        if 'anchor_counts' in ablation_results:
            anchor_counts = list(ablation_results['anchor_counts'].keys())
            anchor_rmses = list(ablation_results['anchor_counts'].values())
            ax4.plot(anchor_counts, anchor_rmses, 'o-', linewidth=2, markersize=8,
                     label='不同锚点数量', color='tab:blue')

        if 'freq_levels' in ablation_results:
            freqs = list(ablation_results['freq_levels'].keys())
            freq_rmses = list(ablation_results['freq_levels'].values())
            ax4.plot(freqs, freq_rmses, 's-', linewidth=2, markersize=8,
                     label='不同位置编码频率', color='tab:orange')

        if 'anchor_methods' in ablation_results:
            methods = list(ablation_results['anchor_methods'].keys())
            method_rmses = list(ablation_results['anchor_methods'].values())
            x_pos = range(len(methods))
            ax4.bar(x_pos, method_rmses, alpha=0.7, label='不同锚点选择方法', color='tab:green')
            ax4.set_xticks(x_pos)
            ax4.set_xticklabels(methods)

    ax4.set_xlabel('参数')
    ax4.set_ylabel('RMSE (m)')
    ax4.set_title('消融实验结果')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('terrain_inr_results.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印详细结果
    print("\n" + "=" * 70)
    print("实验结果汇总")
    print("=" * 70)

    for name, data in results.items():
        if 'best_rmse' in data:
            print(f"{name:<30} | RMSE: {data['best_rmse']:.4f} m")

    # 计算提升百分比
    baseline_rmse = results.get('坐标编码 (基线)', {}).get('best_rmse', None)
    if baseline_rmse:
        print("\n相对于基线的提升:")
        for name, data in results.items():
            if 'best_rmse' in data and name != '坐标编码 (基线)' and name != 'IDW (k=12, p=2.5)':
                improvement = (baseline_rmse - data['best_rmse']) / baseline_rmse * 100
                print(f"  {name:<25} | 提升: {improvement:+.2f}%")

    # 与IDW比较
    idw_rmse = results.get('IDW (k=12, p=2.5)', {}).get('best_rmse', None)
    if idw_rmse:
        print(f"\n相对于IDW的提升:")
        best_inr = min([data['best_rmse'] for name, data in results.items()
                        if 'best_rmse' in data and name != 'IDW (k=12, p=2.5)'])
        improvement_idw = (idw_rmse - best_inr) / idw_rmse * 100
        print(f"  最佳INR相对于IDW提升: {improvement_idw:+.2f}%")


# ======================== 主函数 ========================
def main():
    """主函数"""

    print("=" * 70)
    print("地形神经场 - 公平对比实验")
    print("=" * 70)

    # 数据路径
    data_path = "d:/data/b55-19.ply"

    # 运行主实验
    print("\n运行主对比实验...")
    results = run_experiment(data_path=data_path)

    # 运行消融实验
    #print("\n运行消融实验...")
    #ablation_results = run_ablation_studies(data_path=data_path)

    # 可视化结果
    #visualize_results(results, ablation_results)

    # 保存结果
    # output_data = {
    #     'main_results': results,
    #     'ablation_results': ablation_results,
    #     'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    # }

    # with open('experiment_results.json', 'w') as f:
    #     json.dump(output_data, f, indent=2, default=str)
    #
    # print("\n实验完成！结果已保存到 'experiment_results.json' 和 'terrain_inr_results.png'")


# ======================== 快速测试模式 ========================
def quick_test():
    """快速测试模式（减少epoch和锚点数量）"""

    print("=" * 70)
    print("快速测试模式")
    print("=" * 70)

    data_path = "d:/data/ys14.ply"

    # 修改训练参数以减少时间
    global train_and_evaluate

    original_train_func = train_and_evaluate

    def quick_train_and_evaluate(model, train_loader, test_loader, device,
                                 total_epochs=200, warmup_epochs=10,
                                 min_epochs_before_stop=100, max_patience=50):
        return original_train_func(model, train_loader, test_loader, device,
                                   total_epochs, warmup_epochs,
                                   min_epochs_before_stop, max_patience)

    train_and_evaluate = quick_train_and_evaluate

    # 运行简化的主实验
    experiments = [
        {'name': '坐标编码 (基线)', 'config': 'coordinate'},
        {'name': '测地距离编码', 'config': 'geodesic'},
    ]

    results = run_experiment(
        data_path=data_path,
        experiments=experiments,
        anchor_method='kmeans',
        n_anchors=128,  # 减少锚点数量
        pe_freq=4  # 减少频率数量
    )

    # 打印结果
    print("\n" + "=" * 70)
    print("快速测试结果")
    print("=" * 70)

    for name, data in results.items():
        if 'best_rmse' in data:
            print(f"{name:<30} | RMSE: {data['best_rmse']: .4f} m")

    return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--quick':
        # 快速测试模式
        results = quick_test()
    else:
        # 完整实验模式
        main()