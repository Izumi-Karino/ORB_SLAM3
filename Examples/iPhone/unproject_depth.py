from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import cv2
import open3d as o3d
from tqdm import tqdm

def load_camera_trajectory(fn_txt: Path):
    with open(fn_txt, "r") as f:
        lines = f.readlines()

    camera_trajectory = []
    timestamps = []
    for line in lines:
        timestamp, tx, ty, tz, qx, qy, qz, qw = line.split()
        c2w = np.eye(4)
        R = Rotation.from_quat([qx, qy, qz, qw], scalar_first=False).as_matrix()
        t = np.array([tx, ty, tz])
        c2w = np.eye(4)
        c2w[:3, :3] = R
        c2w[:3, 3] = t
        camera_trajectory.append(c2w)
        # 小数点以下3桁で、3桁目が0でも3桁でstrにする
        timestamps.append(f"{float(timestamp):.3f}")
    
    return timestamps, camera_trajectory


def unproject_depth(depth, image, c2w, K, depth_scale=1000.0, depth_min=0.0, depth_max=10.0):
    depth = depth.astype(np.float32)
    depth = depth / depth_scale
    width = image.shape[1]
    height = image.shape[0]
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    u = u.reshape(-1)
    v = v.reshape(-1)
    points = np.stack([u, v, np.ones_like(u)], axis=-1)
    points = points.reshape(-1, 3)
    p_cam = np.linalg.inv(K) @ points.T * depth.reshape(1, -1)  # (3, N)
    p_world = c2w[:3, :3] @ p_cam + c2w[:3, 3].reshape(3, 1)  # (3, N)
    p_world = p_world.T  # (N, 3)

    depth = depth.reshape(-1)
    mask = (depth > depth_min) & (depth < depth_max)
    p_world = p_world[mask]
    color = image.reshape(-1, 3)[mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(p_world)
    pcd.colors = o3d.utility.Vector3dVector(color / 255.0)

    return pcd


def main():
    fn_txt = Path("/home/karino/dev/ORB_SLAM3/CameraTrajectory.txt")
    # image_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhone_converted/images")
    # depth_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhone_converted/depth")

    # image_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhoneUrase_converted/images")
    # depth_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3nextInoviPhoneUrase_converted/depth")

    image_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3next_inov_yutti_usual/images")
    depth_dir = Path("/home/karino/datasets/rgbd/OrbSLAM3next_inov_yutti_usual/depth")

    print(f"loading data...")
    # depth_dict = {fn_depth.stem: cv2.imread(fn_depth, cv2.IMREAD_UNCHANGED) for fn_depth in depth_dir.glob("*.png")}
    # image_dict = {fn_image.stem: cv2.imread(fn_image)[:, :, ::-1] for fn_image in image_dir.glob("*.jpg")}
    timestamps, camera_trajectory = load_camera_trajectory(fn_txt)

    # cut for test
    # step = 12
    step = 2
    timestamps = timestamps[::step]
    camera_trajectory = camera_trajectory[::step]

    # timestamps = timestamps[len(timestamps)//8*7:len(timestamps)//8*8]
    # camera_trajectory = camera_trajectory[len(camera_trajectory)//8*7:len(camera_trajectory)//8*8]
    # print(timestamps)

    fx = 717.0655
    fy = 717.0655
    cx = 512.9991
    cy = 385.20782
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    cat_pcd = o3d.geometry.PointCloud()
    timestamp_exception_ranges = [
        # (1756791254.741, 1756791264.043),
        (1756791358.960, 1756791364.362), # person may be moving
        (1756791415.973, 1756791419.373),
        (1756791422.674, 1756791425.675),
        (1756791438.179, 1756791445.279)

    ]

    depth_min = 0.0
    depth_max = 5.0
    depth_scale = 1000.0

    # to make dataset
    data = {'color': [], 'depth': [], 'intrinsics': [], 'extrinsics': [], 'mask': [], 'timestamp': []}

    for timestamp, c2w in tqdm(zip(timestamps, camera_trajectory), total=len(timestamps)):
        # TODO: should be more careful about the timestamp
        timestamp_sec = float(timestamp)
        flag_continue = False
        for start, end in timestamp_exception_ranges:
            if start <= timestamp_sec <= end:
                print(f"timestamp {timestamp} is in exception range")
                flag_continue = True
                break
        if flag_continue:
            continue
        # if str(timestamp) not in depth_dict.keys() or str(timestamp) not in image_dict.keys():
        #     print(f"timestamp {timestamp} not found in depth_dict or image_dict")
        #     continue
        depth = cv2.imread(depth_dir / f"{timestamp}.png", cv2.IMREAD_UNCHANGED)
        image = cv2.imread(image_dir / f"{timestamp}.jpg")[:, :, ::-1]
        pcd = unproject_depth(depth, image, c2w, K, depth_min=depth_min, depth_max=depth_max, depth_scale=depth_scale)
        pcd = pcd.voxel_down_sample(voxel_size=0.01)
        cat_pcd += pcd

        # store data
        data['color'].append(image)
        depth_scaled = depth / depth_scale
        depth_mask = (depth_scaled > depth_min) & (depth_scaled < depth_max)
        depth_scaled = depth_scaled * depth_mask
        data['depth'].append(depth_scaled)
        data['intrinsics'].append(K)
        data['extrinsics'].append(c2w)
        data['mask'].append(np.ones_like(depth_scaled))
        data['timestamp'].append(timestamp)

    data['points'] = np.array(cat_pcd.points)
    data['point_colors'] = (np.array(cat_pcd.colors) * 255.0).astype(np.uint8)
    o3d.io.write_point_cloud("cat_pcd.ply", cat_pcd)
    print("wrote cat_pcd.ply")

    # save data
    np.savez("orbslam3_next_inovi_phone_urase.npz", **data)
    print("saved orbslam3_next_inovi_phone_urase.npz")

    # o3d.visualization.draw_geometries([cat_pcd])
    # print(timestamps)
    # print(camera_trajectory)

if __name__ == "__main__":
    main()





