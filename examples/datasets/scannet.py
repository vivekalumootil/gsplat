import json
import os
from typing import Any, Dict, List, Optional
from glob import glob

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from typing_extensions import assert_never

def load_K_Rt_from_P(filename, P=None):
    if P is None:
        lines = open(filename).read().splitlines()
        if len(lines) == 4:
            lines = lines[1:]
        lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines)]
        P = np.asarray(lines).astype(np.float32).squeeze()

    out = cv2.decomposeProjectionMatrix(P)
    K = out[0]
    R = out[1]
    t = out[2]

    # import pdb; pdb.set_trace()

    K = K/K[2,2]
    intrinsics = np.eye(4)
    intrinsics[:3, :3] = K

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()
    pose[:3,3] = (t[:3] / t[3])[:,0]

    return intrinsics, pose

class Parser:

    def __init__(
        self,
        data_dir: str,  
        factor: int = 1,
        normalize: bool = True,
        test_every: int = 8,
    ):
        self.scan_dir = data_dir 
        print(f"Parsing ScanNet data from: {self.scan_dir}")
        assert os.path.exists(self.scan_dir), f"Scan directory {self.scan_dir} does not exist."

        self.data_dir = data_dir 
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every

        # --- 1. Load Data Paths and Metadata ---
        cam_file = os.path.join(self.scan_dir, 'cameras.npz')
        assert os.path.exists(cam_file), f"'cameras.npz' not found in {self.scan_dir}"
        camera_dict = np.load(cam_file)

        image_paths_full = sorted(glob(os.path.join(self.scan_dir, '*_rgb.png')))
        self.n_images = len(image_paths_full)
        
        if self.n_images == 0:
            raise ValueError(f"No RGB images found in {self.scan_dir}")
        
        first_image = imageio.imread(image_paths_full[0])
        raw_h, raw_w = first_image.shape[:2]
        
        # --- 2. Process Poses and Intrinsics ---
       
        # camera2world matrices (4x4)
        c2w = []
        Ks_dict = {}
        imsize_dict = {}
        camera_ids = []
        camera_id = 0 # Single camera ID assumption
        imsize_dict[camera_id] = (raw_w // factor, raw_h // factor)
        
        for idx in range(self.n_images):
            scale_mat = camera_dict[f'scale_mat_{idx}'].astype(np.float32)
            world_mat = camera_dict[f'world_mat_{idx}'].astype(np.float32)

            # Combined W2C matrix (Scaled World-to-Camera)
            P = world_mat @ scale_mat
            P = P[:3, :4]
            intrinsics, pose = load_K_Rt_from_P(None, P)
            
            c2w.append(pose)
            camera_ids.append(camera_id)
            Ks_dict[0] = intrinsics[:3, :3]
            
        # Stack W2C matrices
        c2w_stacked = np.stack(c2w, axis=0)
        
        # Convert W2C to C2W (Camera-to-World) for Gaussian Splatting
        self.camtoworlds = c2w_stacked
        
        # Image names
        self.image_names = [os.path.basename(p) for p in image_paths_full]

        image_dir = self.scan_dir
        self.image_paths = image_paths_full
        
        # --- 4. Finalize Class Attributes ---

        self.camera_ids = camera_ids
        self.Ks_dict = Ks_dict
        self.params_dict = {camera_id: np.empty(0, dtype=np.float32)} # No distortion
        self.imsize_dict = imsize_dict
        
        # Calculate scene scale
        camera_locations = self.camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)


class Dataset:
    """A simple dataset class."""

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths
        indices = np.arange(len(self.parser.image_names))
        if split == "train":
            self.indices = indices[indices % self.parser.test_every != 0]
        else:
            self.indices = indices[indices % self.parser.test_every == 0]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        # Images are now saved without the _rgb suffix
        image = imageio.imread(self.parser.image_paths[index])[..., :3] 
        
        camera_id = self.parser.camera_ids[index]
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        params = self.parser.params_dict[camera_id]
        camtoworlds = self.parser.camtoworlds[index]

        if len(params) > 0:
            # This block will be skipped for ScanNet's pinhole assumption
            pass

        if self.patch_size is not None:
            # Random crop.
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(), 
            "image_id": item,
        }

        if self.load_depths and self.parser.points.shape[0] > 1:
            # NOTE: This block is currently non-functional because the parser
            # uses a placeholder for self.parser.points and self.parser.point_indices
            worldtocams = np.linalg.inv(camtoworlds)
            image_name = self.parser.image_names[index]
            
            if image_name in self.parser.point_indices:
                point_indices = self.parser.point_indices[image_name]
                points_world = self.parser.points[point_indices]
                points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
                points_proj = (K @ points_cam.T).T
                points = points_proj[:, :2] / points_proj[:, 2:3]
                depths = points_cam[:, 2]
                
                selector = (
                    (points[:, 0] >= 0)
                    & (points[:, 0] < image.shape[1])
                    & (points[:, 1] >= 0)
                    & (points[:, 1] < image.shape[0])
                    & (depths > 0)
                )
                points = points[selector]
                depths = depths[selector]
                data["points"] = torch.from_numpy(points).float()
                data["depths"] = torch.from_numpy(depths).float()
            # If sparse points are not available, skip loading depths

        return data


if __name__ == "__main__":
    import argparse
    import sys
    
    # Simple check to ensure required args are passed
    if "--scan_id" not in sys.argv:
        print("Usage: python your_file_name.py --scan_id <SCAN_NAME> [other args]")
        sys.exit(1)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./scannet", help="Root directory containing all ScanNet scans.")
    parser.add_argument("--scan_id", type=str, required=True, help="The specific ScanNet scan to process (e.g., 'scan1').")
    parser.add_argument("--factor", type=int, default=4, help="Downscaling factor for images and intrinsics.")
    args = parser.parse_args()

    # Parse ScanNet data.
    parser_scannet = Parser(
        data_dir=args.data_dir, 
        scan_id=args.scan_id, 
        factor=args.factor, 
        normalize=True, 
        test_every=8
    )
    dataset = Dataset(parser_scannet, split="train", load_depths=False)
    print(f"Dataset: {len(dataset)} images.")

    # Example usage: check the first item
    print("Loading first training image...")
    idx, data = 0, dataset[0]
    
    print(f"Loaded image {parser_scannet.image_names[dataset.indices[idx]]}")
    print(f"K matrix shape: {data['K'].shape}")
    print(f"C2W pose shape: {data['camtoworld'].shape}")
    print(f"Image tensor shape: {data['image'].shape} (H, W, 3)")
    print(f"Scene Scale (Max Camera Dist): {parser_scannet.scene_scale:.4f}")
