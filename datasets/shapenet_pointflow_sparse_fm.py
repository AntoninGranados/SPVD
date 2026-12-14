from .shapenet_pointflow_sparse_cond import ShapeNet15kPointCloudsSparseNoisy
from .utils import NoiseSchedulerFM

from torch.utils.data import DataLoader
from torchsparse.utils.collate import sparse_collate_fn


class ShapeNet15kPointCloudsSparseFM(ShapeNet15kPointCloudsSparseNoisy):

    def set_noise_params(self, clamp=None):
        self.noise_scheduler = NoiseSchedulerFM(clamp)


def get_datasets(path, categories, clamp=None, pres=1e-5):

    tr_dataset = ShapeNet15kPointCloudsSparseFM(
                categories=categories, split='train',
                tr_sample_size=2048,
                te_sample_size=2048,
                scale=1.,
                root_dir=path,
                normalize_per_shape=False,
                normalize_std_per_axis=False,
                random_subsample=True)

    te_dataset = ShapeNet15kPointCloudsSparseFM(
                categories=categories, split='val',
                tr_sample_size=2048,
                te_sample_size=2048,
                scale=1.,
                root_dir=path,
                normalize_per_shape=False,
                normalize_std_per_axis=False,
                random_subsample=True,
                all_points_mean=tr_dataset.all_points_mean,
                all_points_std=tr_dataset.all_points_std)

    tr_dataset.set_voxel_size(pres)
    tr_dataset.set_noise_params(clamp=clamp)

    te_dataset.set_voxel_size(pres)
    te_dataset.set_noise_params(clamp=clamp)

    return tr_dataset, te_dataset


def get_dataloaders(path, categories, clamp=None, pres=1e-5, batch_size=32, num_workers=8):

    tr_dataset, te_dataset = get_datasets(path, categories, clamp, pres)

    tr_dl = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True, collate_fn=sparse_collate_fn)
    te_dl = DataLoader(te_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=sparse_collate_fn)

    return tr_dl, te_dl
