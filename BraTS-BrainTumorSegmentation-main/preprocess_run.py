import os
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

def normalize(volume):
    volume = volume.astype(np.float32)
    m = np.mean(volume)
    s = np.std(volume)
    if s == 0:
        return volume - m
    return (volume - m) / s

def create_2_5D(flair, t1, t1ce, t2, mask):
    Xs, Ys = [], []
    mask = mask.copy().astype(np.uint8)
    mask[mask == 4] = 3
    H = flair.shape[0]
    W = flair.shape[1]
    for i in range(1, flair.shape[2] - 1):
        if np.max(mask[:, :, i]) > 0:
            stack = np.stack([
                flair[:, :, i-1], flair[:, :, i], flair[:, :, i+1],
                t1[:, :, i-1], t1[:, :, i], t1[:, :, i+1],
                t1ce[:, :, i-1], t1ce[:, :, i], t1ce[:, :, i+1],
                t2[:, :, i-1], t2[:, :, i], t2[:, :, i+1]
            ], axis=-1)
            Xs.append(stack)
            Ys.append(mask[:, :, i].astype(np.uint8))
    if len(Xs) == 0:
        return np.zeros((0, H, W, 12), dtype=np.float32), np.zeros((0, H, W), dtype=np.uint8)
    return np.array(Xs, dtype=np.float32), np.array(Ys, dtype=np.uint8)

def resize_stack(stack, size=(224,224)):
    h, w = size
    chans = []
    for c in range(stack.shape[-1]):
        plane = stack[:, :, c]
        resized = cv2.resize(plane, (w, h), interpolation=cv2.INTER_LINEAR)
        chans.append(resized)
    return np.stack(chans, axis=-1)

def resize_mask(mask, size=(224,224)):
    h, w = size
    return cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

def main():
    # auto-detect dataset
    dataset_path = None
    for candidate in ['training_data1_v2', 'BraTS_Dataset']:
        if os.path.exists(candidate):
            dataset_path = candidate
            break
    if dataset_path is None:
        raise FileNotFoundError('Dataset folder not found')

    all_patients = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    max_patients = 50
    patients = all_patients[:max_patients]

    X_list, Y_list = [], []
    voxel_mm3 = None

    print(f'Processing {len(patients)} patients...')
    for p in tqdm(patients):
        base = os.path.join(dataset_path, p)
        try:
            flair = nib.load(os.path.join(base, p + '-t2f.nii.gz')).get_fdata()
            t1 = nib.load(os.path.join(base, p + '-t1n.nii.gz')).get_fdata()
            t1ce = nib.load(os.path.join(base, p + '-t1c.nii.gz')).get_fdata()
            t2 = nib.load(os.path.join(base, p + '-t2w.nii.gz')).get_fdata()
            mask = nib.load(os.path.join(base, p + '-seg.nii.gz')).get_fdata()
        except Exception as e:
            print('Error loading', p, e)
            continue

        if voxel_mm3 is None:
            hdr = nib.load(os.path.join(base, p + '-seg.nii.gz')).header
            zooms = hdr.get_zooms()[:3]
            voxel_mm3 = float(zooms[0] * zooms[1] * zooms[2])

        flair = normalize(flair)
        t1 = normalize(t1)
        t1ce = normalize(t1ce)
        t2 = normalize(t2)

        Xs, Ys = create_2_5D(flair, t1, t1ce, t2, mask)
        if Xs.shape[0] > 0:
            X_list.append(Xs)
            Y_list.append(Ys)

    if len(X_list) == 0:
        raise RuntimeError('No slices extracted — check masks and dataset.')

    X_data = np.concatenate(X_list, axis=0)
    Y_data = np.concatenate(Y_list, axis=0)
    print('Created arrays:', X_data.shape, Y_data.shape)
    np.savez_compressed('X_data.npz', X_data=X_data)
    np.savez_compressed('Y_data.npz', Y_data=Y_data)

    # Resize and one-hot
    X_resized = np.zeros((X_data.shape[0], 224, 224, X_data.shape[-1]), dtype=np.float32)
    Y_resized = np.zeros((Y_data.shape[0], 224, 224), dtype=np.uint8)
    for i in tqdm(range(X_data.shape[0])):
        X_resized[i] = resize_stack(X_data[i], size=(224,224))
        Y_resized[i] = resize_mask(Y_data[i], size=(224,224))

    Y_resized[Y_resized == 4] = 3
    Y_onehot = to_categorical(Y_resized.astype(int), num_classes=4)

    np.savez_compressed('X_resized.npz', X_resized=X_resized)
    np.savez_compressed('Y_resized.npz', Y_resized=Y_resized)
    np.savez_compressed('Y_onehot.npz', Y_onehot=Y_onehot)

    print('Saved resized and one-hot arrays:')
    print('X_resized:', X_resized.shape)
    print('Y_resized:', Y_resized.shape)
    print('Y_onehot:', Y_onehot.shape)

if __name__ == '__main__':
    main()
