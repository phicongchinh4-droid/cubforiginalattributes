"""CUB-200-2011 under the real free-grain setting (CUB-Real).

Unlike `birds_partial.py`, the label granularity is not synthesized: it comes from
the annotation file, which records the level each image was actually labeled at.
The given label is encoded as
    0-12    -> basic level only
    13-50   -> up to subordinate level
    51-250  -> fine-grained level
"""
from typing import Optional, Callable, Any, Tuple, List, Union
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

import clip


class BirdRealDataset(Dataset):
    def __init__(self,
                 root: str,
                 transform: Optional[Callable] = None,
                 is_train: bool = True,
                 texts: str = None,
                 clip_model: str = "ViT-B/32",):

        self.root = root
        self.transform = transform
        self.is_train = is_train
        self.texts = texts

        self.img_path = []
        self.basic_label_list = []
        self.subord_label_list = []
        self.class_label_list = []
        self.labels = []

        if is_train:
            txt = os.path.join('data/cub-Real-train.txt')
            with open(txt) as f:
                for line in f:
                    self.img_path.append(os.path.join(root, line.split()[0]))
                    self.basic_label_list.append(int(line.split()[1]))
                    self.subord_label_list.append(int(line.split()[2]))
                    self.class_label_list.append(int(line.split()[3]))
                    self.labels.append(int(line.split()[4]))
        else:
            txt = os.path.join('data/cub-Real-val.txt')
            with open(txt) as f:
                for line in f:
                    self.img_path.append(os.path.join(root, line.split()[0]))
                    self.basic_label_list.append(int(line.split()[1]))
                    self.subord_label_list.append(int(line.split()[2]))
                    self.class_label_list.append(int(line.split()[3]))

        if is_train:
            if texts:
                # trees[199] = [200, 8, 23]
                from data.birds_get_tree_target_2 import trees

                # class_attrs.shape() = (200, 312)
                class_attrs = np.loadtxt(texts, dtype=np.float32) / 100.0

                # Tính vector thuộc tính trung bình cho 38 Family và 13 Order
                fam_attrs = np.zeros((38, class_attrs.shape[1]), dtype=np.float32)
                ord_attrs = np.zeros((13, class_attrs.shape[1]), dtype=np.float32)
                fam_cnt = np.zeros(38, dtype=np.float32)
                ord_cnt = np.zeros(13, dtype=np.float32)
                for row in trees:
                    sp_i, ord_i, fam_i = row[0] - 1, row[1] - 1, row[2] - 1
                    # Cộng các vector 312 cùng fam_i
                    fam_attrs[fam_i] += class_attrs[sp_i]
                    # Tổng số vector 312 cùng 1 fam_i
                    fam_cnt[fam_i] += 1
                    ord_attrs[ord_i] += class_attrs[sp_i]
                    ord_cnt[ord_i] += 1
                # Chia, tránh trường hợp chia cho 0
                fam_attrs /= np.maximum(fam_cnt[:, None], 1.0)
                ord_attrs /= np.maximum(ord_cnt[:, None], 1.0)

                # Gán vector đúng theo cấp nhãn thực tế của ảnh (không làm lộ nhãn loài)
                embs = []
                for i, t in enumerate(self.labels):
                    if t > 50:
                        embs.append(class_attrs[self.class_label_list[i]])
                    elif t > 12:
                        embs.append(fam_attrs[self.subord_label_list[i]])
                    else:
                        embs.append(ord_attrs[self.basic_label_list[i]])
                self.cap_embs = np.array(embs, dtype=np.float32)
        torch.cuda.empty_cache()

    def __len__(self):
        return len(self.class_label_list)

    def __getitem__(self, index: int) -> Tuple[Any, Any, Any]:
        """
        Args:
            index (int): Index

        Returns:
            tuple: (sample, given label, fine-grained, subordinate, basic) targets.
        """
        path = self.img_path[index]
        with open(path, 'rb') as f:
            sample = Image.open(f).convert('RGB')

        if self.transform is not None:
            sample = self.transform(sample)

        if self.is_train:
            if self.texts:
                return sample, self.labels[index], self.class_label_list[index], self.subord_label_list[index], self.basic_label_list[index], self.cap_embs[index]
            else:
                return sample, self.labels[index], self.class_label_list[index], self.subord_label_list[index], self.basic_label_list[index]
        else:
            return sample, self.class_label_list[index], self.subord_label_list[index], self.basic_label_list[index]
