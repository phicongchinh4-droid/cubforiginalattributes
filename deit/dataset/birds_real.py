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
                # Đọc ma trận 200x312 thuộc tính liên tục và chuẩn hóa về [0, 1]
                class_attrs = np.loadtxt(texts, dtype=np.float32) / 100.0
                self.cap_embs = np.array(
                    [class_attrs[c] for c in self.class_label_list],
                    dtype=np.float32
                )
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
