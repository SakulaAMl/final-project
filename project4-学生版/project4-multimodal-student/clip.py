import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))#存模型的版本，结构，训练配置
            merges = data['bpe_merges'].tolist()#读取BPE分词合并规则
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]#提取权重
        self.preprocess_image = PreprocessImage()#图像预处理模块
        self.preprocess_text = PreprocessText(merges)#文本预处理模块
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)#两个编码器

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores.
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B].
        similarities = self.similarity(images, texts)#[B,B]

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])#缩放系数的自然对数，取对数是为了防止这个参数训练后变为负数（这个参数必须为正
        #得到逆温度系数

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B].
        logits = similarities * scale#放大相似度的数值范围

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.#正样本在对角线
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)#每行找出最大值
            shifted = direction - row_max#该行减去最大值，所有数字<=0，防止后面exp溢出

            # Step 6: Exponentiate, then sum over candidates in each row; [B].
            totals = np.exp(shifted).sum(axis=1)#每个数取指数，按行求和

            # Step 7: Use standard-library log(sum) minus the correct-pair logit.
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            row_losses = [math.log(float(total)) - float(shifted[index, index])
                          for index, total in enumerate(totals)]

            # Step 8: Average row losses for this retrieval direction.
            losses.append(sum(row_losses) / len(row_losses))

        # Step 9: Average the two directions and return a Python scalar.
        return float(sum(losses) / len(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))#取负数从小到大：从大到小

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')