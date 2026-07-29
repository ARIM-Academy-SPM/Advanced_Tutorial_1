# -*- coding: utf-8 -*-
"""
Created on Fri Jul 21 15:10:15 2023

@author: ggn

このスクリプトは、実機のSTM制御用コンピュータ上で
`B_SP_prediction_using BO.py`(GPyTorch/BoTorch実装の本番モジュール)を
動かすための依存パッケージをインストールする際の手順メモである。
教育用ノートブック`BO_on_STM_toy_model.ipynb`はscikit-learnベースの
軽量な再実装を採用しているため、本スクリプトの実行は不要。

2026-07-28修正: `torch==1.8.1`は現行のPyPIには存在せず
(`ERROR: Could not find a version that satisfies the requirement torch==1.8.1`、
本ノートブックの旧Colab実行ログで確認済み)、実行するとインストールが失敗する。
バージョン固定を外し、torch/torchvisionの最新安定版を使う形に修正した。
"""

# !pip install --upgrade torch torchvision
# !pip install gpytorch botorch
# !pip install smt
# !pip install --upgrade --no-cache-dir gdown