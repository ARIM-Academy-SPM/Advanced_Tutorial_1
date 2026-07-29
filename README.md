# BO-for-AutoSTM


The technique of Scanning Tunneling Microscopy (STM) is used to acquire atomically resolved images of material surfaces. The optimization of the imaging parameters is tedious due to the sensitive nature of the imaging method. Here we implement Bayesian Optimization (BO) method for autonomous tuning and convergence of the STM control parametrs. The publication describing the scientific results can be found at: doi.org/10.1063/5.0185362

The program "B_SP_prediction_using_BO", originally authored by Dr. Arpan Biswas, is used for the control parameter prediction for STM. The function "parameter_prediction()" is used to predict the next aquisition point of the contol parameters: Bias (V) and Setpoint(pA)

## フォルダ構成(2026-07-29改訂)

- `code/BO_on_STM_toy_model.ipynb` — 教育用ノートブック(下記参照)。実行のカレントディレクトリはこの`code/`フォルダを想定
- `data/` — 実データ`stm_scans_fig3_1.hf5`・`stm_scans_fig3_2.hf5`・`stm_scans_fig3_3.hf5`(論文Fig. 3のEI・UCB(β=10)・PIの3実験に対応する実際のSTM走査画像+制御パラメータ記録)。ノートブックからは`code/`の一つ上の階層の`data/`として参照する
- `papers/` — 底本論文のPDF
- `un-use/` — 教育用ノートブックからは参照していない、実機制御用の本番スクリプト3点(下記参照)。オリジナルのリポジトリ(github.com/gnganesh99/BO-for-AutoSTM)には含まれるが、本ノートブックの実行には不要なため分離した

## 教育用ノートブック(2026-07-28改訂)

`BO_on_STM_toy_model.ipynb`は、ARIMデータポータル会員向けの教育教材として全面的に作り直した。原著の設計(Google Colab上でgdown経由により外部のGoogle Driveから`compiled_data.npz`という前処理済みのbias/setpoint/fft_peakをダウンロードし、実際のSTM画像・FFT計算を経由しない)とは異なり、本ノートブックは`data/`フォルダに同梱されている実データから、FFTの六角ピーク強度を直接計算する。GPサロゲート・獲得関数(EI/UCB/PI)は、原著のPyTorch/GPyTorch/BoTorch実装と同じ数式を、より軽量な`scikit-learn`で再実装している(依存ライブラリのインストールが容易なため)。詳細はノートブック冒頭の説明を参照。

`un-use/B_SP_prediction_using BO.py`(実機のSTM制御用、GPyTorch/BoTorch実装)と`un-use/Scan data to 6-peak-fft parameters.py`(実機の生テキストデータ用FFT抽出)は、実際の装置制御に使う本番コードの参考として`un-use/`フォルダに残しているが、教育用ノートブックの実行には不要。両ファイルとも、作者のローカル環境に固定されたハードコードパス(`os.chdir`)を除去し、`B_SP_prediction_using BO.py`はファイル冒頭に紛れ込んでいたColabバッジのMarkdown断片(スクリプトとして構文エラーになる原因だった)を削除した。`un-use/installation packages for BO.py`は上記2スクリプトをGPyTorch/BoTorch環境で動かす場合の依存パッケージインストール手順のメモで、同様に教育用ノートブックには不要。
