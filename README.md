# VSAS：依本機觀測選擇外部視角組合

目前主線為 `vsas_frame_subset_v1`，對應第三章定稿。每幀先評估候選組合，再取得最高分組合的當幀來源資料；本機固定參與。沒有逐來源門檻、強制重訪、請求成本或 DINO/CNN 評分分支。

## 遠端開始訓練

```powershell
Set-Location D:\Ray\graduate
git pull --ff-only
if ($LASTEXITCODE -ne 0) { throw 'Git 更新失敗' }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\train_current_remote.ps1 -Epochs 100 -Video
```

先自動檢查實際模型、相機資料及批次重建介面，再訓練既有幾何殘差適配層 16 epochs，最後固定重建端並訓練 VSAS 100 epochs。此命令不再各跑一個 MLP／self-attention 舊版。預設輸出 `runs/tagging001_vsas_v1`，不覆寫舊實驗。中斷後重跑同一命令續訓。

沿用現有 prepared 資料及模型環境。`-From 路徑` 可明確指定相容的既有適配層；不載入舊選擇器。適配層使用原版 40→512 投影加上既有 52→512 幾何殘差，不是官方原版重現；VSAS 訓練時全部凍結。沒有可直接宣稱達到 50 mm 的保證。

預設 `-LabelStride 8` 表示每隔八個決策幀計算完整組合的排序監督，其餘幀仍逐幀選擇及更新來源。`-LabelStride 1` 每幀計算監督，耗時較高。`-TauMm 10` 為排序目標的預設平滑尺度，`-BatchSize 16` 為教師重建的候選批次大小；顯存不足可用 `-BatchSize 4`。這些是可調的實作超參數，不是已驗證的最佳設定。

## 驗證集與泛化

只給一個序列時，輸出明確標示 IN-SAMPLE，不宣稱已完成泛化評估。要依驗證 MPJPE 選模，填寫 `configs/splits.example.json` 中的真實路徑，再執行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\train_current_remote.ps1 -Epochs 100 -Video -SplitConfig configs/my_splits.json
```

train、validation、test 必須按完整序列分開。同一原始序列不能跨集合，即使更換人物或相機亦會拒絕。每個項目可另指定 `sources`；候選數不同仍共用模型參數。預設每五 epochs 驗證，並在第一／最後 epoch 驗證；`best.pt` 取驗證 MPJPE 最低的權重，`checkpoint.pt` 保留最新續訓狀態。test 僅在訓練完成且選模後評估。缺少驗證資料時，評估最後 epoch，不拿測試結果選權重。

需要原有 cam01/02→cam03/04 相機替換比較，可額外加 `-Transfer`。這是同序列換相機，不等於跨人物／場景泛化；不影響模型選取。

## 看結果

預設根目錄為 `runs/tagging001_vsas_v1`：

- `comparison.png`：訓練／驗證 MPJPE、平均請求數、排序損失。
- `vsas/metrics.json`：Learned、Local only、All sources、Random matched count；同一重建端及逐幀重建流程。
- `vsas/frame_trace.json`：選擇前幀齡、所有候選分數、選中組合、實際更新來源、更新後最後幀號。
- `vsas/candidate_subsets.json`：分數陣列對應的來源子集及固定排列順序。
- `vsas/predictions.npz`：預測、GT、原始幀號及關節幾何狀態，保留尾端不足 96 幀的資料。
- `vsas/multiview_selection.mp4`：加 `-Video` 產生。選中視角亮起、未選暗化，顯示有效關節；3D 預測與 GT 疊圖比較。
- `vsas/validation_metrics.json`、`vsas/test_metrics.json`：提供相應完整序列切分時產生。
- `vsas/evaluated_checkpoint.json`：最終結果使用哪份權重，避免混淆最後 epoch 與最佳驗證權重。
- `vsas/epoch_0050`、`epoch_0100`：固定 epoch 權重與指標；加 `-Transfer` 時包含 `transfer34/camera_transfer.json`。

MPJPE 為毫米。排序分數用於同幀候選比較，不是成功機率或毫米預測。請求數下降不等於已測得端到端計算量下降。第一幀全來源初始化不計入逐幀平均請求數。

## 實作流程

1. 從準備檔的原始幀號建立明確 frame_id，模型不以秒數、FPS 四捨五入或回合數代替幀號。
2. 本機 71 維 → MLP → E64；最近四筆 E 從零記憶重新通過 GRU → Q64。保留五筆原始觀測，讓視窗第一筆仍能取得真正前一幀的位置差。
3. 來源 41 維 → 來源 MLP → 按 ID 更新來源 GRU。D 僅記錄 Q64 與最後取得幀號；相機資訊在另一份資料紀錄中，隨新影像更新。
4. G9 包含兩個世界位置／Radius、扇形交疊率、完整光軸內積、扇形可計算值。扇形由完整整流影像左右邊界中點射線投影至水平面建立。全部來源一律用最近已取得相機資訊。
5. `[Q_source64,G9,frame_age1]` → Linear74→64 得 Z，不額外加入來源 LayerNorm。
6. VSAS 以本機 E 產生 Query，以 E 和來源 Z 產生 Key/Value。四頭×16 維；共用投影／相似度，按候選遮罩 Softmax、加總、輸出投影、Add+Norm、FFN、Add+Norm。H 與本機 Q 串接後經 MLP 得 raw logit，Sigmoid 得顯示分數。
7. 所有 2^N 子集包含空集合；以原始分數 argmax 取得最高分組合，避免 Sigmoid 飽和造成假同分。原始分數確實同分時取固定二進位排列第一組。最多支援八個外部來源，沒有選取數量 Top-k 上限；來源數增加仍有指數級子集成本。
8. 選擇鎖定後讀取所選當幀封包，再更新對應來源；已取回卻無目標的影像亦更新為觀測不可用。未取回者保留 Q 與最後幀號。新記憶供下一幀評分。
9. 當幀本機與已取回來源以 ViTPose 信心做加權三角化，單視角／幾何檢查失敗沿用既有射線近似回退，產生單一 Exo token 接 EgoExoMoCap。

詳細欄位、排序公式、教師歷史與測試範圍見 [目前流程](docs/current_method.md) 和 [符號對照](docs/notation.json)。

## 訓練監督與資料限制

每個候選組合共享先前實際取得的重建資料，只改本幀來源。重建使用最近 96 幀的過去視窗，取最後輸出；開頭不足長度時以第一幀初始化幾何及第一筆可用追蹤輸入補齊。沒有用到未來影像。這與舊版不重疊 96 幀的整段輸出不同，因此新舊 MPJPE 不應直接歸因於選擇器變好／變差。

標籤快取同時辨識凍結適配層、資料、完整實際歷史、相機幾何與當幀真值，歷史改變就重算。訓練以所有不同候選配對的 soft BCE 排序損失更新 MLP、GRU 與 VSAS；沒有請求成本／熵正則。預設只在訓練資料使用 0.30→0.05 的隨機組合探索（50 epochs 衰減）產生不同取得歷程，推論與評估均為純 argmax。

本專案仍是離線 EgoHumans 回放。二維姿態由主機使用共用 ViTPose 預算並保留於私有回放資料；決策完成前不能讀取當幀來源的預算結果。未實作真實網路傳照片的應用程式。目標追蹤由 SMPL FK 合成，地板高度取初始化參考姿態；這些不是 VSAS 輸入，但影響重建評估，仍須在論文實驗設定揭露。資料準備中的 DINO 可能用於身分追蹤／原版融合對照，不輸入 VSAS。

## 驗證

```powershell
python -m unittest discover -s tests -q
python -m observer_selection.fit_triangulated --help
python -m observer_selection --help
```

CPU 測試包含批次遮罩與逐組計算等價、來源排列、遮罩排除來源不影響分數、幀號差、四幀邊界、原子更新、當幀來源資訊隔離、因果重建、標籤快取、排序損失、實際上游 Transformer 的批次介面、訓練／續訓／凍結／相機替換／驗證選模與影片輸出。這些不代表已完成遠端 GPU 訓練或已達特定精度。
