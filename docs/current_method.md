# 目前方法：VSAS，2026-12-08

## 資料契約

目標 T、本機 O0、來源 O'_j；影像 I_j,f 不加 prime。f 是原始影像幀號。Observation/Packet 保留 timestamp 供準備檔對齊與同步驗證；模型特徵只使用明確 frame_id。

主機預先取得所有來源一次初始化。每幀順序是：更新本機 E/Q → 讀來源 D 與最近取得相機 → 計算 G/Z → 評估全部候選組合 → argmax → 取得當幀所選來源 → 更新這些來源的 D/相機 → 重建 → 下一幀。

D[source_id] = SourceState(memory=Q_j,f, last_frame=f_j_last)。相機 metadata 分開保存 CameraState(camera_to_world, intrinsics, frame_id)。只有已取得影像的來源會更新。更新前整批驗證及計算，全部成功才寫入；未含目標的已取回影像也更新 memory 和 last_frame。不存在強制重訪或請求時間欄位。

同步回放要求來源當幀照片與本機具有相同拍攝幀號。非同步網路延遲不在本實作範圍；不能以未取得來源當幀位姿計算選擇前幾何。

## 特徵順序

本機 X71：每關節 `(normalized_x, normalized_y, confidence, delta_x, delta_y)`，13×5；再接 `(box_center_x/long_side, box_center_y/long_side, log1p(long_side_pixels), previous_frame_gap, target_observation_available, adjacent_difference_available)` 六值。

Delta 為正規化關節的相鄰幀差，不除以秒數。缺少觀測／不相鄰時 delta 填零，差值可用值為零。可用值不是可見性或姿態正確性的保證。信心沿用準備檔的明確轉換政策。

來源 X41：每關節 `(normalized_x, normalized_y, confidence)`，13×3；再接 `(target_observation_available, acquisition_frame_gap)`。沒有取得新影像時不重新編碼來源。

本機與來源各使用自己的 MLP／GRU。MLP：input→128→64，包含第一層 LayerNorm 與 GELU。每幀本機 GRU 零初始化，最多處理四筆 E；原始觀測緩衝保留五筆，以正確計算最早一筆 E 的前一幀差值。來源 GRUCell 保留按來源 ID 的持續 Q。

G9 固定順序：`P_local[3]/Radius, P_source_last[3]/Radius, overlap, axis_dot, sector_computable`。位置取相機至世界變換 M 的平移；光軸取旋轉矩陣第三欄。左右邊界中點先經 K^-1、R，再投影水平面，形成同 Radius 的扇形近似；交集面積除本機扇形面積。旗標為零時交疊率填零，但位置與完整光軸內積仍保留。幀齡在 G 外，以 f-f_last 單獨提供。Z = Linear74→64([Q_source,G,frame_age])。

## 組合評分

候選 C 是外部來源子集，本機永遠參與。固定二進位順序列舉所有 2^N 子集，不使用組合索引或來源 ID 的學習嵌入。

本機 E 作 Query；本機 E 和各來源 Z 作 Key/Value。4 heads × 16。Q/K/V 投影與相似度各算一次，所有候選在批次維度處理。每候選先把不屬於該組合的 logits 設為 -inf，再 Softmax；本機一定保留，因此不會出現全部 -inf。之後加權 Value、串接 heads、Linear、Add(E)+LayerNorm、FFN64→128→64、Add+LayerNorm 得 H(C)。[H(C),Q_local] 經 MLP128→64→32→1 得 raw score；Sigmoid 作 0--1 顯示分數。預測分數只表示同幀排序，不是經校準的成功機率。

argmax 使用 raw score（與 Sigmoid 理論排序相同，數值更穩定）；同 raw score 時取候選順序第一組。不依請求數或幀齡額外改選擇結果。

## 教師、重建與排序損失

既有原版 Exo40→512 投影加上殘差52→512適配層。適配層先用 train 序列全來源 MPJPE 擬合；之後固定全部重建端，不讓排序損失更新。顯式 --adapter-from 可導入有相同資料／官方權重的舊適配層，但保存其 legacy 訓練協議，不宣稱原版重現。

每個候選共用已取得的歷史幾何，只變當幀來源。過去視窗最多為後端指定長度（官方預設96），取最後一幀輸出，沒有未來資料。開頭 padding 用初始化全來源幾何及第一筆可用 tracking。所有候選使用同一 padding。地板使用初始參考姿態，tracker 由 SMPL 合成；僅供重建及教師，不能進入 VSAS。

p_ab = sigmoid((error_b-error_a)/tau)，p_hat_ab = sigmoid(raw_a-raw_b)。loss = BCEWithLogits(raw_a-raw_b,p_ab)。與論文 BCE(p_hat,p) 等價，但避免先算 Sigmoid 的數值不穩定。每幀對不重複配對平均，再對區段的有監督幀平均。tau 預設10 mm，內部換算0.01 m；不是固定組合的分類標籤。

教師快取以 frozen adapter／replay hash、歷史 tracking／幾何、當幀候選幾何及參考姿態辨識，不能把上一 epoch 隨機歷史的標籤當成目前歷史。教師可讀當幀全來源，但只在模型選擇完成後作離線監督，當幀分數不接收這些資料。

預設每8個決策幀產生排序監督，32幀進行一次截斷反向傳播，來源 Q 數值跨區段保留且梯度截斷。新的獨立序列全量重新初始化。探索僅在訓練歷程，以 seed=2026+epoch 的 RNG 隨機取得一個子集；評估永遠 argmax。沒有重訪、成本或熵損失。

## 切分、續訓與結果

可用 JSON train/validation/test 清單，多個完整序列。相同原始序列不能跨集合。每個資料項可指定來源集合。驗證以逐幀選中組合的完整 MPJPE 選 best.pt，test 不參與選模。沒有驗證資料時明確標示 in-sample，最後一個 checkpoint 供結果輸出。

checkpoint.pt 保留最新 optimizer/epoch/history；best.pt 保留最低驗證 MPJPE。重要輸入、教師、特徵、幀號、半徑、損失及超參數都納入續訓契約。舊評分器與舊標籤不能續用。模型可評估來源 ID／數量不同的新集合（最多8個），但這不等於已證明泛化。

逐幀動畫及 baseline 使用同一初始化、同一 tracking、同一因果視窗。沒有丟棄尾端不足96幀的資料。預測與 GT 的綠色／橘色疊圖以各自根關節對齊顯示；數值 MPJPE 使用原本共同座標，並非動畫對齊後再計算。
