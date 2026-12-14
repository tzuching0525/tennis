# Tennis AI：網球擊球分析原型

用手機拍的打球影片，自動判斷每一拍是什麼球種，並估算球速、幫每一球評分、計算比分。
目前是 Python 原型，在電腦上分析錄好的影片。演算法驗證可行之後，再移植到手機上做即時分析。

## 目前能做什麼

| 功能 | 狀態 | 說明 |
|---|---|---|
| 擊球偵測 | ✅ | 從手腕速度找出每一次揮拍，並排除引拍、回位、骨架抖動 |
| 正拍／反拍 | ✅ | 依揮拍從身體哪一側開始、往哪個方向揮過身體判斷 |
| 發球／高壓 | ✅ | 擊球點高於頭部。停頓之後的第一拍算發球，來回中的算高壓 |
| 截擊 | ✅ | 揮拍幅度小、動作短促 |
| 上旋／平擊／切削／高吊球 | ✅ | 依揮拍路徑：由下往上是上旋，由上往下是切削，很陡而且收拍很高是高吊球 |
| 球速 | ✅ 計算模型 | 給擊球點、落地點和飛行時間，用物理模型（重力＋空氣阻力＋旋轉）反推出手球速 |
| 每球評分 | ✅ | 目前依揮拍速度評分。有了球的資料之後，再加入球速、深度、落點、過網高度 |
| 計分 | ✅ | 支援 Deuce／Ad、No-Ad、搶七、搶十、決勝盤長盤、換發球，也可以復原上一分 |
| 球追蹤、球場線偵測 | ⏳ 下一步 | 需要相機或影片資料，球速和落點要靠這一步才能自動化 |

> 判斷規則的門檻是根據網球動作原理和合成資料定的，**還沒有用真實影片校正過**。
> 拿到真實影片並標註之後，用下面的「標註與驗證」流程調整參數。

## 安裝

需要 Python 3.10 以上。

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -e ".[vision,dev]"    # vision = OpenCV + MediaPipe，分析影片才需要
```

## 快速開始：用合成資料跑一次

```bash
tennis-ai demo
```

程式會產生一段模擬的骨架資料（12 拍，包含各種球種），跑完整個分析流程，最後和正確答案比對：

```
#   時間     球種          信心   揮拍速度  評分   建議
1     1.93s  發球          98%    11.7      63
2     4.67s  正拍上旋      85%    8.7       60
3     7.27s  反拍上旋      86%    8.8       60
...
分類正確率 accuracy  100.0%
```

可以加 `--noise 4`（加大骨架雜訊）、`--fps 60`、`--hand left`、`--view front` 試試看不同情況。

## 分析自己的影片

```bash
tennis-ai analyze 我的影片.mp4 --hand right --view behind \
    --save-pose pose.npz --json result.json --out-video 標註.mp4
```

- `--hand`：慣用手（`right` / `left`）
- `--view`：`behind` 是相機在球員身後，`front` 是相機面對球員
- `--save-pose`：把骨架存起來。之後用 `tennis-ai analyze-pose pose.npz` 重跑只要一秒，調參數時很方便
- `--out-video`：輸出畫上骨架和球種的影片

第一次執行會自動下載 MediaPipe 骨架模型（約 6–30 MB），存在 `~/.cache/tennis_ai/`。

### 拍攝建議

- 手機固定在腳架上，放在**底線後方中間**，橫拍，畫面要拍到球員全身
- 盡量用 **60 fps** 以上（30 fps 也能用，但揮拍只有 5–6 幀，比較容易誤判）
- 一支影片只分析離鏡頭最近的那位球員

## 標註與驗證

準備一個 CSV，記錄影片中每一拍擊球的時間和正確球種：

```csv
time_s,stroke,side,spin
4.60,groundstroke,forehand,topspin
7.20,groundstroke,backhand,slice
12.0,serve,,
17.6,volley,forehand,
```

- `stroke`：`serve`、`overhead`、`groundstroke`、`volley`
- `side`：`forehand`、`backhand`（發球和高壓留空）
- `spin`：`topspin`、`flat`、`slice`、`lob`（只有 groundstroke 要填）

```bash
tennis-ai analyze-pose pose.npz --labels labels.csv
```

會印出召回率、精確率、分類正確率，以及哪些球被判錯成什麼。
所有判斷門檻都在 [src/tennis_ai/config.py](src/tennis_ai/config.py)。

## 球速計算

```bash
# 擊球點到落地點 20 m，飛了 0.8 秒，上旋
tennis-ai speed --distance 20 --time 0.8 --spin topspin --fps 30
```

```
出手球速    112.0 km/h（仰角 +8.2°）
  ±1 幀誤差範圍：107.7 ~ 116.7 km/h
```

用 30 fps 拍的時候，飛行時間會有正負一幀的誤差，換算成球速大約是 ±4%。
之後有了球追蹤和球場校正，就能自動取得擊球點、落地點和時間。

## 計分

```bash
tennis-ai score AAAABBBBAAAA -v       # 每個字母代表一分的得分者
tennis-ai score ... --no-ad --final-set match_tiebreak
```

## 判斷原理

所有骨架座標都換算成「以軀幹為中心、以軀幹長度為單位」的座標，x 軸朝慣用手那一側為正。
這樣不管球員站多遠、跑到哪裡、是左手還是右手，都可以用同一套規則判斷。

```
手腕速度的峰值 → 候選擊球
  ├─ 之後馬上接一個更快、方向相反的揮拍 → 這一下是引拍，排除
  ├─ 之前剛有一個更快、方向相反的揮拍 → 這一下是回位，排除
  ├─ 附近有大很多的峰值 → 排除
  └─ 手腕移動距離太短 → 骨架抖動，排除

擊球分類
  ├─ 擊球點高於頭 → 高壓（停頓後的第一拍 → 發球）
  ├─ 從慣用手側揮向另一側 → 正拍，反過來 → 反拍
  ├─ 揮拍路徑很短 → 截擊
  └─ 揮拍路徑的角度：> 58° 且收拍很高 → 高吊球，> 22° → 上旋，< -8° → 切削，其他 → 平擊
```

## 專案結構

```
src/tennis_ai/
  config.py       所有可調整的門檻
  pose.py         骨架資料格式、補幀、平滑化
  video.py        MediaPipe 骨架擷取、輸出標註影片
  swing.py        擊球偵測、揮拍特徵
  classify.py     球種判斷規則
  pipeline.py     串起整個分析流程
  ball_speed.py   球速物理模型
  court.py        球場尺寸、畫面座標與球場座標的轉換
  rating.py       每球評分
  scoring.py      比賽計分
  evaluation.py   和標註比對、計算準確率
  synthetic.py    合成揮拍資料（測試用）
  cli.py          命令列工具
tests/            pytest 測試
```

執行測試：`pytest`

## 下一步

1. **用真實影片校正門檻**：拍幾段影片、標註、用 `--labels` 看準確率，再調整 `config.py`
2. **球追蹤**：偵測每一幀的球（TrackNet 這類模型），找出擊球和落地的時間點
3. **球場校正**：偵測球場線，換算出落點的真實座標，之後就能自動算球速、深度、界內／出界
4. **資料夠多之後**：把規則換成機器學習分類器（用這裡算出的特徵或骨架序列訓練）
5. **移植到手機**：iOS（Core ML）或 Android（TFLite／MediaPipe）
