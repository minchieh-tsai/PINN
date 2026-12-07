# EPI Level-Set PINN — P2 時間因果訓練導入規格書

**文件版本：** v1.0 · 2026-12-07  
**目標：** Codex 實作規格（Research POC / controlled ablation）  
**基準 repo：** https://github.com/minchieh-tsai/PINN  
**基準分支：** `master`；查詢所得 HEAD：`bad99f9ec51d055aa5a22bbd3520317515f57b69`。  
**既有規格：** `PINN_EPI_CODEX_SPEC_H350_W200_POC.md`；本文件為 P2 增量規格，不取代原規格。  
**狀態：** 依據原論文及 repo 原始碼制定；尚未修改 repo 或執行訓練。

> **授權前置條件：** 原作者 CausalPINNs README 明載商業用途限制與賓州大學專利聲明，程式庫標示 CC BY-NC-SA 4.0。Codex 不得複製作者程式碼；本文件僅供經授權的研究 POC 規劃。若用於企業內部研發、商業製程或產品，應先由權利人／公司法務確認專利、授權與適用範圍；自行重寫也不代表已取得專利實施許可。未確認前不要部署或在未獲許可的用途上實作、執行。見 §12。

## 0. Codex 工作指令（先讀本節）

在授權及使用範圍已確認後：

1. 檢查 `git status`、`git rev-parse HEAD`、`AGENTS.md`（若存在）、原規格、README、現行 config、測試與實作。保留使用者尚未提交的變更，不覆寫既有工作。若 HEAD 不同，先重新核對本文件的函式與資料流，於最終報告說明差異。
2. 以新分支（建議 `feature/p2-causal-training`，不要強制切換或修改有未提交變更的分支）實作可關閉的 P2 模組。先新增測試，再修改取樣、loss、training、記錄與畫圖。不要重寫 PINN 或匯入外部作者原始碼。
3. 舊 YAML 未提供新設定時，完全沿用原本訓練與推論路徑。既有權重與 checkpoint 可繼續使用。新的實驗全部使用獨立 output directory。
4. 先執行單元測試和 CPU 小型 smoke test，再提供受控實驗命令。只有資料與運算資源可用且授權已確認，才執行完整實驗；不臆造指標。
5. 回報修改檔案、實際執行命令、測試結果、尚未執行項目、版本／seed、實驗輸出路徑及已知限制。不要以降低加權 Loss 直接宣稱輪廓準確度提升。

### 0.1 研究目的與非目標

研究問題：**固定模型、物理方程式、空間取樣分布、訓練資料與 collocation budget 時，依照先前時間區間的物理殘差調整後續時間區間的 PDE loss 權重，能否改善 EPI 輪廓演化一致性與多 Cycle rollout 準確度？**

- MUST：支援單一 transition 內的時間因果加權，保留 endpoint supervision 與 hard initial condition。
- MUST：預設關閉；可重現舊結果，並有時間分箱但 epsilon=0 的對照組。
- MUST：不增加每次訓練的 PDE collocation 點數；不改動 deposition/etch 模型架構、特徵、速度公式、物理單位、其他 loss 係數、資料切分及 rollout 時程。
- MUST NOT：新增 Cycle 3/4 真值、假造中間時間標籤、使用 5M/5E 做訓練／早停／epsilon 選擇／checkpoint selection，或將不同製程時間的殘差放入同一 prefix sum。
- OUT OF SCOPE：P1 動態輪廓／殘差自適應空間取樣，P3 多 loss 權重自適應，跨 transition 聯合訓練、time marching、改變 velocity/curvature 模型、重新訓練 feature encoder、CMA-ES 時間校正。

## 1. 原論文與 EPI 對應

Wang, S., Sankaran, S., & Perdikaris, P. (2024). *Respecting causality for training physics-informed neural networks*. Computer Methods in Applied Mechanics and Engineering, 421, 116813. DOI: https://doi.org/10.1016/j.cma.2024.116813 。預印本 (2022)：https://arxiv.org/abs/2203.07404 。

主要依據預印本 §3、Eq. (3.1)–(3.3) 及 Algorithm 1：依時間排序的殘差，使用先前殘差的指數權重、停止對權重反傳、epsilon 逐步調整，以及權重收斂診斷。論文的 IC 亦可納入時序約束；本 POC 的初始狀態已硬綁定，因此不額外增加 IC loss。本文採用時間分箱、速度尺度正規化、固定步數及對照實驗策略，是針對現有 EPI repo 的延伸設計，不是論文原始超參數或實驗結果。

## 2. 現有 repo 基線（已核對）

| 檔案／函式 | 現況與本次修改 |
|---|---|
| `src/epi_pinn/sampling.py` / `FEATURE_NAMES`, `sample_collocation_indices` | 14 維 point feature，第三欄 index 2 為 `tau`；空間使用 initial interface/contour/global pool；時間目前為 `(1e-4, 1-1e-4)` 均勻隨機散點。新增可選時間分層取樣。 |
| `src/epi_pinn/losses.py` / `levelset_derivatives`, `pde_residual`, `pde_residual_loss` | `pde_residual` 已提供逐點 Hamilton–Jacobi residual，現有 `pde_residual_loss` 直接全域 mean(square)。保留原函式，新增獨立 causal reduction。 |
| `src/epi_pinn/train.py` / `_sample_training_batch`, `_compute_training_losses`, `train_process`, `_append_log_row`, `_save_checkpoint` | 每 step 選一個 transition（round-robin），傳入 collocation indices/tau，計算物理殘差；加入配置、causal reduction、記錄與明確 checkpoint 選取策略。 |
| `src/epi_pinn/models/conditional_levelset_pinn.py` / `forward` | hard IC 下 `phi = nominal + tau * clip_distance * correction_scale * tanh(g_theta)`；nominal 啟用時為 `raw_phi0 - tau * duration_s * process_sign * average_rate`。保持模型不變。 |
| `configs/default.yaml`, `configs/ablation_full_physics.yaml` | 目前 Adam 20,000 steps、collocation batch 8192、float64、LBFGS 關閉。新增預設關閉設定及獨立 ablation config。 |
| `src/epi_pinn/training_plots.py` | 現有 plot 直接從 `pde_loss` 及係數計算 PDE contribution；需正確區分 raw 與 causal 加權值並相容舊 CSV。 |
| `src/epi_pinn/evaluate.py` / `evaluate_pair`, `evaluate_holdout` | 已提供 contour20 MAE、symmetric Chamfer、full/narrow-band MAE、Dice/IoU 及曲率相關指標；優先沿用。 |
| `scripts/train_deposition.py`, `scripts/train_etch.py`, `scripts/run_rollout.py`, `scripts/evaluate_holdout.py`, `scripts/predict_train_range.py` | 沿用現行 CLI；不改推論介面。 |

基線為 `(H,W)=(350,200)`、`phi[y,x]`、negative-inside、pixel 單位。模型分開訓練 deposition 與 etch。已知監督 transition：M1 `init→1M`、E1 `1M→1E`、M2 `1E→2M`、E2 `2M→2E`。每一段有獨立的 `duration_s` 及 `average_rate`，其局部時間 `tau` 由 0 到 1。`5M/5E` 為目前標示的 rollout holdout；如果已用於 CMA-ES 或以其結果調超參數，必須視為 calibration set，不能稱作獨立測試集。

## 3. 數學規格

### 3.1 保留物理方程式

對單一 transition $q$，$T_q>0$ 是該製程 duration (s)，$t=T_q\tau$，$\tau\in[0,1]$，$\phi$ 為 level-set field（pixel）。空間正規化座標為 $(\xi,\eta)$，$L_x,L_y$ 為既有實體座標跨度。沿用 `levelset_derivatives`：

$$
\phi_t=\frac{1}{T_q}\partial_\tau\phi_\theta,\quad
\phi_x=\frac{2}{L_x}\partial_\xi\phi_\theta,\quad
\phi_y=\frac{2}{L_y}\partial_\eta\phi_\theta.
$$

原有逐點 residual（與程式的 `eps=1e-8` 一致）：

$$
R_{q,n}=\phi_{t,q,n}+V_{n,q,n}\sqrt{\phi_{x,q,n}^2+\phi_{y,q,n}^2+10^{-8}}.
$$

$V_n$ 是既有模型輸出的帶符號法向速度（包含原有 rate、transport、curvature、learned correction 等）；不修改其計算方式。注意既有空間導數使用 point feature 的 coordinate partial derivatives；本 P2 不修正或重新定義 feature-dependent total derivatives。相關物理限制在後續獨立研究處理。

### 3.2 時間區間、每區 residual

設每次 collocation batch 有 $N$ 點，分為 $K$ 個由早到晚排列的時間區間，$i=0,\ldots,K-1$，$b_i=[i/K,(i+1)/K)$（最後一區包含 1）。對點 $n$：

$$
g_n=\min(\lfloor K\tau_n\rfloor,K-1),\qquad
n_i=\#\{n:g_n=i\},\qquad
\ell_i=\frac{1}{n_i}\sum_{n:g_n=i} R_{q,n}^2.
$$

所有區間必須非空；$\sum_i n_i=N$。基線 loss：

$$
L_{\rm raw}=\frac{1}{N}\sum_{n=1}^N R_{q,n}^2
=\sum_{i=0}^{K-1}\frac{n_i}{N}\ell_i.
$$

### 3.3 Causal gate：前期誤差決定後期權重

原論文使用前期 residual loss 的累積值。考量 deposition 與 etch 的實體速率尺度差異，P2 提供兩種 gate scale：

- `raw`：$s_q=1$，與論文形式對應；epsilon 單位為 residual squared 的倒數。
- `average_rate`（建議研究初始設定）：$s_q=\max(|\bar V_q|,s_{\min})$，$\bar V_q$ 取該 transition 既有的正值 `item["average_rate"]`（非 trainable 量），與 residual 使用相同單位。$s_{\min}=10^{-8}$ pixel/s 是數值下限；不可用當前模型輸出或可訓練 rate 代替。

$$
\tilde\ell_i=\ell_i/s_q^2,\qquad
w_0=1,\qquad
w_i=\operatorname{stopgrad}\left[\exp\left(-\epsilon\sum_{j=0}^{i-1}\tilde\ell_j\right)\right].
$$

當 $\epsilon\ge0$ 時，$1=w_0\ge w_1\ge\cdots\ge w_{K-1}\ge0$；數值下溢允許得到 0，但需記錄，不得靜默加下限。$w_i$ 不包含自身 loss，亦不使用後期 loss。每次 training step 依當前 transition 的當前 batch 重新計算，不在不同 transition、process 或 batch 之間累積 residual。stop-gradient 僅用於 gate，不可 detach $\ell_i$ 的加權乘積。

$$
\boxed{L_{\rm causal}=\sum_{i=0}^{K-1}\frac{n_i}{N}w_i\ell_i.}
$$

均等取樣 $n_i=N/K$ 時即為原論文型 $K^{-1}\sum_i w_i\ell_i$。非整除時使用 count weighting 保持 epsilon=0 與逐點平均相同。**不要除以 $\sum_i w_i$、不要再除以 $s_q^2$ 來改變實際 PDE loss 尺度、不要把 `loss.pde` 係數放入 gate。**

$$
\nabla_\theta L_{\rm causal}=\sum_i\frac{n_i}{N}w_i\nabla_\theta\ell_i.
$$

此處 count 與 gate 均不反傳。注意 tau 是模型的 input feature，仍需保持 `requires_grad_(True)` 以計算 PDE 導數；只將分箱 index 與因果權重視為非微分量。

### 3.4 Total Loss 與 Hard IC

基線的加權總 loss 不變，只替換 PDE component：

$$
L_{\rm total}^{\rm P2}=L_{\rm total}^{\rm original}-\lambda_{\rm pde}L_{\rm raw}+\lambda_{\rm pde}L_{\rm causal}.
$$

實作時直接選擇 PDE term，無需對總 loss 做數值相減。所有既有 `sdf`, `dice`, `mae`, `eikonal`, `sign`, `velocity_jacobian`, `curvature_velocity`, `normal_consistency`, `velocity_smoothness` 的定義、權重與位置不變。`loss` YAML 中其他未接線欄位不可在本次順便啟用。

Hard IC：$\phi_\theta(x,y,0)=\phi_0(x,y)$（保留現有 `forward`）。不對 endpoint data loss ($\tau=1$) 加因果 gate、不新增 soft IC。這是刻意的 P2 PDE-only 研究設計：模型仍可由 endpoint supervision 學習後期狀態，並非所有梯度都受到時間因果約束，也不是硬式 time-marching 或因果性的數學保證。

## 4. Sampling / batch contract

### 4.1 模式

`iid`：完全沿用原 `sample_collocation_indices` 的 spatial sampling 和 IID tau；只用於 legacy baseline。`stratified`：保持原 spatial indices 和空間 pool 配額，將 $N$ 個 tau 分配到 $K$ 個區間並於每個區間內隨機均勻抽樣。`training.causal.enabled=true` 必須搭配 `stratified`，避免空 bin；亦允許 `enabled=false` 使用 `stratified` 作對照。舊 config 未給 causal block 時，等同 `enabled=false, time_sampling=iid`。

建議新增 `sample_stratified_tau(n, num_bins, rng, margin=1e-4)`，可獨立測試：

```python
# 示例規格，請依 repo 型別及風格實作。
def sample_stratified_tau(n, num_bins, rng, margin=1e-4):
    if not (1 <= num_bins <= n):
        raise ValueError('num_bins must satisfy 1 <= num_bins <= n')
    counts = np.full(num_bins, n // num_bins, dtype=np.int64)
    # 餘數隨機分配，避免固定偏向早期。
    counts[rng.permutation(num_bins)[:n % num_bins]] += 1
    lo = np.maximum(np.arange(num_bins) / num_bins, margin)
    hi = np.minimum((np.arange(num_bins) + 1) / num_bins, 1.0 - margin)
    if np.any(hi <= lo):
        raise ValueError('empty time interval after applying margin')
    tau = np.concatenate([rng.uniform(a, b, size=c)
                          for a, b, c in zip(lo, hi, counts)])
    rng.shuffle(tau)
    return tau.astype(np.float64)
```

接線時可擴充 `sample_collocation_indices` 的 optional keyword args（舊參數呼叫不受影響），只替換 tau 生成；不要先生成 IID tau 再捨棄。`N` 應為實際 spatial indices 長度，並在 stratified 模式驗證它等於設定的 `collocation_batch_size`，對不合法 pool fraction（非有限、負值、總和不為 1 或 rounding 導致超額）明確報錯或用確定的配額分配方法維持原比例及總數；禁止悄悄增加點數。保留空間 indices 的 shuffle 與原 pool fallback。`tau` 獨立 shuffle 可使每個 bin 中的空間樣本在期望上遵循相同既有 pool 分布；不保證每個 bin 的 pool 比例完全相同。

`_sample_training_batch` 輸出 key 保持 `collocation_indices: np.int64[N]`, `collocation_tau: np.float64[N]`，與順序一一對齊。`_compute_training_losses` 仍從 `item["features"][indices]` 複製，將 `features[:,2]` 替換成 tau。不得直接 reshape 原 IID 或 shuffle 後的 residual 成 `[K, N/K]`，應依 bin index 聚合。

預設 N=8192、K=16：每個 bin 512 個點；每 step 的 endpoint 8192、smoothness 2048 等預算保持不變。若 N<K、無 PDE 訓練、NaN/Inf tau 或 tau 超出 [0,1]，啟用模式應明確報錯。`enabled=false, iid` 仍走舊驗證與 RNG 路徑。

## 5. Loss API 與參考 PyTorch 實作

建議放在 `losses.py` 或新增 `causal.py`（依 repo 組織擇一），不得增加 JAX 或第三方依賴。以下是獨立設計的參考實作，並非作者程式碼；Codex 應加入型別、輸入驗證及測試。

```python
import math
import torch


def causal_pde_reduction(residual, tau, *, num_bins, epsilon, scale=1.0):
    # residual/tau: [N]；same device；residual 有梯度，tau 分組無梯度。
    if residual.ndim != 1 or tau.shape != residual.shape:
        raise ValueError('residual and tau must have matching shape [N]')
    if residual.device != tau.device:
        raise ValueError('residual and tau must be on the same device')
    if not (1 <= num_bins <= residual.numel()):
        raise ValueError('invalid num_bins')
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and non-negative')
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale must be finite and positive')
    if not torch.isfinite(residual).all() or not torch.isfinite(tau).all():
        raise ValueError('non-finite residual or tau')
    if ((tau < 0) | (tau > 1)).any():
        raise ValueError('tau outside [0, 1]')

    # 保持 FP64 診斷精度；FP32 也至少在 FP32/FP64 聚合，勿使用 FP16。
    with torch.no_grad():
        bins = (tau.detach() * num_bins).floor().long().clamp(max=num_bins-1)
        counts = torch.bincount(bins, minlength=num_bins)
        if (counts == 0).any():
            raise ValueError('empty causal time bin; use stratified sampling')
    r2 = residual.square()
    raw = r2.mean()
    sums = torch.zeros(num_bins, dtype=r2.dtype, device=r2.device)
    sums = sums.scatter_add(0, bins, r2)
    per_bin = sums / counts.to(r2.dtype)
    with torch.no_grad():
        gate_loss = per_bin.detach().to(torch.float64) / (scale * scale)
        if not torch.isfinite(gate_loss).all():
            raise ValueError('non-finite normalized gate loss')
        prefix = torch.cat([gate_loss.new_zeros(1), gate_loss.cumsum(0)[:-1]])
        if not torch.isfinite(prefix).all():
            raise ValueError('non-finite cumulative gate loss')
        weights = torch.exp(-epsilon * prefix).to(r2.dtype)
    # epsilon=0 快速路徑直接沿用原 mean，確保相同 batch 的數值及梯度一致。
    causal = raw if epsilon == 0 else (weights * sums).sum() / residual.numel()
    return {'raw': raw, 'causal': causal, 'per_bin': per_bin.detach(),
            'gate_loss': gate_loss, 'weights': weights, 'counts': counts}
```

實作 `torch.isfinite(r2)` 等額外檢查以攔截平方 overflow；允許 gate 下溢至零，但不得掩蓋 NaN。若 GPU scatter-add 影響 deterministic 測試，採用固定 bin 的 masked reduction 或 deterministic-compatible 方法；不要宣稱 CUDA bitwise reproducibility。預設 float64 CPU 比較應以容差驗證；CPU/GPU 浮點順序差異可接受。

### 5.1 train.py 接線

- 新增 `pde_residual` import。disabled + iid 時維持原 `pde_residual_loss(...)`；不計算額外分組權重。
- 在 stratified 對照或 causal enabled 路徑，利用同一份 `collocation_phi`, `collocation_velocity`, `phi_x`, `phi_y`, `phi_t` 計算逐點 residual；`tau = collocation_features[:,2]` 或等價的同序 tensor。
- `scale` 依 config 取 1 或 `max(abs(item['average_rate']), rate_floor)`；不能以 batch loss 動態縮放。
- `_compute_training_losses` 將 `pde` 保留為 raw loss，新增 `pde_causal` 為實際 PDE objective（未啟用時等於 `pde`），`loss` 使用 `loss_weights['pde'] * pde_causal`。建議額外回傳 `loss_unweighted_pde`（意指僅取消因果 gate，其餘 lambda 不變）、`causal_weights`, `causal_bin_losses`, `causal_bin_counts`, `causal_gate_losses` 等 diagnostics。舊 call signature 增加 optional keyword args，或預設安全 wrapper。
- 只需一次 PDE forward/AD；不得針對每個 bin 再呼叫模型或 AD K 次。禁止把整個 residual / weighted loss detach。
- Stratified control（enabled=false）使用 `epsilon=0` 計算診斷即可；若 `loss.pde=0` 且啟用 causal，fail fast；舊 data-only config 則照常運作。
- 不修改 `levelset_derivatives`、`conditional_levelset_pinn.py`、optimizer 的原有 grad clip 或推論 signature。可用 helper 把診斷資料與可訓練 scalar 分離，避免混用 scalar 與向量。

## 6. Config schema 與 epsilon 排程

所有新增欄位建議放在 `training.causal`（非 `loss.pde` 下）。原本 `config.py` 採 YAML dict；新增解析／驗證 helper，避免各處散落的默認值。以下為完整的 P2 block，加入既有 training mapping（不要新增第二個 `training:`）：

```yaml
training:
  # existing training fields unchanged
  causal:
    enabled: false
    time_sampling: iid             # iid | stratified
    num_bins: 16
    gate_scale: average_rate       # raw | average_rate
    rate_floor: 1.0e-8            # same units as average_rate
    epsilon_mode: fixed           # fixed | schedule
    epsilon: 1.0                  # non-negative, used for fixed
    epsilon_schedule: [0.01, 0.1, 1.0, 10.0, 100.0]
    convergence_delta: 0.99       # diagnostic only in P2
```

`enabled=false` 時 effective epsilon 必須為 0。`epsilon_mode=schedule` 以 Adam training progress 做等比例分段（固定總步數，非原論文的 threshold-driven stopping）：

```python
stage = min(len(schedule) - 1, (step - 1) * len(schedule) // adam_steps)
effective_epsilon = schedule[stage]
```

各階段 epsilon 有限且非負、非遞減；`adam_steps >= len(schedule)`；單一 process 的 global Adam step 共同決定排程，不依單個 transition 的偶數／奇數 step 單獨前進。分箱、epsilon 與 gate_scale 寫入 checkpoint config；實驗記錄應含 resolved config。預設研究先比較固定 epsilon；schedule 為第二階段候選。原論文的建議序列與 0.99 門檻不是 EPI 的已校準最佳值。

`min(weights)>delta` 僅記錄為 `causal_gate_open`（且 epsilon>0、K>1 時才有診斷意義），不可當作訓練停止或正確解的保證：最後 bin 的 loss 未出現在任何後續 gate。另記 raw last bin residual、全域 raw PDE、各 bin loss。K=1 時所有 weight=1，應可測試但不作主要實驗。

`enabled=true` 或 stratified-control 的 P2 實驗統一使用 Adam；`training.use_lbfgs=true` 且 `lbfgs_steps>0` 時，對 P2 路徑明確報錯並說明 P2 v1 不支援，因為權重隨 closure 重算會使 line search 目標與 stop-grad 梯度不一致。legacy IID 模式不改原 LBFGS。未來另行設計 frozen-gate LBFGS 才擴充。

## 7. Logging、checkpoint 與 reproducibility

### 7.1 Training CSV

保留現有 `<process>_training.csv` 所有欄位。`pde_loss` 繼續表示未加權的原始 MSE；P2/stratified 路徑新增：

| 欄位 | 定義 |
|---|---|
| `pde_causal_loss` | 實際加入 total 的 PDE component（未乘 lambda） |
| `loss_unweighted_pde` | 將 causal PDE component 替換成 raw PDE component 的總 loss |
| `causal_epsilon` | 當前 effective epsilon |
| `causal_stage` | fixed=0；schedule 為 0-based stage |
| `causal_scale` | gate_scale 所用 $s_q$ |
| `causal_min_weight`, `causal_mean_weight`, `causal_last_weight` | temporal gate 統計 |
| `causal_last_bin_raw_loss` | 最晚時間 bin 的未加權 residual MSE |
| `causal_gate_open`, `causal_zero_weight_bins` | 診斷（非 early-stop） |

另輸出 `logs/<process>_causal_bins.csv`（long format），每個 log event 每 bin 一列：`step,transition_id,bin_index,tau_lo,tau_hi,point_count,pde_bin_raw_loss,pde_bin_gate_loss,causal_weight,epsilon,scale`。保證 log 含 step 1、final step、各 transition 在每個 log interval 皆至少一次（現有 round-robin + log_every=100 會固定記錄單一 transition，建議 P2 在 log window 內記錄連續一輪，每個 transition 一次，並避免重複 step）；不可混淆 M1/M2 或 E1/E2。不要把含 grad 的 Tensor 持久化到 rows，寫入 detached CPU scalars。

`training_plots.py`：原始曲線仍顯示 `pde_loss`，weighted contribution 使用 `lambda_pde * pde_causal_loss`（若欄位存在），舊 CSV fallback 為 `lambda_pde * pde_loss`。新增可選 causal plot（例如 `figures/<process>_causal_training.png`）：分 transition 的時間權重 heatmap、raw bin residual heatmap、raw vs causal PDE 曲線、epsilon 曲線。log scale 遇零要以顯示專用 epsilon 處理，勿修改 CSV 原始值。

### 7.2 Checkpoint：避免加權 loss 造成虛假最佳

現有 `train_process` 的 `best_loss` 是隨機 batch total，且 periodic save 會寫到同一 `<process>_best.pt`，因此不可直接用它比較因果與非因果模型。為最小化研究混淆，P2 v1 採固定 Adam budget、**final checkpoint 為主要實驗模型**：

- legacy 路徑完全保留原選取與命名，不修其他既有行為。
- 所有受控 P2 實驗（legacy IID 對照也需使用相同 final checkpoint protocol；可在 `training` 新增獨立 `checkpoint_selection: legacy|final`，預設 legacy，三組設 final）保存 `<process>_last.pt`（或 `<process>_final.pt`，全組統一），periodic checkpoint 如需保存用獨立命名。最後一次 optimizer step 完成後，再存最終 state。
- 為維持既有 rollout 讀取 `<process>_best.pt` 的相容性，final 模式同時將最終 state 以該名稱保存（或使用明確相容的選取參數），manifest 註明 `checkpoint_selection=final`；不得宣稱它是最低 loss 模型。`best_loss` 欄位如須相容，註明只是歷史或 final-batch 診斷，不用於模型選取；另記 `selection_step`。依現有 loader 驗證 `model_state_dict`,`process_name`,`config` 等 schema 保持相容。
- 不因 `min(w)`、causal total 或 holdout 誤差提早停止／挑 checkpoint。若後續需要 model selection，獨立加入固定 training-only probe 或 validation split，所有對照共同使用未加因果 gate 的評估準則。
- 記錄 git SHA、Python/Torch 版本、device/dtype、seed、resolved config、資料切分、實際 step 數、總 collocation 點數、wall time。舊 checkpoint 載入與 rollout 不受 P2 影響；本次不宣稱支援 optimizer 中途 resume。

## 8. Ablation 設計與命令

所有實驗從相同 `configs/ablation_full_physics.yaml` 複製，僅改下表允許的變數、seed 與 `project.output_dir`，不得用預設 config 與 full physics 混比。`checkpoint_selection: final`、Adam 20,000、同 seed、同 training data、同初始化、同 spatial fractions、同原有 loss weights，LBFGS 關閉。先以 100–500 steps 做功能 smoke test，5,000 steps 做小規模 screening（不得以 holdout 指標選最佳 epsilon），再做完整實驗。主實驗建議至少 seeds 42/43/44。

| ID | `enabled` | `time_sampling` | `num_bins` | `gate_scale` | epsilon | 目的 |
|---|---:|---|---:|---|---|---|
| A0 | false | iid | 16（忽略） | average_rate（忽略） | 0 | 原時間取樣 baseline，final protocol |
| A1 | false | stratified | 16 | average_rate | 0 | 分層取樣本身的效益 |
| B1 | true | stratified | 16 | average_rate | 0.1 | 弱 causal |
| B2 | true | stratified | 16 | average_rate | 1 | 主候選 |
| B3 | true | stratified | 16 | average_rate | 10 | 強 causal |
| B4（選配） | true | stratified | 16 | average_rate | schedule | 逐步增強 |
| B5（選配） | true | stratified | 16 | raw | 依 raw residual scale 預先指定 | 檢查無尺度正規化的論文型 gate |

主要因果對比 B2 vs A1；A1 vs A0 為 sampling 對比。另做 `enabled=true, epsilon=0` 與 A1 的 equivalence test。可考慮 K=8/32 的敏感度分析，但不能與首次 P2 比較同時改 K；K 改變會改 prefix sum 長度及 gate 強度，需報告 epsilon 交互作用。不要直接比較不同 epsilon 的 weighted total loss。

建立 config 例 `configs/ablation_p2_{a0_iid,a1_stratified,b1_eps01,b2_eps1,b3_eps10}.yaml`（建議新檔，允許生成腳本），輸出如 `artifacts/ablation_p2_b2_eps1/seed42/`。對每個 run 使用一致資料／速率設定，若使用 `--infer-missing-rates`，先確認 inference 不從 holdout target 得到訓練／rollout 使用的速度；若目前 pipeline 會用 holdout 實測速率，需改成合法的先驗已知 recipe rate 或另外標示為 known-rate calibration，不得聲稱獨立預測。不要為了 P2 改變資料來源或悄悄重估 speed。

命令例（新 config 由 Codex 產生後才可執行；原 CLI 已存在）：

```bash
python -m pip install -e .
python -m unittest discover -s tests
CFG=configs/ablation_p2_b2_eps1.yaml
python scripts/preprocess_data.py --config "$CFG" --split all
python scripts/train_deposition.py --config "$CFG" --infer-missing-rates
python scripts/train_etch.py --config "$CFG" --infer-missing-rates
python scripts/predict_train_range.py --config "$CFG" --infer-missing-rates
python scripts/run_rollout.py --config "$CFG" --infer-missing-rates
python scripts/evaluate_holdout.py --config "$CFG"
python scripts/plot_training_losses.py --config "$CFG"
```

如需在 research 評估中避免 holdout 重複使用，先鎖定主要 config 與預先約定的比較項，才執行最終 holdout 評估；探索性比較另標示，不把最好的 holdout 結果當成獨立泛化估計。若資料／GPU／授權不足，輸出可重現命令與 smoke 結果即可。

## 9. 評估指標與研究驗收

### 9.1 物理一致性（必要）

每個 transition 使用獨立固定 evaluation-only 空間 points、固定 stratified tau，對所有模型採相同點集及物理導數計算方法；不使用 training batch 作唯一評估。可用原 PDE residual helper 建立診斷腳本，例如 `scripts/evaluate_causal_residuals.py`，只做 evaluate；保留 autograd 對 input 的需求，勿使用全域 `torch.no_grad()` 包住 PDE derivative；不執行 optimizer step。輸出 raw MSE by bin、各 process/transition 的 raw MSE、early/late residual、正規化 gate loss、最大 bin MSE。必要時以相同數量的均勻 global points 補一組評估（和 training pool 指標分開）。比較相同物理單位，或以 fixed average_rate 正規化後分製程報告。

### 9.2 輪廓與多 Cycle rollout（必要）

沿用 `evaluate_pair`：

- 主要：`zero_contour_symmetric_chamfer_px`（5M/5E 分別報告）、`contour20_y_mae_px`、`narrow_band_levelset_mae`。
- 次要：`contour20_symmetric_chamfer_px`、`full_field_levelset_mae`、`material_mask_dice` / `material_mask_iou`（實際 key 依 evaluate.py）、輪廓曲率統計與 `zero_contour_component_count`。
- In-sample：1M、1E、2M、2E replay；multi-cycle：從 2E rollout，依既有 schedule 比較 5M/5E。Cycle 3/4 若無實測資料，只能報告 predicted contours、物理 residual 及合理性診斷；不得計算或宣稱真值 contour error。
- 暫態：固定輸出 tau=[0,0.25,0.5,0.75,1] 的輪廓圖，需與相同 spatial grid 及前處理一致。無中間時間真值，不將 raw residual 或輪廓平滑性等同真實暫態準確度。若有解析平面常速 level-set benchmark，另報告 synthetic transient error，明確區別真實製程資料。
- 所有 rollout 的 `reinitialize_sdf_each_step`、`interface_smoothing_sigma_px`、schedule、rate 與起點一致，避免 smoothing 造成假效益。若比較 smoothing on/off，獨立記錄。

### 9.3 研究成功門檻（建議、非論文保證）

先以 A1 為控制，報告每 seed 與 mean ± std；以 B2 為預先指定主候選。定義相對改善 $100(A1-B2)/A1$，對零分母使用 absolute difference。建議 POC 判定：平均 5M/5E zero-contour Chamfer（分別與合併）至少一個有改善、另一個惡化不超過 5%；兩者等權平均降低至少 5%，且 narrow-band MAE 不惡化超過 5%，不增加非物理額外 contour components；固定 probe 的 raw residual 與每 bin 分布不可出現明顯未學習的後期區域（如 late-bin mean MSE 相對 A1 惡化超過 10%，需列為風險並解釋）。這些是提案門檻，須在正式實驗前鎖定，並與使用者的製程公差對齊；非已驗證 KPI。三 seed 只作探索性證據，不宣稱統計顯著性。功能驗收與研究效益驗收分開；未達門檻仍可交付功能實作，結果如實記錄。

### 9.4 建議輸出

`p2_ablation_summary.csv`：run_id, process/state, seed, N, K, epsilon/mode, gate_scale, steps, checkpoint_selection, raw_pde_probe, contour metrics, runtime, data split role。保留單次 run 的原始 CSV/圖與 resolved config，無測量值用 NA 並說明原因。

## 10. 測試規格（Codex MUST 實作）

建議 `tests/test_causal_training.py` 與 `tests/test_causal_sampling.py` 使用 repo 現有 unittest 風格；新增 wiring/plot regression tests。所有 unit tests 使用小型 CPU tensors、synthetic data，不能依賴私有 workbook 或 GPU。

| ID | 測試內容 | 驗收 |
|---|---|---|
| T01 | raw reducer regression | 對相同 residual/tau、epsilon=0，loss 等於 `residual.square().mean()`；gradient 等於原始 mean 梯度。 |
| T02 | 手算權重 | residual `[1,2,3]`, tau `[0.1,0.4,0.8]`, K=3, scale=1, epsilon=1；per-bin `[1,4,9]`，w=`[1, exp(-1), exp(-5)]`，causal=`(1+4*exp(-1)+9*exp(-5))/3`。 |
| T03 | Stop gradient | 權重 `requires_grad=False`；對 T02，`dL/dr_i=2*w_i*r_i/N`，與手算一致；第一區 gradient 不受後區 residual 的 gate 導數污染。 |
| T04 | Prefix monotonicity | `w[0]=1`；weights 非遞增；變大某個早期 bin 的 loss，只抑制後續 bin 的權重；改最後 bin 不影響任何 gate。 |
| T05 | Unequal counts | N=7,K=3；每 bin 非空；epsilon=0 等價 raw；epsilon>0 符合 count-weighted formula。 |
| T06 | Shuffle invariance | 同步 permute residual/tau 後 per-bin、loss、weight 與原值一致；gradient 經逆排序後一致（容差比較）。 |
| T07 | Tau boundary & bad inputs | 0、1、exact bin edge 分配正確；empty bin、N<K、tau 越界、NaN/Inf、epsilon<0、scale<=0、無效 config 均報可理解錯誤。 |
| T08 | Scale invariance (gate only) | 同時將 residual 與 average_rate 乘正數 a，weights 不變、raw/causal loss 乘 a²；同一 transition 不跨 batch 累積。 |
| T09 | Sampling budget/reproducibility | 相同 seed 的 stratified indices/tau 可重現，N=8192,K=16 每 bin 512；N 不整除也無空 bin；pool/總點數不變；舊 IID 路徑相同 seed 保持原輸出。 |
| T10 | Hard IC | 既有 model forward 在 tau=0 對不同 config 仍等於 raw_phi0，含兩種 process sign；模型 state dict keys/shapes 不變。 |
| T11 | Loss wiring | 使用 synthetic transition 執行 `_compute_training_losses`，除 PDE replacement 外其他 losses 值相同（相同 batch）；`total = base_other + lambda_pde * causal`；gradient 有限、非零。 |
| T12 | Isolation | 使用 M1/M2 不同 residual 計算，互不影響 weights；兩 process independent；不拿上一個 step 累積 loss。 |
| T13 | Config & optimizer | absent block 走舊路徑；disabled data-only 可運作；enabled+no PDE/invalid bins 報錯；P2+LBFGS 明確不支援；schedule 邊界及 step 預算正確。 |
| T14 | Logging/plot | raw 與 weighted PDE contribution 皆正確；long CSV 每組 counts 總和=N，bin 有序；每個 transition 均被記錄；舊 CSV plot fallback 無錯。 |
| T15 | Checkpoint protocol | final 模式最後 state 由相同 final step 選出、periodic 不覆寫語意、原 rollout loader 可讀；legacy checkpoint load regression。 |
| T16 | Synthetic physics | 平面常速解析解 `phi(x,t)=x-v*t`（Vn=v，保留 eps 誤差容差），PDE residual 接近 0、gate 接近 1；以可訓練 toy 模型驗證 autograd。 |

T02 手算 causal loss 約 0.844053（以公式值為準，測試中用 `math.exp` 計算期望值）。建議 float64 `rtol=1e-10, atol=1e-12`，float32 依 dtype 使用合理容差。加上極小／極大 epsilon、K=1、gate underflow、FP32/FP64 測試。CPU smoke 應以小尺寸 synthetic transition 執行至少數次 Adam 更新、輸出 checkpoint 及 logs，不得只測 standalone loss helper。跑完整既有 `unittest discover`，如環境依賴不足則列出未執行原因。

## 11. 交付清單與實作順序

- [ ] 取得適用授權／研究使用範圍確認（前置條件）。
- [ ] 新增 config parser、sampling helper、causal reducer 及測試 T01–T09。
- [ ] 接線 train loop，保持 legacy 與所有既有 loss；測試 T10–T13。
- [ ] 新增 CSV 與 plotting、final checkpoint protocol；測試 T14–T15。
- [ ] synthetic physics T16、CPU smoke、完整既有測試。
- [ ] 新增 P2 ablation configs 或可重現生成器；每次 run 分離 artifacts。
- [ ] 更新 README（研究方法、授權警示、參數、指標與命令）；附本規格與變更說明。
- [ ] 提供評估 residual 的固定 probe 工具及報表；有資源才執行 full runs，報告成功或失敗的真實結果。

Definition of Done：功能上所有可執行測試通過、epsilon=0 對照成立、PDE-only integration 完整、checkpoint/plot 相容、預算不變；研究上依 §9 真實呈現結果，不以加權 loss 或原論文結果替代 EPI 證據。

## 12. 參考來源及限制

1. Wang et al., 2022 preprint, §3 Eq. (3.1)–(3.3), Algorithm 1（PDF 印刷頁 6–8）：https://arxiv.org/pdf/2203.07404 。
2. Wang et al., 2024 journal publication, CMAME 421, 116813：https://doi.org/10.1016/j.cma.2024.116813 。正式期刊標題略短於 arXiv 標題。
3. 原作者研究 repo 的授權及專利聲明：https://github.com/PredictiveIntelligenceLab/CausalPINNs 。只用於授權提醒，未複製其實作；專利實際狀態、範圍與適用性未做法律查核。
4. EPI PINN repo：https://github.com/minchieh-tsai/PINN/tree/master 。已讀 `sampling.py`, `losses.py`, `train.py`, `config.py`, `conditional_levelset_pinn.py`, `evaluate.py`, `training_plots.py`, `README.md`, `configs/default.yaml`, `configs/ablation_full_physics.yaml` 與部分 tests。實際工作分支／本地未提交修改未知，Codex 需重新確認。

**設計決策與限制：** K=16、average-rate gate scaling、stratified tau、固定 budget epsilon schedule、PDE-only、final checkpoint、暫不支援 P2 LBFGS 和研究門檻皆為本規格建議，非使用者先前指定或論文證實之 EPI 最佳設定。資料與中間真值有限；不保證改善。沒有在本次交付修改 repo、執行程式測試、訓練或驗證商業授權。
