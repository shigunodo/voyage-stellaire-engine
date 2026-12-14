# voyage-stellaire-engine

ウェブアプリ「[Voyage Stellaire - 恒星進化計算室](https://solarphys.com/voyage-stellaire/)」に使われている恒星進化計算コードと、そのテストコード。

恒星進化コード [MESA](https://mesastar.org/) の設計と物理に倣った、軽量の 1 次元恒星進化エンジンを Rust で実装したもの。
アプリではこれを WebAssembly にして、ブラウザの中 (Web Worker) で計算する。
MESA r26.04.1 の物性モジュール (状態方程式・不透明度・核反応率・ニュートリノ) から書き出した表を使い、
MESA の実装の一部 (核反応の遮蔽など) を Rust に移植しているので、MESA (LGPL-3.0) の派生物にあたる。
MESA の利用条件に従い、ここにソースコードを公開する。アプリの画面 (UI) のコードは含まない。

The stellar evolution engine of the web app "Voyage Stellaire", written in Rust after the design and physics of MESA,
together with the tools used to export MESA microphysics tables and to compare against MESA reference runs.
It is a derivative work of MESA and is released under the LGPL-3.0-or-later.

## できること

- 0.7〜40 M☉ の星を、前主系列から一生の終わり近くまで計算する。組成は太陽並み (Z = 0.014) と、金属の少ない種族 II (Z = 0.0001)。
  - 軽い星・中くらいの星: 漸近巨星分枝 (AGB) の最初の熱パルス、またはそれより前に星風で外層を失った所まで
  - 重い星: 中心の炭素の枯渇まで (外層を失った後も、ヘリウムの星 (ウォルフ・ライエ星) として続ける)
- 解法: Henyey 法 (陰的解法、ブロック三重対角の線形系)。ヤコビアンは前進モードの自動微分 (`Dual<N>`) で組み立てる
- 物性: MESA から書き出した表 (EOS・不透明度・核反応率・熱的ニュートリノ) の双三次エルミート補間。核反応は basic.net の 8 核種と炭素燃焼、遮蔽は Chugunov, DeWitt & Yakovlev (2007) を MESA から移植
- 対流: 混合距離理論 (MLT)、水素を燃やす対流コアの指数型オーバーシュート、殻の上の対流層の内側の縁の Ledoux 判定
- 星風: MIST と同じ組み合わせ (Reimers・Blöcker・Vink et al. 2001・Nugis & Lamers 2000・de Jager et al. 1988)。
  実験的な強い星風 (`--superwind`: 明るい赤色超巨星の Vink & Sabhahit 2023、ウォルフ・ライエ星の Sander & Vink 2020) も選べる
- 短すぎて計算しない段階の扱い: ヘリウムフラッシュは、同じ質量と組成の分布を持つ ZAHB (中心で He が静かに燃える状態) の星を作り直して飛ばす。
  強い星風で外層が短時間に剥がれる区間は、外層を取り除いた星を作り直して飛ばす
- メッシュの調整 (層の分割・統合)、時間刻みの制御

## 中身

| パス | 内容 |
|---|---|
| `crates/stellar-core` | 物理と数値解法。単体テスト (各ファイルの `mod tests`) と、主系列に入るまでを実際に計算する統合テスト (`tests/evolution.rs`) を含む |
| `crates/stellar-cli` | ネイティブの実行と MESA との比較の CLI (`stellar`) |
| `crates/stellar-wasm` | ブラウザ向けの wasm バインディング (wasm-bindgen) |
| `data/tables`・`data/tables_z0001` | 物性表 (Z = 0.014 と Z = 0.0001)。MESA から書き出した表を 1 点おきに間引いて f32 にしたもの。アプリが配信するものと同じ |
| `tools/mesa/` | MESA と MESA SDK の用意 (`setup.sh`)、物性表の書き出し (`export/`、Fortran から MESA のモジュールを呼ぶ)、使われた物性の内訳の確認、MESA の参照計算 (`reference/`。ヘリウムフラッシュを通す計算を含む) |
| `tools/compare/` | MESA・MIST との比較、全質量が最後まで計算できるかの確認 |
| `tools/eta/eta_grid.sh` | 精度の評価に使う一生の計算を、全質量・2 組成でまとめて走らせる |

## ビルドとテスト

必要なもの: Rust (stable)。wasm を作るなら `wasm32-unknown-unknown` と wasm-pack 0.15 以上。

```bash
cargo test --release        # テスト (物性表は data/tables・data/tables_z0001 を使う。合わせて 1 分ほど)
cargo build --release       # CLI は target/release/stellar
wasm-pack build crates/stellar-wasm --release --target web   # ブラウザ向け (crates/stellar-wasm/pkg に出力)
```

テストの中身:

- 単体テスト: Lane–Emden の解 (n = 0・1 の解析解、n = 3 の ξ₁ など)、ブロック三重対角の解法、自動微分と差分の照合 (MLT・EOS・ニュートリノ)、
  表の補間 (なめらかな関数の再現、反応率の崖での単調性)、物性の表引き (太陽中心の条件の圧力・不透明度・核反応)、He 燃焼後の組成の層、質量放出の大きさ
- 統合テスト (`tests/evolution.rs`): 1 M☉ と 5 M☉ の星を前主系列から主系列の始まり (ZAMS) まで計算し、光度・有効温度・年齢が妥当な範囲にあるか、
  金属の少ない星が同じ質量の太陽並みの星より高温で明るいか、UI に渡すスナップショットの並びが説明どおりか

## 1 つの星を計算する

```bash
# 1 M☉ (Z = 0.014) を前主系列から主系列の終わりまで。履歴を TSV で標準出力へ、経過を標準エラーへ
./target/release/stellar evolve 1.0 > run.tsv
# 5 M☉ を一生の終わり近く (最初の熱パルス) まで。1.2 M☉ 以上はアプリと同じく --ov (指数型オーバーシュート f = 0.016)
./target/release/stellar life 5.0 0.014 --ov > life5.tsv
# 金属の少ない星 (種族 II) は表を切り替える
STELLAR_TABLES=data/tables_z0001 ./target/release/stellar life 0.8 0.0001 > life08.tsv
# 25 M☉ を実験的な強い星風で
./target/release/stellar life 25 0.014 --ov --superwind > life25sw.tsv
```

表の場所は環境変数 `STELLAR_TABLES` (既定 `data/tables`)。`stellar life` の主なオプション:

| オプション | 内容 |
|---|---|
| `--ov` | 水素を燃やす対流コアに指数型オーバーシュート (f = 0.016、f0 = 0.008) |
| `--superwind` | 実験的な強い星風 (Vink & Sabhahit 2023・Sander & Vink 2020) |
| `--eta η` | 赤色巨星の風 (Reimers) の η。既定は Z ≥ 0.001 で 0.1、それ未満で 0.3 |
| `--max-steps K` | 最大のモデル数 (既定 20000) |
| `--max-age T` | 年齢 T [年] を超えたら打ち切る |
| `--profiles <dir>` | 節目のモデルの各層の量を `<dir>` に書く |

終わり方は標準エラーの最後の行 (`end: ThermalPulse` など) に出る。

## MESA と比べる

```bash
tools/mesa/setup.sh                       # MESA r26.04.1 と MESA SDK 26.6.1 を ~/mesa-stack に用意してビルド (約 2.3 GB)
tools/mesa/reference/run.sh 1M_MS         # MESA の参照計算 (同じ物理の設定。Z を与えると組成を置き換える)
python3 tools/compare/compare_history.py run.tsv ~/mesa-stack/runs/1M_MS/LOGS/history.data
python3 tools/compare/compare_life.py life5.tsv ~/mesa-stack/runs/5M_late/LOGS/history.data
./target/release/stellar compare-profile ~/mesa-stack/runs/1M_MS/LOGS/profile1.data   # 各層の EOS・不透明度・ε_nuc を MESA の値と照合
tools/mesa/reference/flash_full.sh 17M_flash   # ヘリウムフラッシュを通す参照計算 (前主系列から)
```

参照計算の一覧は `tools/mesa/reference/inlist_*` (1M_MS・1M_late・5M_MS・5M_late・20M_late・08M_late_pop2 と、フラッシュを通す計算)。

一生の計算をまとめて評価するとき:

```bash
tools/eta/eta_grid.sh                     # 21 質量 × 2 組成 (と強い星風の 8 質量 × 2 組成) を data/eta に (並列数 JOBS、既定 12。数時間)
python3 tools/compare/eval_eta.py mesa    # MESA の参照計算と節目の年齢・HR 図を比べる
python3 tools/compare/eval_eta.py mist    # MIST v1.2 の等時曲線 (data/mist に置く) と比べる
tools/compare/life_grid.sh                # 0.8〜40 M☉ が最後まで計算できるか (種族 II は環境変数 Z=0.0001)
tools/compare/mass_grid.sh                # 0.7〜40 M☉ が主系列の終わりまで計算できるか
```

## 物性表を作り直す

```bash
tools/mesa/export/build_and_run.sh data/raw/tables 0.014      # MESA から f64 の表を書き出す (約 66 MB)
./target/release/stellar pack-tables data/raw/tables data/tables --stride 2
tools/mesa/export/check_fracs.sh 0.014                         # 表の範囲で MESA の中のどの物性が使われたかを数える
```

## ライセンス

- ソースコード: LGPL-3.0-or-later ([LICENSE](LICENSE)、LGPL が参照する GPL-3.0 は [COPYING](COPYING))。
- 物性表 (`data/`) は MESA の物性データから作ったもの。元のデータはそれぞれの出典の条件に従う。
- 使ったときは、MESA の論文 (Paxton et al. 2011, 2013, 2015, 2018, 2019; Jermyn et al. 2023) と、使われている物性データの論文を引用してください。

## 更新履歴

- v1.0.0 (2026 年 12 月 14 日): 公開

## 参考文献

この README で挙げた文献。

### MESA

- Paxton, B., Bildsten, L., Dotter, A., Herwig, F., Lesaffre, P. & Timmes, F. (2011). Modules for Experiments in Stellar Astrophysics (MESA). ApJS 192, 3. [doi:10.1088/0067-0049/192/1/3](https://doi.org/10.1088/0067-0049/192/1/3)
- Paxton, B., Cantiello, M., Arras, P., Bildsten, L., Brown, E. F., ほか 6 名 (2013). Modules for Experiments in Stellar Astrophysics (MESA): Planets, Oscillations, Rotation, and Massive Stars. ApJS 208, 4. [doi:10.1088/0067-0049/208/1/4](https://doi.org/10.1088/0067-0049/208/1/4)
- Paxton, B., Marchant, P., Schwab, J., Bauer, E. B., Bildsten, L., ほか 8 名 (2015). Modules for Experiments in Stellar Astrophysics (MESA): Binaries, Pulsations, and Explosions. ApJS 220, 15. [doi:10.1088/0067-0049/220/1/15](https://doi.org/10.1088/0067-0049/220/1/15)
- Paxton, B., Schwab, J., Bauer, E. B., Bildsten, L., Blinnikov, S., ほか 8 名 (2018). Modules for Experiments in Stellar Astrophysics (MESA): Convective Boundaries, Element Diffusion, and Massive Star Explosions. ApJS 234, 34. [doi:10.3847/1538-4365/aaa5a8](https://doi.org/10.3847/1538-4365/aaa5a8)
- Paxton, B., Smolec, R., Schwab, J., Gautschy, A., Bildsten, L., ほか 12 名 (2019). Modules for Experiments in Stellar Astrophysics (MESA): Pulsating Variable Stars, Rotation, Convective Boundaries, and Energy Conservation. ApJS 243, 10. [doi:10.3847/1538-4365/ab2241](https://doi.org/10.3847/1538-4365/ab2241)
- Jermyn, A. S., Bauer, E. B., Schwab, J., Farmer, R., Ball, W. H., ほか 17 名 (2023). Modules for Experiments in Stellar Astrophysics (MESA): Time-dependent Convection, Energy Conservation, Automatic Differentiation, and Infrastructure. ApJS 265, 15. [doi:10.3847/1538-4365/acae8d](https://doi.org/10.3847/1538-4365/acae8d)

### MIST

- Choi, J., Dotter, A., Conroy, C., Cantiello, M., Paxton, B. & Johnson, B. D. (2016). Mesa Isochrones and Stellar Tracks (MIST). I. Solar-scaled Models. ApJ 823, 102. [doi:10.3847/0004-637X/823/2/102](https://doi.org/10.3847/0004-637X/823/2/102)

### 核反応の遮蔽

- Chugunov, A. I., Dewitt, H. E. & Yakovlev, D. G. (2007). Coulomb tunneling for fusion reactions in dense matter: Path integral Monte Carlo versus mean field. Phys. Rev. D 76, 025028. [doi:10.1103/PhysRevD.76.025028](https://doi.org/10.1103/PhysRevD.76.025028)

### 星風

- Reimers, D. (1975). Circumstellar absorption lines and mass loss from red giants. Memoires of the Societe Royale des Sciences de Liege 8, 369–382. [ADS](https://ui.adsabs.harvard.edu/abs/1975MSRSL...8..369R)
- de Jager, C., Nieuwenhuijzen, H. & van der Hucht, K. A. (1988). Mass loss rates in the Hertzsprung-Russell diagram. A&AS 72, 259–289. [ADS](https://ui.adsabs.harvard.edu/abs/1988A&AS...72..259D)
- Blöcker, T. (1995). Stellar evolution of low and intermediate-mass stars. I. Mass loss on the AGB and its consequences for stellar evolution. A&A 297, 727. [ADS](https://ui.adsabs.harvard.edu/abs/1995A&A...297..727B)
- Nugis, T. & Lamers, H. J. G. L. M. (2000). Mass-loss rates of Wolf-Rayet stars as a function of stellar parameters. A&A 360, 227–244. [ADS](https://ui.adsabs.harvard.edu/abs/2000A&A...360..227N)
- Vink, J. S., de Koter, A. & Lamers, H. J. G. L. M. (2001). Mass-loss predictions for O and B stars as a function of metallicity. A&A 369, 574–588. [doi:10.1051/0004-6361:20010127](https://doi.org/10.1051/0004-6361:20010127)
- Sander, A. A. C. & Vink, J. S. (2020). On the nature of massive helium star winds and Wolf-Rayet-type mass-loss. MNRAS 499, 873–892. [doi:10.1093/mnras/staa2712](https://doi.org/10.1093/mnras/staa2712)
- Vink, J. S. & Sabhahit, G. N. (2023). Exploring the Red Supergiant wind kink. A&A 678, L3. [doi:10.1051/0004-6361/202347801](https://doi.org/10.1051/0004-6361/202347801)
