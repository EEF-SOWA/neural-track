# Neural Track

**한국어** | [English](README.en.md)

**Rust로 만든 macOS·Windows용 온디바이스 AI 마스터링 플러그인입니다.**

<p align="center"><img src="docs/neural-track-ui.png" width="860" alt="Neural Track 에디터: 실시간 스펙트럼 위의 적용 EQ 곡선, 고니오미터, 마스터 어시스턴트, 네 개의 처리 모듈, 믹스 체크, 트랙 목록, 레벨 미터"></p>

*플러그인의 실제 에디터 코드로 렌더링한 이미지이며, 설정과 레벨은 예시 값입니다.*

## 다운로드

**[최신 릴리스 받기](https://github.com/EEF-SOWA/neural-track/releases/latest)**

- **macOS**(Apple silicon): `Neural-Track-macOS.zip` (Neural Track VST3·CLAP·독립 실행 앱, Neural Track Send VST3·CLAP). `.vst3`는 `~/Library/Audio/Plug-Ins/VST3/`, `.clap`은 `~/Library/Audio/Plug-Ins/CLAP/`, `.app`은 `/Applications/`에 복사하세요.
- **Windows x64**: `Neural-Track-Windows-x64.zip`. `.vst3`는 `C:\Program Files\Common Files\VST3\`, `.clap`은 `C:\Program Files\Common Files\CLAP\`에 복사하세요. `.exe`는 설치 없이 바로 실행할 수 있습니다. 아직 Windows 호스트에서 테스트하지 않았습니다.

macOS 빌드는 ad-hoc 서명만 되어 있고 공증되지 않아 처음에 차단될 수 있습니다. 해결 방법과 전체 설치 경로는 ZIP 안의 `INSTALL.txt`를 참고하세요.

Neural Track은 믹스를 측정해 글루, 폭, 게인 스테이징을 제안하고, 톤을 레퍼런스 마스터에 맞추며,
결과를 목표 라우드니스와 피크 실링 안으로 유지합니다. 모든 제안은 화면에 표시되고, 직접 조절하거나
수동 컨트롤에 그대로 옮길 수 있습니다. [nice-plug](https://crates.io/crates/nice-plug)와 egui로
만들었습니다.

- **마스터 어시스턴트**: 음악을 계속 따라가거나, 10초 동안 듣고 값을 고정합니다(`HOLD`). `APPLY AI`를
  누르면 제안 값이 노브에 적용됩니다.
- **톤 타깃**: 내장 곡선이나 에디터에 끌어다 놓은 마스터 WAV에 맞춰 10밴드 EQ를 자동으로 맞춥니다.
- **마스터링 체인**: 노드를 끌어 조절하는 3밴드 EQ, 다이내믹 톤 컨트롤, 3밴드 컴프레서와 글루 컴프레서,
  스테레오 폭, 소프트 클리퍼, 샘플 간 피크를 검출하는 룩어헤드 리미터로 구성됩니다.
- **미터링**: 입력·출력 스펙트럼, 고니오미터, 상관도, 라우드니스, 게인 리덕션을 보여 주고, 믹스
  체크가 믹스 단계에서 고쳐야 할 문제를 알려 줍니다.
- **게인 매칭 A/B**: 바이패스와 같은 라우드니스로 비교합니다.
- **Neural Track Send**(보조 플러그인): 개별 트랙에 걸면 Neural Track이 트랙별 레벨을 표시하고 보컬
  마스킹과 밸런스 문제를 알려 줍니다. 오디오는 바꾸지 않으며, `Role`(`Other`, `Vocal`, `Drums`,
  `Bass`, `Music`)과 `Send`(켬/끔, 기본 켬 — 플러그인을 제거하지 않고 전송을 일시 중지/재개)
  두 파라미터를 제공합니다.

## 포맷과 요구 사항

| | Neural Track | Neural Track Send |
|---|---|---|
| VST3 | 지원 | 지원 |
| CLAP | 지원 | 지원 |
| 독립 실행 앱 | 지원 | 미지원 |
| AU / AAX | 미지원 | 미지원 |

- macOS와 Windows x64를 지원합니다. Apple silicon의 macOS 15.8에서만 테스트했으며, Intel Mac, Windows,
  Linux에서는 테스트하지 않았습니다.
- 스테레오 입력, 스테레오 출력입니다. 레이턴시는 120샘플(48 kHz에서 2.5 ms)이며 호스트에 보고합니다.
- 소스에서 빌드하려면 [빌드와 설치](#빌드와-설치)를 참고하세요.

## 작동 방식

여기서 "AI"는 플러그인 바이너리에 함께 컴파일된 작은 MLP입니다. 플러그인은 200 ms마다 입력 신호를
측정하고 **오디오 스레드에서** 추론한 뒤, 예측한 네 가지 설정을 마스터링 체인에 섞습니다. 모델
런타임, 클라우드 호출, 메모리 할당, 네트워크 의존성이 모두 없습니다.

> **출처:** 배포되는 가중치는 사람이 직접 작성한 결정론적 기준 마스터링 정책을 합성 믹스 측정값으로
> 증류한 것입니다. 사람이 마스터링한 오디오나 믹스/마스터 쌍으로 학습한 것이 **아닙니다**. 정책의
> 라우드니스 게인과 출력 트림 상수는 **MixCheck Studio 데이터셋**(RoEx/QMUL, AES 157th, 마스터
> 150,271개 / 믹스 67,838개)의 주변 통계에 맞춰 보정했습니다(`data/README.md`와 `docs/datasets.md`
> 참고). 실시간 안전 구조와 주변 통계로 보정한 결정 모델로 봐야 하며, 전문적으로 학습한 마스터링
> 엔진을 대체하지 않습니다. [`docs/model-report.md`](docs/model-report.md)를 참고하세요.

### 신호 흐름

```
input (stereo) ─┬─> Analyzer ──> 11 features ─> MLP (11-24-24-4) ─> glue · width · gain
                │    └─> ToneMeter ─> 10 bands ─> fit to tone target ─> 10 band gains
                │
                └─> in gain ─> 3-band trim ─> 10-band curve ─> dynamic tone ─> 3-band comp
                                ─> glue comp ─> width ─> out gain ─> soft clip ─> true-peak limiter

in gain, glue, width, out gain = 수동 설정 ⟷ AI 제안을 AI Strength로 크로스페이드
```

분석은 **마스터링 전** 신호를 읽으므로 추론 루프에 피드백이 없습니다. 수동 파라미터와 호스트
오토메이션이 항상 우선합니다. `AI Strength`는 글루, 폭, 게인 스테이징에서 수동 컨트롤과 네트워크의
추천 값을 크로스페이드합니다. 톤은 다르게 동작합니다. 10밴드 곡선은 측정한 입력을 톤 타깃(REF)에
맞춘 결과이며, Strength가 아니라 어시스턴트와 REF의 켜짐 여부를 따릅니다. 크로스페이드할 제안이
아니라 측정값이기 때문입니다. 수동 EQ 노브는 그 위에 더하는 트림입니다. 납품용 실링은 사용자
파라미터이며 모델이 예측하지 않습니다.

출력단은 **트루 피크 룩어헤드 리미터**입니다. 4× 윈도우드 싱크로 보간한 신호에서 피크를 검출하고,
오디오를 96샘플(48 kHz에서 2 ms) 지연시키는 동안 앞선 신호로 계산한 게인 엔벨로프가 레벨을 실링
아래로 내립니다. 엔벨로프는 홀드와 2단 릴리스를 거친 뒤 룩어헤드 구간의 슬라이딩 최솟값과 이동
평균을 적용하므로, 피크가 도착하기 전에 게인이 이미 내려가 있습니다. 하드 클램프는 마지막 안전
장치일 뿐입니다. 리미터 앞에는 선택형 **소프트 클리퍼**(`clip`)가 있습니다. 잔차 성분만 4×
오버샘플링하므로 니(knee) 아래에서는 정확히 24샘플 지연과 같습니다. 유니티 경로와 바이패스를 포함한
모든 경로가 똑같이 120샘플(룩어헤드 96 + 클리퍼 24) 지연되며, 플러그인은 이 레이턴시를
`set_latency_samples`로 보고합니다. 어시스턴트가 켜져 있으면 첫 제안이 나오기 전에도 리미터가
동작합니다.

## AI 모델

| 항목 | 값 |
|---|---|
| 구조 | 11 → 24 → 24 → 4, tanh 은닉층, 선형 출력 |
| 파라미터 | f32 988개(약 3.9 KiB) |
| 비용 | 곱셈-덧셈 936회, 초당 추론 5회 |
| 입력 | 라우드니스, 크레스트, 저/중/고역 에너지 비율, 다이내믹스, 상관도, 피크, 트랜지언트 밀도, 스펙트럼 중심, 목표 LUFS |
| 출력 | 입력 게인, 글루 양, 스테레오 폭, 출력 트림(톤은 10밴드 곡선이 담당) |
| 런타임 | 스택만 쓰는 Rust, BLAS / ONNX / 메모리 할당 / 네트워크 없음 |

피처와 설정은 [`dsp/src/features.rs`](dsp/src/features.rs)의 범위를 기준으로 `[-1, 1]`에 매핑됩니다.
기준 정책과 피처 분포가 같은 크레이트에 있으므로 학습과 추론이 서로 어긋나지 않습니다.

### 재학습 / 가중치 교체

```bash
cargo run --release -p neural-track-train -- render [--target -14] [mix.wav ...]   # offline render + loudness/peak metrics
cargo run --release -p neural-track-train -- synth mix.wav degraded.wav --group song-a  # inverse-chain pair + label row
cargo run --release -p neural-track-train -- compare ours.wav reference.wav  # LUFS/peak/band side by side
cargo run --release -p neural-track-train -- compare-set in/ out/ --out report.csv  # same, one row per pair
cargo run --release -p neural-track-train -- stats labels.csv    # rows, songs, split and leakage
cargo run --release -p neural-track-train -- tone-target data/sonicmaster  # median master curve
cargo run --release -p neural-track-train -- tone-match in/ --ref out/     # tone fit, band error before/after
cargo run --release -p neural-track-train -- profile 10   # per-stage cost, ns/sample
cargo run --release -p neural-track-train   # rewrites dsp/src/weights.rs + docs/model-report.md
cargo test -p neural_track_dsp              # parity test: model vs teacher
```

실제 마스터 음원으로 학습한 가중치로 바꾸려면 상수 이름 여섯 개(`W1/B1/W2/B2/W3/B3`)와 차원을 그대로
유지하면 됩니다. 플러그인 코드는 바꿀 필요가 없습니다.

## 파라미터

| ID | 컨트롤 | 범위 | 기본값 |
|---|---|---|---|
| `input` | 입력 게인 | -24..+24 dB | 0 |
| `low` / `mid` / `high` | 톤 곡선 위에 더하는 3밴드 EQ 트림(로우 셸프 200 Hz, 벨 900 Hz, 하이 셸프 4 kHz) | -12..+12 dB | 0 |
| `low_freq` / `mid_freq` / `high_freq` | EQ 코너 주파수와 중심 주파수 | 20..1000 / 40..16000 / 1000..20000 Hz | 200 / 900 / 4000 |
| `mid_q` | 미드 벨 Q | 0.2..6 | 0.7 |
| `dyn_tone` | 실제 마스터보다 거친 순간에 2, 4, 8 kHz를 짧게 감쇠 | 0..100% | 0 |
| `mb_amount` | 글루 앞의 3밴드 컴프레서(150 Hz와 3 kHz에서 분할) | 0..100% | 0 |
| `glue` | 글루 컴프레서 양 | 0..100% | 0 |
| `width` | 미드/사이드 폭. 1x를 넘으면 저역 사이드가 모노로 줄고, 상관도가 음수이면 확장을 줄임 | 0..2x | 1 |
| `output` | 출력 트림 | -24..+24 dB | 0 |
| `clip` | 리미터 앞의 소프트 클리퍼. 목표에 도달하도록 어시스턴트가 양을 더할 수 있음 | 0..100% | 0 |
| `ceiling` | 트루 피크 리미터 실링 | -12..0 dBFS | -1 |
| `ai_assist` | AI 블렌딩 사용 | 켬/끔 | 켬 |
| `ai_strength` | 수동 ↔ AI 크로스페이드 | 0..100% | 80 |
| `target_lufs` | 목표 라우드니스 | -24..-8 | -14 |
| `ai_hold` | 가장 큰 구간 10초를 학습한 뒤 AI 제안을 고정 | 켬/끔 | 끔 |
| `bypass` | 10 ms 크로스페이드 바이패스 | 켬/끔 | 끔 |
| `gain_match` | A/B 라우드니스 매칭(아래 참고) | 켬/끔 | 끔 |
| `ref_match` | 10밴드 톤 타깃 매칭. 끌어다 놓은 레퍼런스 마스터나 내장 곡선을 사용(아래 참고) | 켬/끔 | 켬 |
| `bypass_eq` / `bypass_dyn` / `bypass_img` / `bypass_max` | 모듈별 바이패스. 해당 모듈의 컨트롤과 AI 제안이 중립이 됨(맥시마이저: 출력 0 dB, 실링 0 dBFS) | 켬/끔 | 끔 |

오른쪽 레일의 **DELIVERY** 패널에는 팩토리 프리셋이 세 개 있습니다. 모델이 스스로 정하지 않는 항목인
목표 라우드니스, 실링, AI Strength, 글루, 폭, 클립, 멀티밴드, 다이내믹 톤만 설정합니다.

| 프리셋 | 목표 | 실링 | AI Strength | 글루 | 폭 | 클립 | 멀티밴드 | 다이내믹 톤 |
|---|---|---|---|---|---|---|---|---|
| STREAM | -14 LUFS | -1.0 dB | 80% | 35% | 1.00x | 20% | 30% | 50% |
| CLUB | -9 LUFS | -0.3 dB | 85% | 60% | 1.15x | 60% | 50% | 50% |
| GENTLE | -16 LUFS | -1.5 dB | 50% | 10% | 1.00x | 0% | 10% | 30% |

프리셋은 파라미터 setter를 거치므로 호스트가 변경을 인식하고, 실행 취소나 오토메이션도 가능합니다.
입력 게인, EQ, 출력 트림은 모델과 레벨 루프가 담당하므로 건드리지 않습니다.

AI를 끄고 모든 컨트롤을 기본값으로 두면 체인은 120샘플 레이턴시만 있는 비트 단위로 동일한 통과
경로가 됩니다(게인 매칭은 기본으로 꺼져 있습니다). AI를 켜거나(기본값) 컨트롤을 하나라도 움직이면
처리가 시작됩니다. REF가 켜져 있으면(기본값) 자동으로 맞춘 톤 곡선도 포함되므로, 어시스턴트가 켜져
있으면 Strength가 0이어도 완전한 통과 경로가 아닙니다. 바이패스는 10 ms 크로스페이드를 사용합니다.

### 게인 매칭

`gain_match`를 켜면 원본 입력과 처리된 신호를 같은 단기 K-가중 미터(약 3초 평균, 게이트 없음,
라우드니스 피처와 같은 필터)로 측정하고, 더 큰 쪽을 작은 쪽 레벨에 맞춰 줄입니다. 그래서 바이패스를
전환할 때 레벨이 아니라 톤을 비교하게 됩니다. 리미터 뒤에서 레벨을 올리면 실링을 넘게 되므로
줄이기만 합니다. 따라서 **게인 매칭이 켜져 있으면 바이패스는 순수한 통과 경로가 아닙니다**. 처리된
신호가 더 작으면 바이패스 신호를 줄입니다. 무음 구간에서는 마지막 트림을 유지해 곡 사이에서 레벨이
출렁이지 않습니다. 에디터에는 단기 레벨, 적용 중인 트림, 30초 기록이 표시됩니다.

## 톤 타깃

어시스턴트는 입력을 10밴드 톤 타깃에 맞춥니다. `ToneMeter`(옥타브 밴드패스 10개)가 분석기와 같은
마스터링 전 신호를 측정하고, 그 곡선과 타깃의 차이를 능형 최소제곱법으로 **피킹 필터 10개**(옥타브
밴드당 하나, Q √2)에 맞춥니다. 밴드당 ±3 dB로 제한합니다. 모델은 톤을 전혀 예측하지 않습니다.
오디오에서 직접 측정한 곡선이 세 밴드 비율만 보는 네트워크보다 낫기 때문에, MLP는 글루, 폭, 게인
스테이징만 담당합니다.

레퍼런스를 불러오지 않으면 내장 마스터 곡선을 타깃으로 씁니다. `data/sonicmaster`에 있는 SonicMaster
마스터 143개의 10밴드 중앙값입니다. 마스터 WAV를 에디터에 끌어다 놓으면 이 곡선을 대체합니다. 같은
미터로 파일을 측정하고(처음 60초), 헤더에 곡선을 표시하며, `×`를 누르면 기본값으로 돌아갑니다.
`ref_match`가 켜져 있으면 헤더에 타깃은 어두운 막대로, 실시간 입력 곡선은 그 위에 밝은 선으로
표시되어 재생 중에 차이를 볼 수 있습니다. 수동 EQ 노브는 자동으로 맞춘 곡선 위에 더하는 사용자
트림입니다.

레퍼런스는 세션에 저장되고(곡선과 파일 이름) 다시 열 때 복원됩니다. 파일 대화 상자는 없으며 끌어다
놓기로만 불러올 수 있습니다. 옥타브 피킹 벨 10개로 조정하므로 10밴드 타깃을 밴드별로 맞춥니다.

`tone-match`로 측정한 결과(EQ 단계만, 모델과 리미터 제외), 같은 곡의 실제 마스터에 맞추면 밴드 오차가
크게 줄어듭니다. `data/ozone`의 11쌍에서 평균 |밴드 오차|는 **1.05 → 0.42 dB**, 최악 밴드는
**4.19 → 2.21 dB**였습니다(이전의 3밴드 방식은 1.05 → 0.53, 4.19 → 2.71에 그쳤습니다). 마스터링하지
않은 믹스를 일반적인 중앙값 곡선에 맞추는 효과는 아직 약합니다(**4.00 → 3.27 dB**). 이런 믹스는
마스터 곡선과 최대 18 dB까지 차이가 나서 모든 밴드가 ±3 dB 제한에 걸리며, 마스터링 EQ로 쫓아갈 차이가
아닙니다. 제한을 ±6 dB로 늘려도 두 값이 3.13과 0.41로 조금 바뀔 뿐이어서 ±3을 유지합니다.

## 빌드와 설치

macOS 또는 Windows, 그리고 stable Rust 툴체인이 필요합니다(rustc 1.99.1에서 테스트).

```bash
cargo run --release -p xtask -- bundle neural_track --release
cargo run --release -p xtask -- bundle neural_track_send --release   # 선택: 보조 플러그인
```

번들은 `target/bundled/`에 생성됩니다. Neural Track(과 선택적으로 Neural Track Send)을 설치하려면
다음을 실행합니다.

```bash
mkdir -p ~/Library/Audio/Plug-Ins/VST3 ~/Library/Audio/Plug-Ins/CLAP
rm -rf ~/Library/Audio/Plug-Ins/VST3/"Neural Track.vst3" ~/Library/Audio/Plug-Ins/CLAP/"Neural Track.clap"
cp -R target/bundled/"Neural Track.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/"Neural Track.clap" ~/Library/Audio/Plug-Ins/CLAP/

# 선택: 보조 트랙 센더 플러그인
rm -rf ~/Library/Audio/Plug-Ins/VST3/"Neural Track Send.vst3" ~/Library/Audio/Plug-Ins/CLAP/"Neural Track Send.clap"
cp -R target/bundled/"Neural Track Send.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R target/bundled/"Neural Track Send.clap" ~/Library/Audio/Plug-Ins/CLAP/
```

위와 같이 이전 번들을 먼저 지워야 합니다. 기존 번들 위에 `cp -R`을 실행하면 새 번들이 그 안에
중첩되고, 호스트가 별다른 오류 없이 스캔에 실패합니다. 번들은 ad-hoc 서명만 되어 있고 공증되지
않았으므로, 다운로드했거나 다른 Mac에서 옮긴 사본은 Gatekeeper가 차단할 수 있습니다.

## 테스트와 검증

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
pluginval --strictness-level 10 --validate target/bundled/"Neural Track.vst3"
pluginval --strictness-level 10 --validate target/bundled/"Neural Track Send.vst3"
clap-validator validate --only-failed target/bundled/"Neural Track.clap"
clap-validator validate --only-failed target/bundled/"Neural Track Send.clap"
```

에디터는 창 없이 테스트합니다. 실제 UI 코드를 18개 상태에서 1x와 2x로 그리고, 텍스트가 잘리거나
겹치거나 10.5 px보다 작거나 글리프가 없으면 실패합니다. 클릭 영역이 32 px보다 작아도 실패합니다.
이미지를 렌더링하려면 다음을 실행합니다.

```bash
NT_RENDER_DIR=/tmp/ui cargo test --release -p neural_track --lib render_ui -- --ignored
```

## 검증 결과

2026-12-27, macOS 15.8.3, Apple silicon, rustc 1.99.1에서 실행했습니다.

| 검사 | Neural Track | Neural Track Send |
|---|---|---|
| `cargo test --workspace` | 148개 통과, 0개 실패, 2개 제외(전체 워크스페이스) | 같은 실행에 포함 |
| `cargo clippy --workspace --all-targets` | 경고 없음(전체 워크스페이스) | 같은 실행에 포함 |
| pluginval 1.0.4, strictness 10, VST3 | 통과 | 통과 |
| clap-validator 0.4.1, CLAP | 34개 통과, 0개 실패, 10개 건너뜀 | 34개 통과, 0개 실패, 10개 건너뜀 |
| DAW에서 로드 | 테스트하지 않음 | 테스트하지 않음 |
| 청취 테스트 | 하지 않음 | 하지 않음 |

라우드니스 피처는 **BS.1770 방식의 K-가중**을 사용합니다(2단 RBJ 바이쿼드, 400 ms 블록 / 100 ms
서브블록, 절대 -70 LUFS와 상대 -10 LU 게이팅). 다만 스트리밍 *피처 추정값*이며 EBU R128 / BS.1770
통합 프로그램 미터가 아닙니다. 모멘터리 라우드니스 게이팅만 하고 프로그램 전체 구간은 계산하지
않습니다.

## 코드 구조

```
src/editor_snapshot.rs   오프스크린 UI 렌더러, 레이아웃 테스트, README 이미지(테스트 전용)
src/lib.rs               플러그인 래퍼, 파라미터, AI 블렌딩, 익스포트
src/editor.rs            egui 에디터와 텔레메트리 표시
src/spectrum.rs          GUI 쪽 출력 스펙트럼(radix-2 FFT, 1/6옥타브 표시, 피크 홀드)
src/meters.rs            GUI 쪽 미터 움직임과 피크 홀드
src/vectorscope.rs       GUI 쪽 벡터스코프 데이터(자동 게인, 출력 위상 상관도)
src/main.rs              독립 실행 앱 진입점
dsp/src/analysis.rs      스트리밍 피처 추출(메모리 할당 없음)
dsp/src/features.rs      피처/설정 범위와 기준 정책
dsp/src/model.rs         MLP 추론과 일치 테스트
dsp/src/weights.rs       생성된 가중치(직접 수정 금지)
dsp/src/chain.rs         EQ, 글루, 폭, 트루 피크 룩어헤드 리미터와 DSP 테스트
dsp/src/gain_match.rs    A/B 라우드니스 매칭(원본과 처리 신호의 단기 미터)
dsp/src/multiband.rs     3밴드 컴프레서
dsp/src/dyntone.rs       다이내믹 톤 밴드
dsp/src/clip.rs          소프트 클리퍼
dsp/src/tone.rs          10밴드 톤 미터, 기본 타깃, 피팅
link/                    Neural Track Send와 Neural Track 사이의 공유 메모리 테이블
track/                   Neural Track Send 플러그인
tools/train/             오프라인 Adam 학습기, 가중치와 리포트 생성
docs/model-report.md     생성된 홀드아웃 정확도 리포트
xtask/                   nice-plug 번들러
```

## 알려진 제한 사항

- 초기 버전(0.1.0)입니다. DAW 테스트와 청취 테스트를 하지 않았습니다.
- 스테레오 입출력만 지원합니다.
- 레퍼런스 마스터는 끌어다 놓기로만 불러올 수 있습니다(WAV, 처음 60초). 파일 대화 상자는 없습니다.
- `TRACKS`는 프로젝트와 관계없이 같은 Mac에서 실행 중인 Neural Track Send 인스턴스를 모두 표시합니다.
  힌트 임계값은 직접 정한 값이며 멀티트랙 데이터에 맞춘 것이 아닙니다.
- AU/AUv2를 지원하지 않습니다. nih-plug와 nice-plug 모두 네이티브 AU 래퍼를 제공하지 않습니다. AU
  버전을 만들려면 `clap-wrapper`를 쓰거나 Rust DSP를 JUCE로 감싸야 합니다.
- 리미터는 4× 오버샘플링으로 샘플 간 피크를 검출하지만, 이는 무한 해상도의 트루 피크 검사를 4×로
  근사한 것입니다. 실링 초과량은 제한되지만 0은 아니며, dBTP 인증을 뜻하지 않습니다.
- 플러그인 레이턴시는 120샘플(48 kHz에서 2.5 ms)로 일정하며 호스트에 보고합니다. 샘플레이트를 바꾸면
  플러그인이 다시 초기화되므로 호스트에 값을 다시 보고합니다.
- 프리셋 복원에 의존하기 전에 사용하는 DAW에서 확인하세요. 상태 저장은 `clap-validator`로만
  검사했습니다.
- 모델 품질은 합성 기준 정책의 한계를 넘지 못합니다. 실제 학습 데이터가 가장 중요한 개선 방향입니다.
  `--data` CSV 스키마와 WAV 피처 추출 명령은 [`docs/real-data.md`](docs/real-data.md)를 참고하세요.

## 데이터와 출처

이 저장소와 플러그인에는 오디오나 데이터셋이 들어 있지 않습니다. 함께 배포되는 상수를 정하는 데 공개
데이터셋 두 개를 사용했습니다.

- **MixCheck Studio**(RoEx, Queen Mary University of London), "Exploring Trends in Audio Mixes and
  Masters", [arXiv:2412.03373](https://arxiv.org/abs/2412.03373),
  [Zenodo 13683186](https://doi.org/10.5281/zenodo.13683186): 기준 정책을 보정하는 데 라우드니스와
  피크 통계를 사용했습니다.
- **SonicMaster 데이터셋**(AMAAI Lab), [arXiv:2508.03448](https://arxiv.org/abs/2508.03448),
  [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/): 내장 톤 곡선과 믹스 체크, 다이내믹 톤의
  임계값은 이 데이터셋의 마스터 143개에서 구한 통계입니다.

각 데이터의 사용 방법은 [`data/README.md`](data/README.md)를 참고하세요.

## 라이선스

이 저장소의 모든 크레이트와 플러그인(`neural_track`, `neural_track_send`, `neural_track_dsp`,
`neural_track_link`, `neural-track-train`, `xtask`)은 **ISC 라이선스**로 배포되는 무료 오픈소스
소프트웨어입니다. 자세한 내용은 [`LICENSE`](LICENSE)(Copyright (c) 2026 EON Audio)를 참고하세요.

주요 의존성은 nice-plug(ISC), egui(MIT 또는 Apache-2.0), `vst3` 바인딩(MIT 또는 Apache-2.0)입니다.
에디터에는 egui 기본 글꼴이 포함되며, Ubuntu Light(Ubuntu Font Licence), Hack(MIT 및 Bitstream Vera
라이선스), Noto Emoji(SIL OFL 1.1)가 들어 있습니다.
