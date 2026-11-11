# 마스터링 모델 학습용 공개 데이터셋 조사 (2026-11-11)

Neural Master의 실데이터 학습 경로(`docs/real-data.md`의 `--data` CSV)에 쓸 수 있는
공개 데이터셋 조사 결과. 조사 시점: 2026-11-11, 웹 검색 기반.

## 핵심 결론

1. **"같은 곡의 원본 믹스 → 상업적 최종 마스터" 짝 데이터는 공개된 것이 사실상 없다.**
   믹스/마스터 짝은 레이블과 마스터링 서비스(LANDR, iZotope, RoEx)의 핵심 자산이라
   비공개다. 학계는 세 가지 우회로를 쓴다:
   - ① **인위적 저하 ↔ 고품질 마스터** 짝 (마스터를 역으로 열화시켜 "나쁜 믹스" 생성)
   - ② **멀티트랙 → 직접 믹스 → 공식 마스터** 짝
   - ③ **오디오 없는 특징/파라미터 데이터셋** (지표·설정값만)
2. 우리 플러그인(feature → 7개 설정)에는 ③번 지표 데이터셋으로 teacher를 보정하고,
   ①번 오디오 짝 데이터셋에서 Analyzer 기반 feature-matching으로 실측 레이블을 뽑는
   조합이 가장 현실적이다.
3. 라이선스가 **상업용 가중치 배포까지 허용**되는 데이터셋은 극소수다. GPL 플러그인을
   무료 배포하는 수준이면 문제가 없지만, 가중치를 독점 라이선스로 판매하려면 ①번
   계열도 불가할 수 있다.

## 1순위 후보

### SonicMaster Dataset — 유일한 대규모 오디오 짝 (최우선 검토)

| 항목 | 내용 |
|---|---|
| 출처 | Hugging Face `amaai-lab/SonicMasterDataset` · 코드 `github.com/AMAAI-Lab/SonicMaster` (Apache-2.0) |
| 논문 | "SonicMaster: Towards Controllable All-in-One Music Restoration and Mastering", ICML 2026, arXiv:2508.03448 (AMAAI Lab, SUTD) |
| 규모 | 약 25,000곡 × 30초 클립, 변형 7종/곡 → **약 17.5만 쌍, 약 506 GB**, 44.1 kHz FLAC |
| 구성 | `input_flac`(열화) + `gt_flac`(원본 마스터) + 메타: 19종 저하 함수(EQ 10/다이내믹스/리버브 4/앰프리튜드/스테레오), `degradation_tracking` 파라미터 궤적, 자연어 프롬프트, Production Quality/Complexity 점수 |
| 원본 소스 | Jamendo 곡(= 이미 전문 마스터된 상태)을 역열화해서 짝 생성 |
| 라이선스 | ⚠️ 검색 결과에서는 **CC BY 2.0**로 표기되었으나 HF 페이지 본문에서 라이선스 필드를 직접 확인하지 못했다. **사용 전 HF 카드 사이드바에서 반드시 재확인.** Jamendo 원곡의 약관도 별도 적용 — 상업 배포 시 곡 단위 확인 필요 |
| 우리 용도 | gt 쪽 Analyzer feature vs input 쪽 feature 차이로 7개 설정 레이블을 feature-matching으로 유도 → 실측 `--data` CSV. 44.1 kHz는 우리 Analyzer가 직접 지원(`k_shelf(sr)` 파라미터화, 44.1/48/88.2/96/192 kHz 테스트 존재) |

다운로드는 전체 506 GB 대신 HF streaming 또는 저하 그룹별 부분집합으로 시작하는 것이
현실적이다.

### MixCheck Studio 믹스/마스터 지표 데이터셋 — teacher 보정용 (가장 저비용)

| 항목 | 내용 |
|---|---|
| 출처 | Zenodo DOI `10.5281/zenodo.13683186`, `dataset.csv` 24.8 MB |
| 논문 | Mourgela, Quinton, Bissas, Reiss, Ronan (RoEx + QMUL), "Exploring Trends in Audio Mixes and Masters", AES 157th / arXiv:2412.03373 |
| 규모 | **218,109 레코드** (mix 67,838 / master 150,271), 30개 장르 |
| 내용 | 통합 라우드니스, 모노 호환성, 클리핑, 위상 문제, 압축량, 톤 프로파일 (오디오 없음) |
| 라이선스 | Zenodo 공개 (CC 표기 확인 필요, 연구용 관행) |
| 우리 용도 | `features::reference_master()` teacher의 상수(타깃 LUFS 분포, 밴드 밸런스, glue 경향)를 실측 분포로 보정. 마스터 15만 건의 라우드니스/톤 통계는 그대로 prior가 된다. 오디오가 없어도 증류 학습에는 충분 |

### AlbumDB — 실제 믹스→마스터 짝 (검증 세트용)

| 항목 | 내용 |
|---|---|
| 출처 | Zenodo DOI `10.5281/zenodo.19683001` (Edinburgh/Aalto, AES 160th) |
| 규모 | 10곡 완결 앨범 1장: raw/mixed-dry/mixed 분轨 + **스테레오 마스터 + 7.1.4 마스터**, 16-bit 44.1 kHz |
| 라이선스 | Zenodo open access (Rights 필드 확인 필요) |
| 우리 용도 | "mixed 분轨 합성 → 공식 스테레오 마스터" 실측 짝 10쌍. 규모가 작아 학습이 아니라 **평가/홀드아웃** 용도가 맞다. 7.1.4 마스터는 RMS가 -8 dB 낮으니 비교 시 보정 |

## 2순위 / 조건부 후보

| 데이터셋 | 내용 | 라이선스 | 제약 |
|---|---|---|---|
| **Cambridge-MT Mixing Secrets** | 647개 완성 멀티트랙 + 미마스터 믹스 WAV. 자체 마스터링 후 비교 가능한 최대 공개 소스 | **교육/연습 전용, 상업 금지** (연구·공개물도 FAQ로 별도 신청) | 상업 모델 가중치 학습에 사용 불가. 개인 실험/논문용 |
| **Solid State Bus-Comp** (arXiv:2504.04589) | 175곡 × 220개 전문가 합의 버스 컴프레서 파라미터로 실하드웨어 처리한 in/out+param 3원조 | Cambridge-MT 상속 (교육 제한) | 우리 `glue` 파라미터 학습에 이상적이지만 라이선스 동일 제약 |
| **MoisesDB** | 240곡 / 47 아티스트 / 14.4시간, on-the-fly 믹싱 가능한 멀티트랙 | **CC BY-NC-SA 4.0** (비상업, SA 전염) | pre-master 합성용. 파생 데이터셋 배포 시 NC-SA 강제 |
| **MedleyDB v1/2.0** | 122+곡, mix/stems/raw 3층 | **CC BY-NC-SA 4.0**, Zenodo 파일 신청제 | 동일 |
| **MUSDB18-HQ** | 150곡 4-stem, 44.1 kHz WAV | 학술 전용, Zenodo 신청제 | **AAC 256k 압축판은 16 kHz 대역 제한이라 마스터링 학습에 부적합 — HQ판만** |
| **XIM Audio** | 61,751 실측 stem / 2,650곡, **곡당 unmastered mix 포함**, DAW 세션 12,426개 | 연구 라이선스 (비상업, 신청제) `ximaudio.com/request` | 신청 승인 필요. 승인되면 믹스→마스터 자체 구축에 최고 품질 소스 |
| **MixologyDB** (HF `mclemcrew/MixologyDB`) | DAW 믹싱 파라미터 (gain/pan/track별) | **MIT** | 믹싱 중심, 마스터 버스 파라미터는 소량 |
| **Mix Evaluation Dataset 2.0** (HF `sparrowreivun/Mix-Evaluation-Dataset-2.0`) | 동일 곡의 다양한 믹스 버전 + 청취자 선호도·텍스트 평, DAW 세션 보완 중 | 페이지별 확인 | RLHF식 선호 모델용. 커버리지 불균일 |
| **MSRBench / MSR Challenge 2025** (HF `yongyizang/MSRBench`) | 250×10초 검증 + 비공개 blind 세트, 12종 열화 | 챌린지 프로토콜 | 학습보다 **평가 벤치마크**. "마스터링 체인의 역문제" 프레임 |

## 우리 스키마로의 변환 경로

우리 CSV 스키마(`docs/real-data.md`):
`loudness_db, crest_db, low/mid/high_ratio, dynamics_db, correlation, peak_db,
transient_density, centroid, target_lufs` (Analyzer가 계산) +
`input_db, low/mid/high_db, glue, width, output_db` (레이블).

| 소스 | 레이블 유도 방법 |
|---|---|
| MixCheck CSV | 레이블 없음 → teacher 상수 보정 (분포 prior). `target_lufs`는 장르별 마스터 LUFS 분포에서 |
| SonicMaster | input/gt 양쪽에서 Analyzer feature 산출 → 7개 파라미터를 그리드/최적화 탐색으로 `chain(input) ≈ gt feature`가 되는 값 채택. `degradation_tracking`을 레이블 초기값으로 활용 |
| AlbumDB | mixed 멀티트랙 downmix를 input, 공식 마스터를 gt로 동일 절차. 평가 전용 권장 |
| Cambridge-MT / MoisesDB | 미마스터 믹스를 input, 자체 `reference_master` 처리를 gt로 = 합성 증류의 확장 (실음원 버전) |

## 권장 로드맵

1. ~~**1단계 (반나절)**: MixCheck `dataset.csv` 다운로드 → 마스터 15만 건의
   라우드니스·톤 프로파일 분포로 `reference_master()` 상수 재보정 → 재학습.~~
   **완료 (2026-11-11)**. 측정값과 적용 내역은 `data/README.md`. 라우드니스 게인 slope
   0.70→0.82 / offset −1.0→−0.5 dB, 출력 트림 천장 목표 −1.0→−0.6 dB로 보정. 밴드 밸런스·
   glue·width는 데이터 해상도(LOW/MEDIUM/HIGH 범주) 부족으로 미변경. MSE 0.000908→0.001082,
   테스트 25 통과, 번들 재빌드.
2. **2단계 (1~2일)**: SonicMaster 부분집합(수 GB) 다운로드 → **라이선스 필드 재확인** →
   feature-matching 레이블 추출 스크립트 → 실측 `--data` CSV → `--data` 학습.
   **완료 (2026-11-11).** 라이선스 확인: HF API `cardData.license` = **cc-by-2.0** (gated 아님).
   150쌍(30초, 44.1kHz) 다운로드 → `fit` 좌표강하 라벨 생성 → 141행(포화 11행 제외) 학습.
   **결과: 홀드아웃 normalized MSE 0.332** (teacher 모델 0.001 대비 대열세) — 141쌍은
   1,063파라미터 모델에 부족(2,600 epoch 과적합: 배치 loss 0.03 vs 홀드아웃 0.33)하고
   holdout 29행이 미수신 곡에서 와서 일반화 갭이 실재. **판단: teacher 보정 가중치를 출하
   기본으로 유지**, 실데이터 모델은 실험 기록으로만 보관(`docs/model-report-realdata-141.md`).
   유의미한 데이터 발견 2가지: ① 실측 라벨에서 glue 중앙값이 **0.00**(합성 teacher의 crest→glue
   곡선과 불일치 — 열화 복원에는 압축이 아니라 레벨/EQ 보정이 지배), ② 초저라우드니스 입력(<
   -40 dB, analyzer 플로어)에서는 피팅이 눈먼 상태가 되어 라벨이 오답이 됨 → 플러그인에도
   동일 클램프가 있으므로 이 구간은 별도 처리(또는 feature 범위 확장)가 필요.
   파이프라인: `data/fetch_sonicmaster.py` → `data/make_labels.py` →
   `neural-master-train fit` (docs/real-data.md §2b).
3. **3단계**: AlbumDB를 홀드아웃 평가 세트로 사용, MSRBench로 열화 복원 일반성 점검.
   상업화가 목표가 되면 XIM Audio 연구 라이선스 신청 또는 LANDR식 파트너십 검토.

## 주의사항

- **"무료 다운로드 = 학습 가능"이 아니다.** Cambridge-MT는 명시적으로 교육 전용이고,
  NC-SA 데이터에서 파생한 CSV를 배포하면 SA 조항이 따라온다.
- **라우드니스 교란(confound)**: 짝 데이터로 학습/평가할 때는 반드시 라우드니스 정규화
  비교를 해야 모델이 "그냥 크게 = 잘한 것" 단견(shortcut)에 빠지지 않는다.
- **샘플레이트**: SonicMaster 44.1 kHz는 우리 Analyzer가 지원한다(바이쿼드 sr 파라미터화,
  44.1k 테스트 존재). 단, 플러그인 파라미터 값 자체는 무차별이므로 문제 없음.
- 30초 클립 기반 학습은 앨범 전체 일관성(트랙 간 라우드니스/톤 정렬)을 다루지 못한다 —
  이는 AlbumDB 같은 앨범 단위 데이터의 고유 가치다.
