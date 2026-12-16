# my_gbp_cpp 상세 사용 가이드

이 문서는 [README](../README.md)에서 생략한 수학적 규약, 댐핑·재선형화·Huber 동작 원리, OpenMP 및 멀티로봇 API 차이, 커스텀 매니폴드, 운영상 주의사항을 정리한다.

---

## 1. 잔차·자코비안 규약과 변수 초기화

### 잔차와 자코비안 부호 규약

팩터의 선형화는 각 변수의 현재 추정값 $X_0$에서 오른쪽 접공간 증분 $\delta$에 대해 다음 1차 근사를 사용한다.

```text
r(retract(X_0, δ)) ≈ r(X_0) + J δ
E(δ) = 0.5 * r^T Σ^{-1} r
Λ = J^T Σ^{-1} J,   η = -J^T Σ^{-1} r(X_0)
```

- `J`는 반드시 **오른쪽 접공간 증분 $\delta$에 대한 잔차 $r$의 해석적 미분**($\partial r / \partial \delta|_{\delta=0}$)이어야 한다.
- 잔차 차원이 `m`이면 공분산 $\Sigma$는 `m×m` 대칭 양의 정부호 행렬이고, 자코비안 `J`는 `m × (연결한 변수의 접공간 차원 합)` 행렬이다. `States` 순서와 자코비안 열 블록 순서는 변수 등록 순서와 같다.

### C++ vs Python 팩터 등록 차이

| 항목 | C++ (`add_factor` / `add_native_factor`) | Python (`add_factor`) |
| --- | --- | --- |
| 잔차 전달 방식 | 측정값이 반영된 완성 잔차 `r(states)` 반환 | `meas_fn`과 `measurement`를 따로 전달하면 래퍼가 `prediction - measurement` 계산 |
| 자코비안 | 해석적 자코비안 콜백 필수 | `jacobian="analytic"`과 `jac_fn` 필수 (수치 미분 미지원) |
| 콜백 입력 형태 | `const States&` (`std::vector<Matrix>`) | 모든 변수가 Euclidean이면 1D `ndarray`, 매니폴드가 하나라도 포함되면 상태 `tuple` |
| 재선형화 스레드 | `add_factor`: 호출 스레드 / `add_native_factor`: OpenMP 작업 스레드 | 호출 스레드에서 실행 |

### 변수 초기화 (`prior_cov` vs `initial_cov`)

- **C++**: `graph.add_variable(manifold, mean, covariance, initial_covariance)`
- **Python**: `graph.add_variable(dofs, prior_mean=None, prior_cov=None, weak_std=1e3, *, manifold=None, initial_cov=None)`
  - `Euclidean`은 `prior_mean` 생략 시 영벡터를 사용하지만, `SE2`·`SE3`·커스텀 매니폴드는 `prior_mean`이 필수다.
  - `prior_cov`를 생략하면 `weak_std² * I`의 약한 prior가 들어간다.
  - `initial_cov` (`initial_covariance`)는 변수의 고정 prior와 분리해, 새로 연결되는 팩터의 첫 cavity 메시지 계산에 쓸 초기 공분산을 따로 지정한다. 약한 prior만 가진 변수의 첫 sweep 안정화에 유용하다.

### 내장 SE(2) vs SE(3) 팩터 잔차 정의

- **SE(2) `add_pose_prior` / `add_odometry`**: 오차 행렬 $E = Z^{-1}X$ 또는 $Z^{-1}(X_1^{-1}X_2)$의 직교 병진·각도 성분 `[E(0,2), E(1,2), atan2(E(1,0), E(0,0))]`을 잔차로 사용한다(측정 자세 좌표계 기준 `[Δx, Δy, Δθ]`).
- **SE(2) `add_landmark_observation` / `add_robot_observation`**: 관측자 좌표계 기준 `[range(m), bearing(rad)]` 오차를 사용한다. `add_landmark_observation`의 랜드마크 좌표는 최적화 변수가 아닌 고정 상수다.
- **SE(3) `add_se3_prior` / `add_se3_between`**: 리 대수 로그 $\log_{\mathrm{SE}(3)}(Z^{-1}X)$ 및 $\log_{\mathrm{SE}(3)}((X_1 Z)^{-1}X_2)$를 잔차로 사용하며, 접공간 순서는 `[ρx, ρy, ρz, ωx, ωy, ωz]`이다.
- 각도 오차가 작을 때는 두 표현이 1차 근사로 일치하지만, 큰 회전 오차에서는 SE(2)의 `[Δx, Δy, Δθ]`와 리 대수 `[ρx, ρy, θ]`의 스케일이 다르므로 공분산 설정 시 참고한다.

---

## 2. 댐핑, 자세 증분 가중치, 재선형화, Huber 손실

### 메시지 댐핑 (`eta_damping`)

`eta_damping = d` (`[0, 1)`, 기본값 `0.0`, 범위 밖 값은 예외 발생)는 팩터 → 변수 메시지에 남길 이전 메시지의 비율이다. 이전 메시지와 새 메시지를 같은 접공간 기준에 맞춘 뒤 정보 행렬과 정보 벡터에 동일하게 적용한다. ([1]의 표기에서는 새 메시지 비율이 $\beta = 1 - d$이다.)

```text
Λ_sent = (1 - d) Λ_new + d Λ_previous
η_sent = (1 - d) η_new + d η_previous
```

- `nonlinear_factors = false`이거나 `local_relin = false`이면 매 메시지 갱신에 `eta_damping`을 적용한다.
- `nonlinear_factors = true`이고 `local_relin = true`이면 팩터별 재선형화 이후 경과 반복 수(`iters_since_relin`)가 `num_undamped_iters` 이상일 때 `eta_damping`을 적용하고, 그 전에는 `0.0`(무댐핑)으로 계산한다.

### 재선형화 제어 (`nonlinear_factors`, `beta`, `min_linear_iters`)

`relinearise_factors()`는 `nonlinear_factors = true`일 때 각 팩터에 연결된 변수들의 접공간 이동 노름 합이 `beta`를 초과하고 `iters_since_relin >= min_linear_iters`를 만족하면 팩터를 재선형화한다. 재선형화가 일어나면 `iters_since_relin`을 `0`으로 초기화한다.

### 자세 증분 가중치 (`update_weight`)

`update_weight` (`(0, 1]`, 기본값 `1.0`)는 belief를 합산해 증분 $\delta = \Lambda^{-1}\eta$를 구한 뒤, 현재 상태에 `retract(X, update_weight * δ)`로 부분 반영하는 비율이다. 매니폴드에서는 상태를 옮긴 뒤 belief를 새 접공간 기준으로 변환한다([2]).

- **비선형·매니폴드 그래프**: 재선형화 기준점(`variable.mean`)의 스텝 크기를 줄여 damped Gauss-Newton처럼 큰 점프를 완화한다.
- **선형 유클리드 그래프(`nonlinear_factors = false`)**: 메시지는 `variable.mean`을 참조하지 않고 `prior`와 이전 메시지만으로 계산되므로, **`update_weight`는 메시지 패싱 자체를 댐핑하지 않는다.** 루프가 있는 선형 그래프의 진동·발산을 억제하려면 `eta_damping`을 사용해야 한다.

### Huber 손실

팩터마다 공분산으로 정규화한 잔차의 노름(마할라노비스 노름 $\|r\|_\Sigma$)에 임계값 $\tau$를 적용하는 IRLS Huber 손실을 설정할 수 있다.

- **C++**: 팩터 등록 함수의 마지막 인수 `huber_threshold`
- **Python**: `loss="huber", mahalanobis_threshold=2.0`
- **주의**: Huber IRLS 가중치는 `Factor::linearize()` 내부에서 갱신되므로, **반드시 `nonlinear_factors = true`와 `local_relin = true`**를 유지해야 한다. `nonlinear_factors = false`이면 가중치가 초기 상태에서 고정된다.

### 문제 유형별 권장 설정

| 문제 유형 | `nonlinear_factors` | `eta_damping` | `update_weight` | 비고 |
| --- | --- | --- | --- | --- |
| 선형 트리 그래프 | `false` | `0.0` | `1.0` | 그래프 지름만큼의 sweep으로 정확해 수렴 |
| 선형 루프 그래프 | `false` | `0.2 ~ 0.8` | `1.0` | 루프 진동 억제는 `eta_damping`으로 조절 |
| 비선형 / SE(2)·SE(3) 그래프 | `true` | `0.2 ~ 0.5` | `0.5 ~ 1.0` | 필요 시 `beta`, `min_linear_iters`, `num_undamped_iters` 조절 |
| 아웃라이어 포함 (Huber) | `true` (필수) | `0.2 ~ 0.5` | `0.5 ~ 1.0` | 선형 모델이어도 `nonlinear_factors=true` 필요 |

---

## 3. OpenMP 병렬화와 멀티로봇 그래프

### OpenMP 적용 범위

- **병렬 실행**: `add_native_factor()` 및 내장 C++ 팩터의 재선형화, 팩터별 메시지 계산, 변수별 belief 갱신.
- **직렬 실행(호출 스레드)**: C++ `add_factor()`, Python `add_factor()` / `add_cross_factor()` 콜백 평가.
- `add_native_factor()`, `add_native_cross_factor()`, `Manifold::custom()` 콜백이 공유 상태를 수정한다면 사용자 측 동기화가 필요하다.
- `my_gbp_cpp` CMake 타깃은 OpenMP와의 스레드 과다 생성을 피하기 위해 `EIGEN_DONT_PARALLELIZE`를 `PUBLIC`으로 정의한다. 하위 C++ 타깃에 이 매크로가 함께 전파된다.
- 실행 전 `OMP_NUM_THREADS` 환경 변수로 스레드 수를 지정한다.

### `MultiRobotGraph_my_gbp` (C++ vs Python 차이)

같은 프로세스 안에서 로봇별 `FactorGraph`와 로봇 간 경계 팩터를 분리해 스케줄링한다.

| 기능 | C++ (`<my_gbp_cpp/multirobot/MultiRobotGraph_my_gbp.h>`) | Python (`from my_gbp_cpp import MultiRobotGraph_my_gbp`) |
| --- | --- | --- |
| 생성 | `MultiRobotGraph_my_gbp(std::vector<std::shared_ptr<FactorGraph>>)` | `MultiRobotGraph_my_gbp(robot_count, **graph_options)` |
| 단일 로봇 내부 반복 | 해당 로봇의 `graph->synchronous_iteration(...)` 직접 호출 | `robots.iterate_internal(robot_id, ...)` |
| 병렬 내부 반복 | `iterate_internal_parallel(sweeps, local_relin, update_weight)` | `iterate_internal_parallel(sweeps, *, local_relin, update_weight)` |
| 외부 경계 교환 | `iterate_external(local_relin, update_weight)` | `iterate_external(*, local_relin, update_weight)` |
| 사용자 경계 팩터 | `add_cross_factor()` / `add_native_cross_factor()` | `add_cross_factor()` |
| 내장 경계 팩터 | `add_robot_observation()`, `add_se3_between()` | `add_robot_observation()`, `add_se3_between()` |

- `iterate_internal_parallel()`은 로봇 그래프들이 독립이고 비네이티브 콜백 재선형화가 없을 때 로봇 단위로 병렬 실행하며, 내부에서는 중첩 OpenMP 팀을 만들지 않는다.
- `iterate_external()`은 호출 시점에 로봇 0번 그래프의 `Options`를 경계 팩터 그래프에 동기화한다.

---

## 4. 커스텀 C++ 매니폴드와 외부 nanobind 확장

### 커스텀 매니폴드 (`Manifold::custom`)

```cpp
auto custom = my_gbp::Manifold::custom(
    dofs, state_rows, state_cols,
    retract,        // (state, delta) -> next_state
    local,          // (reference, state) -> delta
    local_jacobian, // (reference, state) -> d local(reference, retract(state, d)) / d(d) at d = 0
    validate_state  // optional: (state) -> bool
);
```

- 모든 매니폴드 콜백은 OpenMP 작업 스레드에서 동시에 호출될 수 있으므로 스레드 안전해야 한다.

### 외부 C++ 팩터를 Python에서 쓰기

외부 프로젝트에서 고속 C++ 팩터를 Python `FactorGraph`에 등록하려면, 별도 nanobind 모듈에서 `my_gbp::FactorGraph&`를 받아 내부적으로 `add_native_factor()`를 호출하는 등록 함수를 노출하면 된다. 잔차와 자코비안 평가가 C++에 남아 있으므로 OpenMP 병렬 재선형화 경로를 그대로 사용한다.

---

## 5. `solve()`, `prune_before()`, 수명 관리 주의사항

- **Python `solve()`**:
  - `graph.solve(max_iters=200, tol=1e-6, update_weight=1.0, history=True, history_path="history.csv")`로 반복별 평균과 공분산을 CSV로 저장할 수 있다.
  - 종료 판정은 **평균 이동량(`mean_change < tol`) 기준**이다. 초기 추정값이 이미 정답과 가까우면 공분산(`cov`)이 그래프 전체에 전파되기 전에 조기 종료될 수 있으므로, 정확한 공분산이 필요하면 `synchronous_iteration()`을 충분한 횟수만큼 호출한다.
- **`prune_before(first_variable_id)`**:
  - 지정한 ID보다 작은 변수와 그에 연결된 팩터를 **단순 제거(truncation)**한다. **주변화(marginalization)를 통해 경계 변수에 prior를 자동 생성하지 않으므로**, 슬라이딩 윈도우 추정에서 과거 anchor 정보를 유지하려면 제거 전후에 경계 변수에 적절한 prior 팩터를 직접 추가해야 한다.
  - 멀티로봇 경계 팩터에 연결된 변수를 제거하려면 먼저 `remove_cross_factor()`로 외부 연결을 해제해야 한다.
- **C++ 객체 수명**:
  - `FactorGraph`는 복사할 수 없다.
  - `add_variable()`이 반환하는 `const Variable&`는 새 변수가 추가되어도 유효하지만(`std::deque` 저장), `prune_before()`로 제거된 변수의 참조/포인터는 무효화된다.

---

## References

[1] J. Ortiz, T. Evans, and A. J. Davison, “A visual introduction to Gaussian belief propagation,” arXiv:2107.02308, 2021, doi: [10.48550/arXiv.2107.02308](https://doi.org/10.48550/arXiv.2107.02308).

[2] D. Hug, I. Alzugaray, and M. Chli, “Hyperion – A fast, versatile symbolic Gaussian belief propagation framework for continuous-time SLAM,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024, pp. 215–231, doi: [10.1007/978-3-031-73404-5_13](https://link.springer.com/chapter/10.1007/978-3-031-73404-5_13).
