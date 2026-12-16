# my_gbp_cpp

`my_gbp_cpp`는 C++17로 구현한 가우시안 신뢰 전파(Gaussian Belief Propagation, GBP) 솔버이다. 변수의 현재 추정값을 기준으로 팩터를 선형화하고, 동기식 메시지 패싱으로 belief와 상태를 갱신한다. 유클리드 변수, SE(2), SE(3), 외부 C++ 매니폴드를 지원한다.

[단계별 실습 노트북](example/solver_tutorial.ipynb)에서 스칼라 그래프부터 SE(3), 로봇 간 메시지 교환까지 순서대로 실행할 수 있다.

## 빌드와 설치

CMake 3.18 이상, Eigen 3.4 이상, OpenMP를 지원하는 C++17 컴파일러가 필요한다. 명령은 이 README가 있는 디렉터리에서 실행한다.

### C++ 라이브러리

```bash
cmake -S . -B build-cpp -DCMAKE_BUILD_TYPE=Release -DMY_GBP_BUILD_PYTHON=OFF
cmake --build build-cpp --parallel 2
cmake --install build-cpp --prefix "$PWD/install-cpp"
```

외부 CMake 프로젝트에서는 솔버 설치 경로를 `CMAKE_PREFIX_PATH`에 추가하고, 실행 파일이나 라이브러리 타깃에 다음과 같이 링크한다.

```cmake
find_package(my_gbp_cpp CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE my_gbp_cpp::my_gbp_cpp)
```

### Python 바인딩

가상환경을 활성화한 뒤 Python 래퍼와 nanobind 확장을 같은 환경에 설치한다.

```bash
python -m pip install numpy nanobind
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release \
    -DMY_GBP_BUILD_PYTHON=ON -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build-python --parallel 2
cmake --install build-python --prefix "$VIRTUAL_ENV"
python -c "from my_gbp_cpp import FactorGraph; print(FactorGraph)"
```

## C++에서 그래프 만들기

### 변수 추가

`graph.add_variable(manifold, mean, covariance)`에 매니폴드, 초기 추정값, 변수에 직접 부여하는 prior의 공분산을 전달한다. 명시적인 prior 팩터와 구분해 초기 메시지 계산을 위한 공분산을 따로 설정하려면 마지막 인수 `initial_covariance`를 사용한다. 이 값은 새로 연결한 팩터의 첫 cavity 메시지를 초기화하는 데 쓰인다.

| 매니폴드 | 상태 표현 | 접공간 순서 |
| --- | --- | --- |
| `Manifold(Geometry::Euclidean, n)` | `n×1` 벡터 | 상태 성분 순서 |
| `Manifold(Geometry::SE2, 3)` | `3×3` 변환행렬 | `[ρx, ρy, θ]` |
| `Manifold::se3()` | `4×4` 변환행렬 | `[ρx, ρy, ρz, ωx, ωy, ωz]` |

SE(2)와 SE(3)는 오른쪽 접공간 증분으로 자세를 갱신한다. 자세 prior와 상대 자세 관측의 공분산은 위 순서에 맞추어 전달한다.

### 팩터 추가

두 등록 함수는 **변수 포인터 목록, 관측 공분산, 잔차 함수, 해석적 자코비안 함수**를 받는다. C++ 잔차 함수는 측정값을 반영해 완성된 잔차를 반환한다. `States`의 순서와 자코비안의 열 블록 순서는 변수 등록 순서와 같다. 잔차의 차원이 `m`이면 공분산은 `m×m` 양의 정부호 행렬이고, 자코비안은 `m × (연결한 변수의 접공간 차원 합)` 행렬이다.

| API | 재선형화 실행 방식 |
| --- | --- |
| `add_factor()` | 콜백을 호출 스레드에서 평가한다. |
| `add_native_factor()` | 스레드 안전한 C++ 콜백을 등록한다. 여러 네이티브 팩터의 재선형화가 OpenMP 작업 스레드에서 실행될 수 있다. |

[C++ 스칼라 예제](example/scalar_gbp.cpp)는 `add_factor()`로 `x₀ = 1` prior를, `add_native_factor()`로 `x₁ − x₀ = 2` 상대 관측을 추가한다. 솔버를 `install-cpp/`에 설치한 뒤 이 README가 있는 디렉터리에서 실행한다.

```bash
cmake -S example -B build-example -DCMAKE_PREFIX_PATH="$PWD/install-cpp"
cmake --build build-example --config Release --parallel 2
OMP_NUM_THREADS=4 ./build-example/scalar_gbp
```

솔버를 가상환경에 설치한 경우에는 `CMAKE_PREFIX_PATH`에 `"$VIRTUAL_ENV"`를 지정한다.

실행하면 두 변수의 추정값이 약 `1, 3`으로 출력된다.

내장 C++ 팩터도 사용할 수 있다. SE(2)에는 `add_pose_prior()`, `add_odometry()`, `add_landmark_observation()`, `add_robot_observation()`이 있고, SE(3)에는 `add_se3_prior()`, `add_se3_between()`이 있다. 측정 모델 구현은 [팩터 소스](src/factors)에 있다.

외부 매니폴드는 `Manifold::custom(dofs, rows, cols, retract, local, local_jacobian)`으로 등록한다. `local_jacobian(reference, state)`는 `local(reference, retract(state, delta))`를 `delta = 0`에서 미분한 값이다. 매니폴드 연산도 OpenMP 작업 스레드에서 호출될 수 있다.

## 댐핑과 자세 증분 가중치

| 파라미터 | 설정 위치 | 적용 대상 |
| --- | --- | --- |
| `eta_damping` | C++ `Options::eta_damping`, Python `FactorGraph(eta_damping=...)` | 팩터에서 변수로 보내는 메시지에 남길 이전 메시지의 비율. 사용 범위는 `[0, 1)`이며 기본값은 `0.0`이다. |
| `update_weight` | C++ `synchronous_iteration(true, weight)`, Python `synchronous_iteration(update_weight=...)` | belief에서 구한 접공간 증분을 상태에 반영하는 비율. 범위는 `(0, 1]`이며 기본값은 `1.0`이다. |

댐핑은 이전에 보낸 메시지와 새로 계산한 메시지를 같은 접공간 기준에 놓고, 정보 행렬과 정보 벡터에 같은 비율을 적용한다. 이 구현에서 `eta_damping = d`는 이전 메시지의 비율이며, [1]의 표기에서는 새 메시지 비율이 `β = 1 − d`이다.

```text
Λ_sent = (1 - d) Λ_new + d Λ_previous
η_sent = (1 - d) η_new + d η_previous
```

비선형 팩터의 자동 재선형화를 사용할 때는 팩터별 재선형화 이력에 따라 댐핑이 적용된다. `num_undamped_iters`로 재선형화 후 댐핑을 다시 적용하는 시점을 조절할 수 있다. 위처럼 선형 그래프에서 `nonlinear_factors=false`로 설정하면 지정한 댐핑 계수를 매 메시지 갱신에 사용한다.

자세 증분 가중치는 메시지를 합산한 뒤 사용한다. 증분 `δ`를 구하면 현재 자세에 `update_weight × δ`를 반영한다. 이 값은 메시지의 정보 행렬·벡터나 공분산에 직접 곱하지 않는다. 매니폴드에서는 자세를 옮긴 뒤 belief를 새 접공간 기준으로 표현한다. 매니폴드 GBP의 증분과 접공간 변환은 [2]를 참고할 수 있다.

Huber 손실도 팩터마다 설정할 수 있다. C++에서는 팩터 등록 함수의 마지막 인수로 임계값을 전달하고, Python에서는 `loss="huber", mahalanobis_threshold=2.0`을 사용한다. 임계값은 공분산으로 정규화한 잔차의 노름에 적용된다.

## OpenMP 병렬화

OpenMP는 **네이티브 팩터의 재선형화, 팩터별 메시지 계산, 변수별 belief 갱신**에 적용된다. `add_native_factor()`와 `add_native_cross_factor()` 콜백이 공유 데이터를 수정한다면 스레드 간 동기화가 필요한다. Python의 `add_factor()`와 `add_cross_factor()` 콜백은 호출 스레드에서 평가된다.

실행 전에 `OMP_NUM_THREADS`로 스레드 수를 지정한다.

```bash
OMP_NUM_THREADS=4 ./build-example/scalar_gbp
OMP_NUM_THREADS=4 python example/run_example.py
```

`MultiRobotGraph_my_gbp`는 같은 프로세스 안에서 로봇별 그래프를 관리한다. `iterate_internal(robot_id)`로 특정 로봇의 내부 반복을 실행하고, `iterate_external()`로 경계 팩터 메시지를 교환한다. `iterate_internal_parallel(sweeps)`는 조건을 충족하는 로컬 그래프들을 병렬 실행하며, 중첩된 OpenMP 팀을 만들지 않는다. 외부 C++ 경계 팩터는 `add_native_cross_factor()`로 등록한다.

## Python에서 그래프 만들기

`add_variable()`은 접공간 차원과 초기 상태를 받는다. `prior_cov`에 변수 자체의 prior 공분산을 지정할 수 있고, 생략하면 `weak_std`로 정한 약한 prior가 들어간다. `initial_cov`는 새 팩터가 처음 사용하는 cavity의 공분산을 따로 지정한다.

Python의 `add_factor()`에는 **예측값 함수와 실제 측정값**을 따로 준다. 래퍼가 예측값에서 측정값을 빼 잔차를 구성한다. 모든 변수가 유클리드 공간에 있으면 콜백은 변수 값을 이어 붙인 1차원 배열을 받는다. SE(2), SE(3), 외부 매니폴드가 포함되면 연결 순서대로 상태를 담은 튜플을 받는다.

[Python 스칼라 예제](example/run_example.py)는 `add_factor()`로 절대 관측과 상대 관측을 등록한다. [Python SE(3) 예제](example/se3_example.py)는 C++로 구현된 `add_se3_prior()`와 `add_se3_between()`을 호출한다. 설치한 가상환경에서 실행한다.

```bash
OMP_NUM_THREADS=4 python example/run_example.py
OMP_NUM_THREADS=4 python example/se3_example.py
```

외부 C++ 팩터를 Python에서 등록하는 경우에는 외부 프로젝트에서 등록 함수를 nanobind로 노출한다. 등록 함수는 C++의 `add_native_factor()`를 호출하고, 반복에서 사용하는 잔차와 자코비안도 C++에 둔다.

`graph.solve(history=True, history_path="history.csv")`로 반복마다 변수 추정값과 공분산을 저장할 수 있다. 자세 증분 가중치를 직접 지정하려면 위 예제처럼 `synchronous_iteration(update_weight=...)`을 반복해서 호출한다.

## 검증

솔버를 설치한 환경에서 SE(3) 상태 연산과 내장 팩터를 테스트한다.

```bash
python -m pip install scipy
OMP_NUM_THREADS=4 python -m unittest discover -s tests
```

## References

[1] J. Ortiz, T. Evans, and A. J. Davison, “A visual introduction to Gaussian belief propagation,” arXiv:2107.02308, 2021, doi: [10.48550/arXiv.2107.02308](https://doi.org/10.48550/arXiv.2107.02308).

[2] D. Hug, I. Alzugaray, and M. Chli, “Hyperion – A fast, versatile symbolic Gaussian belief propagation framework for continuous-time SLAM,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024, pp. 215–231, doi: [10.1007/978-3-031-73404-5_13](https://link.springer.com/chapter/10.1007/978-3-031-73404-5_13).
