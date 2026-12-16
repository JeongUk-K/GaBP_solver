# my_gbp_cpp

`my_gbp_cpp`는 C++17과 OpenMP로 구현한 가우시안 신뢰 전파(Gaussian Belief Propagation, GBP) 솔버이다. 유클리드 공간, SE(2), SE(3), 커스텀 C++ 매니폴드에서 동기식 메시지 패싱으로 상태와 공분산을 추정하며, Python(nanobind) 바인딩과 프로세스 내 멀티로봇 그래프를 지원한다.

- 단계별 실행 튜토리얼: [example/solver_tutorial.ipynb](example/solver_tutorial.ipynb)
- 알고리즘 규약·심화 API·주의사항: [docs/guide.md](docs/guide.md)

## 빌드와 설치

요구 사항: CMake 3.18 이상, Eigen 3.4 이상, OpenMP를 지원하는 C++17 컴파일러. (명령은 저장소 루트에서 실행)

### Python 바인딩

활성화된 가상환경(venv / conda 등)에서 `pip`으로 설치한다.

```bash
python -m pip install .
python -c "from my_gbp_cpp import FactorGraph; print(FactorGraph)"
```

C++ 라이브러리와 Python 바인딩을 같은 경로에 CMake로 직접 설치하려면 아래 명령을 사용한다.

```bash
python -m pip install numpy nanobind
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release \
    -DMY_GBP_BUILD_PYTHON=ON \
    -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build-python --parallel 2
cmake --install build-python --prefix "$(python -c 'import sys; print(sys.prefix)')"
```

### C++ 라이브러리

```bash
cmake -S . -B build-cpp -DCMAKE_BUILD_TYPE=Release -DMY_GBP_BUILD_PYTHON=OFF
cmake --build build-cpp --parallel 2
cmake --install build-cpp --prefix "$PWD/install-cpp"
```

외부 CMake 프로젝트에서는 `CMAKE_PREFIX_PATH`에 설치 경로를 지정하고 링크한다.

```cmake
find_package(my_gbp_cpp CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE my_gbp_cpp::my_gbp_cpp)
```

## 빠른 시작

### Python

```python
from my_gbp_cpp import FactorGraph

graph = FactorGraph(nonlinear_factors=False, eta_damping=0.2)
x0 = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)
x1 = graph.add_variable(1, prior_mean=[0.0], weak_std=1e3)

# Python add_factor()는 예측 함수와 측정값을 따로 받아 (예측 - 측정) 잔차를 계산한다.
graph.add_factor([x0], lambda x: [x[0]], [1.0], [[0.04]], jac_fn=lambda _: [[1.0]])
graph.add_factor([x0, x1], lambda x: [x[1] - x[0]], [2.0], [[0.04]], jac_fn=lambda _: [[-1.0, 1.0]])

converged, iters, _ = graph.solve(max_iters=50, update_weight=1.0)
print(x0.mean, x1.mean)  # ~1.0, ~3.0
```

### C++

```cpp
#include <my_gbp_cpp/gbp.hpp>
#include <iostream>

int main() {
    using namespace my_gbp;

    Options opts;
    opts.nonlinear_factors = false;
    opts.eta_damping = 0.2;
    FactorGraph graph(opts);

    Manifold r1(Geometry::Euclidean, 1);
    Matrix z0 = Matrix::Zero(1, 1), weak = Matrix::Constant(1, 1, 1e6), cov = Matrix::Constant(1, 1, 0.04);
    const auto& x0 = graph.add_variable(r1, z0, weak);
    const auto& x1 = graph.add_variable(r1, z0, weak);

    // C++ add_factor()/add_native_factor()는 측정값이 반영된 완성 잔차와 해석적 자코비안을 반환한다.
    graph.add_factor({&x0}, cov,
        [](const States& s) -> Vector { return Vector::Constant(1, s[0](0, 0) - 1.0); },
        [](const States&) -> Matrix { return Matrix::Identity(1, 1); });
    graph.add_native_factor({&x0, &x1}, cov,
        [](const States& s) -> Vector { return Vector::Constant(1, s[1](0, 0) - s[0](0, 0) - 2.0); },
        [](const States&) -> Matrix { return (Matrix(1, 2) << -1.0, 1.0).finished(); });

    for (int i = 0; i < 25; ++i) graph.synchronous_iteration();
    std::cout << x0.mean(0, 0) << ", " << x1.mean(0, 0) << '\n';  // ~1, ~3
}
```

## 핵심 규약과 옵션

### 매니폴드 (SE(2)·SE(3)는 오른쪽 접공간 증분 사용)

| 매니폴드 (C++ / Python) | 상태 표현 | 접공간 순서 |
| --- | --- | --- |
| `Manifold(Geometry::Euclidean, n)` / `Euclidean(n)` | `n×1` 벡터 | 상태 성분 순서 |
| `Manifold(Geometry::SE2, 3)` / `SE2()` | `3×3` 변환행렬 | `[ρx, ρy, θ]` |
| `Manifold::se3()` / `SE3()` | `4×4` 변환행렬 | `[ρx, ρy, ρz, ωx, ωy, ωz]` |

### 내장 C++ 팩터 (OpenMP 병렬 재선형화 지원)

- **SE(2)**: `add_pose_prior()`, `add_odometry()`, `add_landmark_observation()`, `add_robot_observation()` ([src/factors/se2_factors.cpp](src/factors/se2_factors.cpp))
- **SE(3)**: `add_se3_prior()`, `add_se3_between()` ([src/factors/se3_factors.cpp](src/factors/se3_factors.cpp))

### 주요 옵션

| 옵션 | 기본값 / 범위 | 설명 |
| --- | --- | --- |
| `nonlinear_factors` | `true` | 반복마다 팩터 재선형화 여부. Huber 손실 사용 시 `true` 필요 |
| `eta_damping` | `0.0` / `[0, 1)` | 팩터 → 변수 메시지에 남길 이전 메시지 비율($\Lambda, \eta$ 동시 적용) |
| `update_weight` | `1.0` / `(0, 1]` | belief 증분 $\delta$를 상태에 반영하는 비율 (`synchronous_iteration` / `solve`) |
| `beta`, `min_linear_iters` | `0.0`, `0` | 재선형화 최소 이동 노름 임계값 및 최소 반복 간격 |
| `num_undamped_iters` | `0` | 재선형화 직후 댐핑을 건너뛸 반복 횟수 |
| Huber 손실 | 없음 | C++ `huber_threshold`, Python `loss="huber", mahalanobis_threshold=2.0` |

> 댐핑·재선형화 수식, `update_weight`의 선형/비선형 차이, `MultiRobotGraph_my_gbp`, `Manifold::custom()`, `prune_before()` 주의사항은 [docs/guide.md](docs/guide.md)를 참고한다.

## 예제와 검증

스레드 수는 실행 전 `OMP_NUM_THREADS`로 조절한다.

```bash
# Python 예제 및 테스트 (설치한 가상환경에서 실행)
OMP_NUM_THREADS=4 python example/run_example.py
OMP_NUM_THREADS=4 python example/se3_example.py
python -m pip install scipy
OMP_NUM_THREADS=4 python -m unittest discover -s tests

# C++ 예제 (install-cpp에 설치한 경우)
cmake -S example -B build-example -DCMAKE_PREFIX_PATH="$PWD/install-cpp"
cmake --build build-example --config Release --parallel 2
OMP_NUM_THREADS=4 ./build-example/scalar_gbp
```

## References

[1] J. Ortiz, T. Evans, and A. J. Davison, “A visual introduction to Gaussian belief propagation,” arXiv:2107.02308, 2021, doi: [10.48550/arXiv.2107.02308](https://doi.org/10.48550/arXiv.2107.02308).

[2] D. Hug, I. Alzugaray, and M. Chli, “Hyperion – A fast, versatile symbolic Gaussian belief propagation framework for continuous-time SLAM,” in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024, pp. 215–231, doi: [10.1007/978-3-031-73404-5_13](https://link.springer.com/chapter/10.1007/978-3-031-73404-5_13).
