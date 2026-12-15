# Raspberry Pi와 Jetson으로 만든 K3s 홈 클러스터

Raspberry Pi 한 대를 K3s 서버로 두고, Raspberry Pi와 NVIDIA Jetson을 워커로 연결하는 홈랩입니다. 두 종류의 보드를 같은 클러스터에서 관리하고, Jetson의 GPU를 학습 작업에 활용하는 구성을 실험합니다.

![K3s 구성도. Raspberry Pi 워커와 Jetson 워커가 각각 Raspberry Pi 서버의 HTTPS 6443 포트로 접속합니다.](docs/architecture.svg)

두 워커는 같은 방식으로 등록합니다. 각 보드에서 서버 IP와 노드 토큰을 입력하면 K3s 에이전트가 서버에 접속합니다. GPU 학습을 준비할 때는 Jetson에서 GPU가 Kubernetes 자원으로 인식되는지도 확인해야 합니다.

## 노드 구성과 확인

> **실행 전 주의**
>
> 세 스크립트 모두 첫 명령으로 `/usr/local/bin/k3s-uninstall.sh`를 호출합니다. 기존 클러스터를 유지하려면 스크립트를 그대로 실행하지 마세요.

| 장비 | 역할 | 설정 파일 |
| --- | --- | --- |
| Raspberry Pi | K3s 서버 설치 및 노드 목록 확인 | [서버 설정](raspberrypi/master/setting.sh) |
| Raspberry Pi | 일반 작업용 워커 등록 | [Pi 워커 설정](raspberrypi/worker/setting.sh) |
| NVIDIA Jetson | GPU 학습에 사용할 워커 등록 | [Jetson 워커 설정](jetson/worker/setting.sh) |

서버를 먼저 구성한 뒤 각 워커를 등록합니다. 등록이 끝나면 서버에서 아래 명령으로 노드 이름과 상태, 내부 IP를 확인합니다.

```sh
sudo k3s kubectl get nodes -o wide
```

등록한 노드가 모두 `Ready`인지 확인하세요. 각 워커에서는 다음 명령으로 K3s 에이전트의 상태를 확인합니다.

```sh
sudo systemctl status k3s-agent
```

## GPU 학습 실험 · MNIST

[앞선 MPI 실습](https://github.com/hyun06000/multi-node-MPI)에서는 프로세스가 어느 노드에서 실행되는지 확인했습니다. 여기서는 전체 작업에서의 번호(`hvd.rank()`)로 데이터를 나누고, 노드 안에서의 번호(`hvd.local_rank()`)로 GPU를 선택합니다.

[PyTorch 학습 코드](tutorial/multi-node-gpu/train_script.py)는 손글씨 숫자 이미지를 10개 클래스로 분류합니다. `DistributedOptimizer`로 기울기를 동기화합니다.

[Kubernetes Job](tutorial/multi-node-gpu/training-job.yml)은 파드 두 개를 병렬로 실행하도록 설정하고 각 파드에 GPU 한 개를 요청합니다. 이 설정만으로 두 파드가 하나의 분산 학습에 참여하거나 서로 다른 노드에 배치되지는 않습니다.

### 분산 학습을 실행하기 전에

1. **이미지 빌드** · [Dockerfile](tutorial/multi-node-gpu/Dockerfile)로 학습 이미지를 빌드한 뒤 워커가 가져올 수 있는 이미지 주소를 Job에 지정합니다.
2. **GPU 할당** · Jetson 노드의 할당 가능 자원에 `nvidia.com/gpu`가 표시되는지 확인합니다. 파드 두 개를 동시에 실행하려면 총 두 개의 GPU 자원이 필요합니다.
3. **프로세스 연결** · 현재 Job에는 학습 시작 명령과 파드 간 통신 설정이 없습니다. Horovod 또는 MPI 런처로 두 프로세스를 연결하고, 양쪽에서 `hvd.size()`가 2이고 `hvd.rank()`가 각각 0과 1인지 확인합니다.

[K3s 설치 가이드](https://docs.k3s.io/quick-start) · [Kubernetes Job 병렬 실행](https://kubernetes.io/docs/concepts/workloads/controllers/job/#parallel-jobs) · [Horovod 실행 가이드](https://horovod.readthedocs.io/en/stable/running_include.html)
