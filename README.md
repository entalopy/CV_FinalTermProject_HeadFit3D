# CV_FinalTermProject_HeadFit3D

HeadFit Studio는 RealSense D455와 스테레오 웹캠 녹화로 두부 점군을 복원하고 헬멧 단면 편집, AR 합성, STEP 내보내기를 수행하는 컴퓨터비전 텀프로젝트입니다.

## 클론해서 실행

Windows 64비트에서 Python 3.14를 설치한 후 PowerShell에서 실행하세요.

```powershell
git clone https://github.com/entalopy/CV_FinalTermProject_HeadFit3D.git
cd CV_FinalTermProject_HeadFit3D
.\01_Setup.cmd
.\02_Run_HeadFit.cmd
```

`01_Setup.cmd`가 영상, 원본 녹화, 보정값, 확인용 복원 결과와 RAFT 모델을 내려받고 Python 패키지를 설치합니다. 첫 설치에는 인터넷 연결과 비공개 자료 저장소에 접근할 수 있는 GitHub 계정이 필요합니다. 초대를 수락한 뒤 Git Credential Manager 또는 `gh auth login`에서 해당 계정으로 로그인하세요.

## ZIP으로 실행

[비공개 제출 자료 릴리스](https://github.com/entalopy/HeadFit-Studio-submission/releases/tag/v1.0.0)에서 `HeadFit_Studio_Submission.zip`을 받은 경우, 전체 압축을 풀고 동봉된 `01_Setup.cmd`와 `02_Run_HeadFit.cmd`를 실행하세요. ZIP의 `실행_안내.txt`에 예제 복원, AR 합성, CAD 내보내기 순서가 있습니다.

ZIP을 미리 내려받고 클론한 트리에서 사용하려면 `01_Setup.cmd --archive "C:\Downloads\HeadFit_Studio_Submission.zip"`을 실행하세요.

## 확인할 자료

- `HeadFit_Studio/videos/`의 D455와 웹캠 데모 MP4
- `HeadFit_Studio/samples/`의 카메라 없이 재현할 수 있는 입력
- `HeadFit_Studio/sample_results/`의 복원 점군과 AR 영상
- `03_Setup_RAFT_NVIDIA.cmd`는 NVIDIA CUDA 환경에서 RAFT-Stereo를 실행할 때 사용
- `04_Run_Helmet_Editor.cmd`는 점군과 헬멧 단면 편집만 할 때 사용

ROI 구현은 [minseong_code](https://github.com/1eejaehyeon/minseong_code)의 공통 함수와 일치합니다.
