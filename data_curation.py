import pandas as pd
import cv2
import os
import subprocess
import json
import numpy as np

def process_bddx_dataset(csv_path, base_video_url, output_dir, max_samples=1000):
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    frames_base_path = os.path.join(output_dir, "frames")
    os.makedirs(frames_base_path, exist_ok=True)
    
    jsonl_entries = []
    video_count = 0 
    
    print(f"🚀 작업을 시작합니다. (목표 샘플 수: {max_samples})")
    print("-" * 50)

    for _, row in df.iterrows():
        if len(jsonl_entries) >= max_samples:
            break

        video_count += 1
        original_url = str(row['Input.Video'])
        video_filename = original_url.split('/')[-1]
        video_id = video_filename.split('.')[0]
        download_url = f"{base_video_url}/{video_filename}"
        
        video_temp_path = os.path.join(output_dir, video_filename)

        try:
            # 1. 다운로드 (이미 있으면 스킵)
            if not os.path.exists(video_temp_path):
                print(f"[{video_count}번째 비디오] 📥 다운로드 시작: {video_filename}")
                subprocess.run(["wget", "-q", "-O", video_temp_path, download_url], timeout=60)

            # 파일 체크
            if not os.path.exists(video_temp_path) or os.path.getsize(video_temp_path) < 1024:
                print(f"❌ 다운로드 실패 또는 파일 깨짐: {video_filename}")
                continue

            # 2. 비디오 열기
            cap = cv2.VideoCapture(video_temp_path)
            if not cap.isOpened():
                print(f"❌ 비디오를 열 수 없음 (moov atom 등): {video_filename}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0: fps = 30.0 

            # 3. 세그먼트 추출
            segments_in_this_video = 0
            for i in range(1, 16):
                if len(jsonl_entries) >= max_samples:
                    break

                st = row.get(f'Answer.{i}start')
                et = row.get(f'Answer.{i}end')
                action = row.get(f'Answer.{i}action')
                reason = row.get(f'Answer.{i}justification')

                # 데이터 유효성 검사 (NaN 방지)
                if pd.isna(st) or pd.isna(et) or pd.isna(action):
                    continue

                duration = float(et) - float(st)
                if duration <= 0: continue

                sample_id = f"{video_id}_seg{i}"
                sample_dir = os.path.join(frames_base_path, sample_id)
                os.makedirs(sample_dir, exist_ok=True)

                start_frame = int(float(st) * fps)
                end_frame = int(float(et) * fps)
                indices = np.linspace(start_frame, end_frame - 1, 8).astype(int)

                # 프레임 추출 및 경로 리스트 저장
                frame_paths = []
                for f_idx, frame_num in enumerate(indices):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                    ret, frame = cap.read()
                    if ret:
                        # 이미지 보정 (180도 회전)
                        frame = cv2.flip(frame, 0) # 상하
                        frame = cv2.flip(frame, 1) # 좌우
                        
                        frame_filename = f"{f_idx}.jpg"
                        frame_full_path = os.path.join(sample_dir, frame_filename)
                        cv2.imwrite(frame_full_path, frame)
                        frame_paths.append(frame_full_path)

                # 추출된 프레임이 8개일 때만 저장 (안전장치)
                if len(frame_paths) == 8:
                    clean_action = str(action).lower().replace("the car is ", "").strip()
                    clean_reason = str(reason).lower().replace("because ", "").strip() if not pd.isna(reason) else "no reason"
                    
                    # Qwen2.5-VL 포맷 구성
                    jsonl_entries.append({
                        "id": sample_id,
                        "video": frame_paths, # 개별 이미지 경로 리스트
                        "conversations": [
                            {
                                "from": "user", 
                                "value": f"<video>\nThis video segment lasts {duration:.1f} seconds. Analyze these 8 frames and describe the action and its reason."
                            },
                            {
                                "from": "assistant", 
                                "value": f"Action: {clean_action}. Reason: {clean_reason}."
                            }
                        ]
                    })
                    segments_in_this_video += 1

            cap.release()
            print(f"   ㄴ ✅ 완료: {segments_in_this_video}개 세그먼트 (누적: {len(jsonl_entries)}/{max_samples})")

        except Exception as e:
            print(f"❌ 에러 발생 ({video_filename}): {e}")
        
        finally:
            # 원본 영상 무조건 삭제
            if 'cap' in locals(): cap.release()
            if os.path.exists(video_temp_path):
                os.remove(video_temp_path)

    # 최종 저장
    with open("train_qwen_optimized.jsonl", "w", encoding="utf-8") as f:
        for entry in jsonl_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    print("-" * 50)
    print(f"🎉 작업 완료! (최종 샘플: {len(jsonl_entries)}개)")

# 실행 설정
CSV_FILE = "BDD-X-Annotations_v1.csv"
SERVER_URL = "http://128.32.162.150/bdd100k/videos"
OUTPUT_FOLDER = "./bddx_dataset"

process_bddx_dataset(CSV_FILE, SERVER_URL, OUTPUT_FOLDER, max_samples=300)