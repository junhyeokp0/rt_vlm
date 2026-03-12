import cv2
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from PIL import Image
import os
import gc
import time
from collections import deque
import numpy as np

# 1. 모델 및 폴더 설정
model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
frame_save_dir = "current_frames"
os.makedirs(frame_save_dir, exist_ok=True)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

print(f"📡 모델 로딩 중 (SDPA 적용): {model_id}")
model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map={"": 0}, 
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa"
)

# [최적화] max_pixels를 낮춰서 비주얼 토큰 수 감소
processor = AutoProcessor.from_pretrained(
    model_id, 
    min_pixels=128*128, 
    max_pixels=128*128
)

# 2. 웹캠 및 버퍼 설정
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ 웹캠을 열 수 없습니다!")
    exit()

# 8프레임 버퍼
frame_buffer = deque(maxlen=8)

print(f"🚀 추론 루프 시작 - 최신 8프레임은 '{frame_save_dir}'에 실시간 갱신됩니다.")

try:
    while True:
        ret, frame = cap.read()
        if not ret: break

        # 원본 frame(BGR) 보관 (저장용) 및 RGB 변환 (모델용)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_buffer.append(Image.fromarray(rgb_frame))

        if len(frame_buffer) == 8:
            # 전체 추론 시작 시간 측정
            inference_start = time.time()

            # --- [추가] 8개 이미지 각각 0.jpg ~ 7.jpg로 갱신 저장 ---
            for i, img_obj in enumerate(frame_buffer):
                # PIL Image를 다시 OpenCV 포맷으로 변환하여 저장
                save_img = cv2.cvtColor(np.array(img_obj), cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(frame_save_dir, f"{i}.jpg"), save_img)
            # -------------------------------------------------------

            # 메시지 구성 (max_tiles=1로 연산량 최소화)
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": list(frame_buffer), 
                        "fps": 10.0,
                        "min_tiles": 1,
                        "max_tiles": 1,
                    },
                    {"type": "text", "text": "Describe the scene in 5 words CLEARLY."}
                ]
            }]

            # 1단계: 전처리 시간 측정
            prep_start = time.time()
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = processor(
                text=[text], 
                images=image_inputs, 
                videos=video_inputs, 
                padding=True, 
                return_tensors="pt"
            ).to("cuda")
            prep_time = time.time() - prep_start

            # 2단계: 순수 모델 추론(Generate) 시간 측정
            gen_start = time.time()
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=15, 
                    do_sample=False,
                    use_cache=True
                )
            gen_time = time.time() - gen_start

            # 결과 디코딩
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]
            output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)

            total_inference_time = time.time() - inference_start

            # 결과 및 성능 지표 출력
            print(f"\n[AI]: {output_text[0]}")
            print(f"🔄 최신 프레임 갱신 완료 (0.jpg ~ 7.jpg)")
            print(f"⏱️ 총 소요: {total_inference_time:.2f}초 | 전처리: {prep_time:.2f}초 | 추론: {gen_time:.2f}초")
            print("-" * 50)
            
            # 후처리 및 메모리 정리
            frame_buffer.clear() 
            del inputs, generated_ids
            torch.cuda.empty_cache()
            gc.collect()

        time.sleep(0.01)

except KeyboardInterrupt:
    print("\n👋 프로그램을 종료합니다.")
finally:
    cap.release()