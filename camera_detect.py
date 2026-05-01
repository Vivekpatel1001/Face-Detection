import argparse
import os
from datetime import datetime

import cv2
from PIL import Image
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1


def find_matching_face_id(embedding, face_identities, max_threshold=0.55, max_crops=1):
    best_match_id = -1
    best_similarity = max_threshold
    for emb, count, face_id in face_identities:
        if count >= max_crops:
            continue
        similarity = np.dot(embedding, emb) / (np.linalg.norm(embedding) * np.linalg.norm(emb) + 1e-6)
        if similarity > best_similarity:
            best_similarity = similarity
            best_match_id = face_id
    return best_match_id


def main():
    parser = argparse.ArgumentParser(description='Camera face capture (MTCNN + InceptionResnetV1)')
    parser.add_argument('--max-crops', type=int, default=1, help='Max crops to save per unique person')
    parser.add_argument('--out', type=str, default=None, help='Embeddings output CSV path')
    parser.add_argument('--emb-every', type=int, default=5, help='Compute embedding every N frames')
    args = parser.parse_args()

    # Choose device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Using device:', device)

    mtcnn = MTCNN(keep_all=True, device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    EMB_EVERY = int(args.emb_every)
    MAX_CROPS_PER_FACE = int(args.max_crops)

    # Face tracking
    face_identities = []  # list of (embedding, count, face_id)
    next_face_id = 0
    EMBEDDING_THRESHOLD = 0.55

    # Create timestamped session folder
    base_dir = 'outputs'
    os.makedirs(base_dir, exist_ok=True)
    session_timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    session_dir = os.path.join(base_dir, session_timestamp)
    os.makedirs(session_dir, exist_ok=True)
    
    # Prepare embeddings CSV path
    if args.out:
        emb_file_path = args.out
    else:
        emb_file_path = os.path.join(session_dir, 'embeddings.csv')

    with open(emb_file_path, 'w', encoding='utf-8') as f:
        f.write('frame,face_index,embedding\n')

    print(f'Session folder: {session_dir}')
    print(f'Writing embeddings to: {emb_file_path}')

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open camera')
        raise SystemExit(1)

    print('Press q to quit')
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Resize for speed (optional)
            h, w = frame.shape[:2]
            scale = 640 / max(w, h)
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            # Convert BGR to RGB and to PIL Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)

            # Detect faces and get crops
            boxes, probs = mtcnn.detect(img)
            crops = mtcnn(img)

            if boxes is not None and len(boxes) > 0 and crops is not None:
                # Ensure crops is batched tensor
                if isinstance(crops, torch.Tensor) and crops.ndim == 3:
                    crops = crops.unsqueeze(0)

                crop_batch = None
                if frame_idx % EMB_EVERY == 0:
                    if isinstance(crops, (list, tuple)):
                        crop_batch = torch.stack([c.to(device) for c in crops])
                    else:
                        crop_batch = crops.to(device)

                for i, (box, p) in enumerate(zip(boxes, probs)):
                    x1, y1, x2, y2 = [int(b) for b in box]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f'{p:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Get crop PIL
                    try:
                        crop_pil = img.crop((x1, y1, x2, y2)).resize((160, 160))
                    except Exception:
                        # fallback to tensor crop
                        crop_tensor = crops[i]
                        arr = ((crop_tensor.permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
                        crop_pil = Image.fromarray(arr)

                    emb = None
                    should_save = False
                    face_id = None
                    try:
                        if crop_batch is not None:
                            with torch.no_grad():
                                embs = resnet(crop_batch).cpu().numpy()
                            # safety: ensure index in range
                            if i < len(embs):
                                emb = embs[i]
                                matching_id = find_matching_face_id(emb, face_identities, EMBEDDING_THRESHOLD, MAX_CROPS_PER_FACE)
                                if matching_id >= 0:
                                    # increment count if below limit
                                    for j, (saved_emb, count, fid) in enumerate(face_identities):
                                        if fid == matching_id:
                                            if count < MAX_CROPS_PER_FACE:
                                                face_identities[j] = (saved_emb, count + 1, fid)
                                                should_save = True
                                                face_id = fid
                                            break
                                elif len(face_identities) < 100:
                                    face_identities.append((emb, 1, next_face_id))
                                    face_id = next_face_id
                                    next_face_id += 1
                                    should_save = True
                    except Exception:
                        emb = None

                    if should_save:
                        save_path = os.path.join(session_dir, f'frame_{frame_idx}_face_{i}.jpg')
                        crop_pil.save(save_path)

                    if emb is not None and should_save:
                        emb_str = ','.join(map(str, emb.tolist()))
                        with open(emb_file_path, 'a', encoding='utf-8') as f:
                            f.write(f"{frame_idx},{i},{emb_str}\n")

            cv2.imshow('Face detection (q to quit)', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_idx += 1
    except KeyboardInterrupt:
        print('Interrupted by user')

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
