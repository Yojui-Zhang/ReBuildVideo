import cv2
import numpy as np
from ultralytics import YOLO

def no_op(x):
    pass

def adjust_image(img, brightness, temperature, saturation):
    # 轉為 float32 以防數值溢位
    img = img.astype(np.float32)
    
    # 1. 亮度調整 (Brightness)
    if brightness != 0:
        img += brightness
        
    # 2. 色溫調整 (Color Temperature) -> 暖色(紅增藍減)，冷色(藍增紅減)
    if temperature != 0:
        img[:, :, 2] += temperature  # R 通道
        img[:, :, 0] -= temperature  # B 通道
        
    img = np.clip(img, 0, 255).astype(np.uint8)
    
    # 3. 飽立度調整 (Saturation)
    if saturation != 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] += saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
    return img

def main():
    # 參數設定
    video_path = 'height_road_1.mp4'         # 替換為你的輸入影片路徑
    weights_path = 'best.pt' # YOLOv8-pose 權重檔
    output_path = 'output.mp4'       # 儲存的影片路徑
    
    model = YOLO(weights_path)
    
    # 建立 OpenCV 視窗與控制拉桿
    cv2.namedWindow('Video Tuning')
    # 範圍設為 0~200，預設 100 代表 0 (實際運算時會平移 -100)
    cv2.createTrackbar('Brightness', 'Video Tuning', 100, 200, no_op)
    cv2.createTrackbar('Temperature', 'Video Tuning', 100, 200, no_op)
    cv2.createTrackbar('Saturation', 'Video Tuning', 100, 200, no_op)
    # 將拉桿做為「完成」按鈕使用
    cv2.createTrackbar('Done (1=Save)', 'Video Tuning', 0, 1, no_op)
    
    cap = cv2.VideoCapture(video_path)
    print("啟動預覽，請在視窗中調整拉桿。調整完畢後請將 'Done (1=Save)' 拉至 1。")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            # 預覽階段影片循環播放
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) 
            continue
            
        # 讀取當前拉桿數值
        b_val = cv2.getTrackbarPos('Brightness', 'Video Tuning') - 100
        t_val = cv2.getTrackbarPos('Temperature', 'Video Tuning') - 100
        s_val = cv2.getTrackbarPos('Saturation', 'Video Tuning') - 100
        done_val = cv2.getTrackbarPos('Done (1=Save)', 'Video Tuning')
        
        # 進行影像前處理
        adj_frame = adjust_image(frame.copy(), b_val, t_val, s_val)
        
        # YOLOv8-pose 檢測與繪製 (關閉 verbose 避免終端機洗版)
        results = model(adj_frame, verbose=False)
        annotated_frame = results[0].plot()
        
        cv2.imshow('Video Tuning', annotated_frame)
        
        # 監聽按鍵與確認按鈕
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or done_val == 1:
            break
            
    cv2.destroyAllWindows()
    
    # 進入最終儲存階段
    if done_val == 1:
        print(f"\n[執行] 開始處理整部影片... 最終係數: 亮度={b_val}, 色溫={t_val}, 飽和度={s_val}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # 將指標歸零回到第一幀
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 核心邏輯：此處不再經過 YOLO 模型，僅做色彩參數處理
            final_frame = adjust_image(frame, b_val, t_val, s_val)
            out.write(final_frame)
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"進度: 已轉換 {frame_count} 幀...")
                
        out.release()
        print(f"[完成] 乾淨的處理後影片已成功儲存至 {output_path}")
    else:
        print("\n[終止] 未選擇儲存即退出。")

    cap.release()

if __name__ == '__main__':
    main()
